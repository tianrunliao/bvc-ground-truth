"""Analysis addendum D (JFM long version), written 2026-12-04T18:03:53Z before these computations:
docs/plans/ANALYSIS_ADDENDUM.md, section "补充 D".
Every result here is later than supplement C and descriptive only (no tests).

D1 volume bars at minute resolution (thresholds 1/288, 1/96, 1/24 of the previous-30-day mean daily
   volume): accuracy of the training-median constant, whole-bar t0.25 / normal BVC and one-minute
   t0.25 BVC.
D2 degrees-of-freedom sensitivity of the uncalibrated one-minute BVC (nu = 0.1, 0.5, 1, 5 next to
   0.25 and normal).
D3 time-of-day placebo and day placebo for every column of Table vpinrob.
D4 within-coin correlation of the window concentration index (and of true and whole-bar t0.25 VPIN)
   with minus the log window duration in days.

Reads the stored predictions (runs/orderflow/pred2_*), the result files of report2-4 (gates) and the
local one-minute klines; trains nothing, downloads nothing, uses no data after 2026-08-31.  Each
part has a gate; if it fails the gate values are written to report7.json and the run stops.

    python -m orderflow.report7 D1 D2 D3 D4     # writes / merges runs/orderflow/report7.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import norm
from scipy.stats import t as tdist

from orderflow import bars as ob
from orderflow import downstream as ds
from orderflow import report5 as r5
from orderflow.estimators import T_DF
from orderflow.report2 import VPIN_SET, metric_row
from orderflow.report3 import _boot_ci, load
from orderflow.report4 import MECH_SET, _a1_rows, _stats
from orderflow.run import OUT, TRAIN

SPEC = r5.SPEC + ' -- section "补充 D" (written 2026-12-04T18:03:53Z, before these computations)'
RESULT = Path(OUT) / "report7.json"
LOG = Path(OUT) / "report7.log"

VB_SIZES = {"1/288": 288, "1/96": 96, "1/24": 24}
VB_TIME_EQUIV = {"1/288": "5min", "1/96": "15min", "1/24": "1h"}
REF_DAYS, REF_MIN_DAYS = 30, 15
SIGMA_MIN_BARS = 20
MIN_SHARE_VALID = 0.999  # = orderflow.bars.minute_bvc
D1_EST = ["M0b_median", "M4_bvc_t", "M3_bvc_normal", "M10_bvc1m"]
D2_DF = {"t0.1": 0.1, "t0.25": 0.25, "t0.5": 0.5, "t1": 1.0, "t5": 5.0, "normal": None}
D2_PAIRS = [
    ("t0.1", "t0.5"),
    ("t1", "t5"),
    ("t0.25", "normal"),
]  # two shares per ob.minute_bvc call
D3_KEYS = ["plc_y_tod", "plc_y_day"]
CHECK_KEYS = [*MECH_SET[1:], "plc_y", "plc_M4"]  # the A14/A15 series, recomputed for the gate
TOD_SLOTS = 288
BAR_NS = 5 * 60 * 10**9
DAY_NS = 86400 * 10**9
TOL = 1e-9


def log(*args: object) -> None:
    msg = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + " ".join(str(a) for a in args)
    print(msg, flush=True)
    with LOG.open("a") as fh:
        fh.write(msg + "\n")


# =================================================================================== D1 volume bars
def reference_volume(minutes: pd.DataFrame) -> pd.Series:
    """Mean daily volume of the previous 30 calendar days per UTC day (days with zero or no minute
    data are empty; NaN unless at least 15 of the 30 days are non-empty); the x5 denominator of
    report5.daily_table, base volume."""
    d = minutes["volume"].groupby(cast(pd.DatetimeIndex, minutes.index).floor("D")).sum()
    s = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="D"))
    s = s.where(s > 0)
    return s.rolling(REF_DAYS, min_periods=REF_MIN_DAYS).mean().shift(1)


def day_bounds(
    index: pd.DatetimeIndex,
) -> tuple[pd.DatetimeIndex, NDArray[np.int64], NDArray[np.int64]]:
    """UTC days of a sorted minute index with the first and one-past-last position of each day."""
    # asi8 is missing from pandas-stubs
    codes = index.floor("D").asi8  # type: ignore[attr-defined]
    change = np.flatnonzero(np.diff(codes)) + 1
    starts = np.r_[0, change].astype(np.int64)
    ends = np.r_[change, len(codes)].astype(np.int64)
    return pd.DatetimeIndex(index[starts].floor("D")), starts, ends


def volume_bar_bounds(
    vol: NDArray[np.float64],
    day_start: NDArray[np.int64],
    day_end: NDArray[np.int64],
    thr: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """First and last minute position (inclusive) of each volume bar. Day k covers minutes
    day_start[k] .. day_end[k]-1; days with thr[k] not > 0 get no bars. Minutes are accumulated in
    time order and a bar closes at the first minute at which the accumulated volume reaches thr[k]
    (accumulated = difference of the day's cumulative sums); the next bar starts at the following
    minute from zero; the trailing bar that does not reach thr[k] is dropped. Also returns the
    threshold of each bar and tail volume / threshold of each processed day."""
    st: list[int] = []
    en: list[int] = []
    tb: list[float] = []
    tails: list[float] = []
    for a, b, h in zip(day_start, day_end, thr, strict=True):
        if not (h > 0):
            continue
        cs = np.cumsum(vol[a:b])
        n, prev, s = len(cs), 0.0, 0
        while True:
            j = max(int(np.searchsorted(cs, prev + h, side="left")), s)
            if j >= n:
                break
            st.append(a + s)
            en.append(a + j)
            tb.append(h)
            prev, s = cs[j], j + 1
        tails.append((cs[-1] - prev) / h)
    return (
        np.asarray(st, dtype=np.int64),
        np.asarray(en, dtype=np.int64),
        np.asarray(tb, dtype=float),
        np.asarray(tails, dtype=float),
    )


def _volume_bars_loop(
    vol: NDArray[np.float64],
    day_start: NDArray[np.int64],
    day_end: NDArray[np.int64],
    thr: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Plain sequential reference implementation of volume_bar_bounds (used only in the gate)."""
    v = vol.tolist()
    st: list[int] = []
    en: list[int] = []
    for a, b, h in zip(day_start, day_end, thr, strict=True):
        if not (h > 0):
            continue
        cum, s = 0.0, a
        for i in range(a, b):
            cum += v[i]
            if cum >= h:
                st.append(s)
                en.append(i)
                cum, s = 0.0, i + 1
    return np.asarray(st, dtype=np.int64), np.asarray(en, dtype=np.int64)


def seg_sum(
    a: NDArray[np.float64], starts: NDArray[np.int64], ends: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Sums of a[starts[i] .. ends[i]] (inclusive) with np.add.reduceat."""
    if len(starts) == 0:
        return np.zeros(0)
    a = np.append(np.asarray(a, dtype=float), 0.0)
    idx = np.empty(2 * len(starts), dtype=np.int64)
    idx[0::2], idx[1::2] = starts, ends + 1
    return np.add.reduceat(a, idx)[0::2]


def bar_frame(
    m: pd.DataFrame,
    bvc_t: NDArray[np.float64],
    count: NDArray[np.float64],
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
) -> pd.DataFrame:
    """Bars made of the minutes starts[i]..ends[i]: volume, y, log(close/open) with the first
    minute's open and the last minute's close, trades, and the one-minute BVC of
    orderflow.bars.minute_bvc (volume-weighted mean of the minute shares; NaN unless minutes with a
    defined share carry at least 99.9% of the bar's volume)."""
    v = m["volume"].to_numpy(float)
    valid = ~np.isnan(bvc_t)
    V = seg_sum(v, starts, ends)
    den = seg_sum(np.where(valid, v, 0.0), starts, ends)
    num = seg_sum(np.where(valid, v * np.where(valid, bvc_t, 0.0), 0.0), starts, ends)
    ok = (den > 0) & (den >= MIN_SHARE_VALID * V)
    m10 = np.full(len(V), np.nan)
    m10[ok] = num[ok] / den[ok]
    tb = seg_sum(m["taker_buy_volume"].to_numpy(float), starts, ends)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.clip(tb / V, 0.0, 1.0)
        r = np.log(m["close"].to_numpy(float)[ends] / m["open"].to_numpy(float)[starts])
    t_start = cast(pd.DatetimeIndex, m.index[starts])
    return pd.DataFrame(
        {
            "start": t_start,
            "day": t_start.floor("D"),
            "volume": V,
            "y": y,
            "r": r,
            "M10_bvc1m": m10,
            "n": seg_sum(np.nan_to_num(count), starts, ends),
            "last_minute_volume": v[ends] if len(ends) else np.zeros(0),
        }
    )


def coin_volume_bars(
    m: pd.DataFrame,
    mf: pd.DataFrame,
    count: NDArray[np.float64],
    eval_days: pd.DatetimeIndex,
    loop_check: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Volume bars of the three sizes on the UTC days eval_days, built on those days and the day
    before each; whole-bar z with sigma from the previous UTC day's bars of the same size. Returns
    ({size: bars on eval_days}, checks)."""
    mi = cast(pd.DatetimeIndex, m.index)
    ref = reference_volume(m)
    days, d0, d1 = day_bounds(mi)
    ev_days = pd.DatetimeIndex(eval_days)
    need = ev_days.union(ev_days - pd.Timedelta(days=1))
    refd = ref.reindex(days).to_numpy()
    pick = np.asarray(days.isin(need))
    v = m["volume"].to_numpy(float)
    bvc_t = mf["bvc_t"].to_numpy(float)
    built = np.repeat(pick, d1 - d0)
    chk: dict[str, Any] = {
        "eval_days": len(ev_days),
        "eval_days_with_reference": int(np.isfinite(ref.reindex(ev_days).to_numpy()).sum()),
        "nan_minutes_ohlcv_on_built_days": int(
            m.loc[built, ["open", "close", "volume", "taker_buy_volume"]].isna().any(axis=1).sum()
        ),
    }
    out: dict[str, pd.DataFrame] = {}
    for size, K in VB_SIZES.items():
        thr = np.where(pick, refd / K, np.nan)
        st, en, thr_bar, tails = volume_bar_bounds(v, d0, d1, thr)
        if loop_check:
            ls, le = _volume_bars_loop(v, d0, d1, thr)
            chk[f"{size}_loop_identical"] = bool(
                len(ls) == len(st) and np.array_equal(ls, st) and np.array_equal(le, en)
            )
            chk[f"{size}_loop_n_bars"] = [len(st), len(ls)]
        bf = bar_frame(m, bvc_t, count, st, en)
        c = {
            "bars_built": len(bf),
            "viol_below_threshold": int((bf["volume"].to_numpy() < thr_bar * (1 - TOL)).sum()),
            "viol_reached_before_last_minute": int(
                ((bf["volume"] - bf["last_minute_volume"]).to_numpy() >= thr_bar * (1 + TOL)).sum()
            ),
            "viol_tail_ge_threshold": int((tails >= 1 + TOL).sum()),
            "viol_cross_midnight": int((mi[en].floor("D") != mi[st].floor("D")).sum()),
        }
        sd = bf.groupby("day")["r"].agg(["std", "count"])
        sig_day = sd["std"].where(sd["count"] >= SIGMA_MIN_BARS)
        sig = sig_day.reindex(pd.DatetimeIndex(bf["day"]) - pd.Timedelta(days=1)).to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            z = bf["r"].to_numpy() / sig
        z[~np.isfinite(z)] = np.nan
        bf["M4_bvc_t"] = np.where(np.isnan(z), np.nan, tdist.cdf(z, T_DF))
        bf["M3_bvc_normal"] = np.where(np.isnan(z), np.nan, norm.cdf(z))
        bf = bf[np.asarray(pd.DatetimeIndex(bf["day"]).isin(ev_days))]
        c["bars_on_eval_days"] = len(bf)
        c["bars_with_sigma"] = int(bf["M4_bvc_t"].notna().sum())
        c["bars_with_1m_bvc"] = int(bf["M10_bvc1m"].notna().sum())
        bf = bf.assign(
            complete_all=bf[["M4_bvc_t", "M3_bvc_normal", "M10_bvc1m"]]
            .notna()
            .all(axis=1)
            .to_numpy()
        )
        c["bars_final"] = int(bf["complete_all"].sum())
        chk[size] = c
        out[size] = bf
    return out, chk


def gate_5min_bars(
    m: pd.DataFrame, mf: pd.DataFrame, count: NDArray[np.float64], pred: pd.DataFrame
) -> dict[str, Any]:
    """The aggregation code of bar_frame applied to the 5-minute UTC bins of the evaluated days must
    reproduce the stored y and M10_bvc1m (pred2_5min main rows)."""
    mi = cast(pd.DatetimeIndex, m.index)
    days = pd.DatetimeIndex(pd.unique(pred["date"]))
    idx = np.flatnonzero(np.asarray(mi.floor("D").isin(days)))
    # asi8 is missing from pandas-stubs
    bins = mi[idx].floor("5min").asi8  # type: ignore[attr-defined]
    change = np.flatnonzero(np.diff(bins)) + 1
    st, en = idx[np.r_[0, change]], idx[np.r_[change - 1, len(idx) - 1]]
    bf = bar_frame(m, mf["bvc_t"].to_numpy(float), count, st, en)
    bf.index = pd.DatetimeIndex(bf["start"]).floor("5min")
    bf = bf[bf["volume"] > 0].reindex(pred.index)
    return {
        "rows": len(pred),
        "missing": int(bf["volume"].isna().sum()),
        "max_abs_y_diff": float(np.nanmax(np.abs(bf["y"].to_numpy() - pred["y"].to_numpy(float)))),
        "max_abs_M10_diff": float(
            np.nanmax(np.abs(bf["M10_bvc1m"].to_numpy() - pred["M10_bvc1m"].to_numpy(float)))
        ),
        "nan_mismatch_M10": int((bf["M10_bvc1m"].isna() != pred["M10_bvc1m"].isna()).sum()),
    }


def _load_coin(
    c: str, first_month: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, NDArray[np.float64]]:
    m = ob.load_minutes(c)
    mf = ob.minute_features(m)
    count = r5.minutes_ext(c, first_month=first_month)["count"].reindex(m.index).to_numpy(float)
    return m, mf, count


def d1_volume_bars() -> tuple[dict[str, Any], dict[str, Any]]:
    main_coins, dev_coins = r5.coin_lists()
    t0 = time.time()
    # ---- training coins, training period: the constant
    train: dict[str, dict[str, Any]] = {
        s: {"y_final": [], "y_all": [], "n_coins": 0} for s in VB_SIZES
    }
    train_chk: dict[str, dict[str, Any]] = {}
    for k, c in enumerate(dev_coins):
        m, mf, count = _load_coin(c)
        days = day_bounds(cast(pd.DatetimeIndex, m.index))[0]
        # pandas-stubs do not allow comparing a DatetimeIndex with a date string
        ev_days = days[(days >= TRAIN[0]) & (days <= TRAIN[1])]  # type: ignore[operator]
        bars, chk = coin_volume_bars(m, mf, count, ev_days, loop_check=(k == 0))
        train_chk[c] = chk
        for s, bf in bars.items():
            train[s]["y_final"].append(bf.loc[bf["complete_all"], "y"].to_numpy())
            train[s]["y_all"].append(bf["y"].to_numpy())
            train[s]["n_coins"] += int(bf["complete_all"].any())
        log("D1 train", c, {s: chk[s]["bars_final"] for s in VB_SIZES}, f"{time.time() - t0:.0f}s")
    const: dict[str, dict[str, Any]] = {}
    for s in VB_SIZES:
        yf, ya = np.concatenate(train[s]["y_final"]), np.concatenate(train[s]["y_all"])
        const[s] = {
            "value": float(np.median(yf)),
            "n_bars": len(yf),
            "n_coins": train[s]["n_coins"],
            "diagnostic_median_all_complete_bars": float(np.median(ya)),
            "diagnostic_n_all_complete_bars": len(ya),
        }
    log("D1 constants", {s: round(v["value"], 6) for s, v in const.items()})
    # ---- test coins, main coin-days
    parts: dict[str, list[pd.DataFrame]] = {s: [] for s in VB_SIZES}
    test_chk: dict[str, dict[str, Any]] = {}
    g5: dict[str, Any] = {
        "rows": 0,
        "missing": 0,
        "max_abs_y_diff": 0.0,
        "max_abs_M10_diff": 0.0,
        "nan_mismatch_M10": 0,
    }
    for k, c in enumerate(main_coins):
        m, mf, count = _load_coin(c, first_month="2022-12")
        pred = pd.read_parquet(r5.pred_path("5min", c), columns=["date", "y", "set", "M10_bvc1m"])
        pred = pred[pred["set"] == "main"]
        gg = gate_5min_bars(m, mf, count, pred)
        for kk in ("rows", "missing", "nan_mismatch_M10"):
            g5[kk] += gg[kk]
        for kk in ("max_abs_y_diff", "max_abs_M10_diff"):
            g5[kk] = max(g5[kk], gg[kk])
        ev_days = pd.DatetimeIndex(pd.unique(pred["date"]))
        bars, chk = coin_volume_bars(m, mf, count, ev_days, loop_check=(k == 0))
        test_chk[c] = chk
        for s, bf in bars.items():
            b = bf[bf["complete_all"]]
            parts[s].append(
                pd.DataFrame(
                    {
                        "symbol": c,
                        "date": b["day"].to_numpy(),
                        "y": b["y"].to_numpy(),
                        "volume": b["volume"].to_numpy(),
                        "n": b["n"].to_numpy(),
                        "M4_bvc_t": b["M4_bvc_t"].to_numpy(),
                        "M3_bvc_normal": b["M3_bvc_normal"].to_numpy(),
                        "M10_bvc1m": b["M10_bvc1m"].to_numpy(),
                    }
                )
            )
        if k % 20 == 0:
            log(
                "D1 test",
                k,
                c,
                {s: chk[s]["bars_final"] for s in VB_SIZES},
                f"{time.time() - t0:.0f}s",
            )
    # ---- gate
    allchk = list(train_chk.values()) + list(test_chk.values())
    viol = {
        key: int(sum(ch[s][key] for ch in allchk for s in VB_SIZES))
        for key in (
            "viol_below_threshold",
            "viol_reached_before_last_minute",
            "viol_tail_ge_threshold",
            "viol_cross_midnight",
        )
    }
    loop = {
        f"{who}:{c}": {
            s: {
                "identical": chk[f"{s}_loop_identical"],
                "n_bars_vectorised_loop": chk[f"{s}_loop_n_bars"],
            }
            for s in VB_SIZES
        }
        for who, dd in (("train", train_chk), ("test", test_chk))
        for c, chk in dd.items()
        if "1/288_loop_identical" in chk
    }
    nan_min = int(sum(ch["nan_minutes_ohlcv_on_built_days"] for ch in allchk))
    gate: dict[str, Any] = {
        "five_minute_time_bars_reproduce_pred2": g5,
        "loop_check": loop,
        "invariant_violations": viol,
        "nan_minutes_ohlcv_on_built_days": nan_min,
    }
    gate["passed"] = bool(
        g5["missing"] == 0
        and g5["nan_mismatch_M10"] == 0
        and g5["max_abs_y_diff"] <= 1e-6
        and g5["max_abs_M10_diff"] <= 1e-6
        and all(v == 0 for v in viol.values())
        and nan_min == 0
        and all(x["identical"] for d in loop.values() for x in d.values())
        and len(loop) == 2
    )
    log("D1 gate", json.dumps(r5.clean(gate)))
    # ---- results
    res: dict[str, Any] = {}
    for s, K in VB_SIZES.items():
        g = pd.concat(parts[s], ignore_index=True)
        g["M0b_median"] = const[s]["value"]
        att = {
            key: int(sum(ch[s][key] for ch in test_chk.values()))
            for key in (
                "bars_built",
                "bars_on_eval_days",
                "bars_with_sigma",
                "bars_with_1m_bvc",
                "bars_final",
            )
        }
        att["main_coin_days"] = int(sum(ch["eval_days"] for ch in test_chk.values()))
        att["main_coin_days_with_reference"] = int(
            sum(ch["eval_days_with_reference"] for ch in test_chk.values())
        )
        n_cd = int(g[["symbol", "date"]].drop_duplicates().shape[0])
        res[s] = {
            "threshold": f"reference volume / {K}",
            "time_bar_equivalent": VB_TIME_EQUIV[s],
            "n_bars": len(g),
            "n_coins": int(g["symbol"].nunique()),
            "n_coin_days": n_cd,
            "mean_bars_per_coin_day": float(len(g) / n_cd),
            "median_trades_per_bar": float(np.median(g["n"])),
            "sd_y": float(g["y"].std()),
            "training_constant": const[s],
            "attrition_test": att,
            "metrics": {m_: metric_row(g, m_) for m_ in D1_EST},
        }
        log(
            "D1",
            s,
            {m_: (round(v["r2"], 4), round(v["mae"], 5)) for m_, v in res[s]["metrics"].items()},
            "n",
            len(g),
        )
    res["criterion"] = d1_criterion(res)
    res["training_checks"] = {c: {s: chk[s] for s in VB_SIZES} for c, chk in train_chk.items()}
    return res, gate


def d1_criterion(res: dict[str, Any]) -> dict[str, Any]:
    """Pre-stated rule of D1: uncalibrated whole-bar t0.25 BVC worse than the constant at the larger
    sizes (1/96, 1/24) and one-minute t0.25 BVC better than the constant and whole-bar BVC (t0.25
    and normal) at all three sizes; worse / better must hold for R2 and for MAE."""

    def worse(a: str, b: str, s: str) -> dict[str, bool]:
        M = res[s]["metrics"]
        return {"r2": M[a]["r2"] < M[b]["r2"], "mae": M[a]["mae"] > M[b]["mae"]}

    part_a = {s: worse("M4_bvc_t", "M0b_median", s) for s in ("1/96", "1/24")}
    part_b = {
        s: {b: worse(b, "M10_bvc1m", s) for b in ("M0b_median", "M4_bvc_t", "M3_bvc_normal")}
        for s in VB_SIZES
    }
    a_ok = all(all(v.values()) for v in part_a.values())
    b_ok = all(all(all(x.values()) for x in v.values()) for v in part_b.values())
    b_ok_t_only = all(
        all(v[b][k] for b in ("M0b_median", "M4_bvc_t") for k in ("r2", "mae"))
        for v in part_b.values()
    )
    return {
        "a_whole_bar_t_worse_than_constant_at_1_96_and_1_24": part_a,
        "a_holds": a_ok,
        "b_baseline_worse_than_one_minute_t": part_b,
        "b_holds": b_ok,
        "b_holds_if_whole_bar_means_t025_only": b_ok_t_only,
        "whole_bar_t_vs_constant_at_1_288": worse("M4_bvc_t", "M0b_median", "1/288"),
        "holds": bool(a_ok and b_ok),
    }


# ============================================================================ D2 degrees of freedom
def d2_df_sensitivity() -> tuple[dict[str, Any], dict[str, Any]]:
    main_coins, _ = r5.coin_lists()
    R2 = json.loads((Path(OUT) / "report2.json").read_text())["metrics"]
    store: dict[str, dict[str, list[NDArray[np.float64]]]] = {
        rule: {k: [] for k in ["y", "volume", *D2_DF]} for rule in ob.RULES
    }
    diff: dict[str, dict[str, Any]] = {
        rule: {"max_abs_t0.25_vs_M10": 0.0, "max_abs_normal_vs_M11": 0.0, "nan_recomputed": 0}
        for rule in ob.RULES
    }
    t0 = time.time()
    for k_, c in enumerate(main_coins):
        m = ob.load_minutes(c)
        mf = ob.minute_features(m).loc["2023-01-01":]
        valid = mf["bvc_t"].notna().to_numpy()
        z = mf["z"].to_numpy(float).copy()
        bt = mf["bvc_t"].to_numpy(float)
        # sigma 0 with a nonzero return: share 1 or 0 in the stored construction
        inf_m = np.isnan(z) & valid
        z[inf_m] = np.where(bt[inf_m] > 0.5, np.inf, -np.inf)
        sh: dict[str, NDArray[np.float64]] = {}
        for key, nu in D2_DF.items():
            p_ = norm.cdf(z) if nu is None else tdist.cdf(z, nu)
            sh[key] = np.where(valid, p_, np.nan)
        frames = [
            pd.DataFrame(
                {"bvc_t": sh[a], "bvc_n": sh[b], "volume": mf["volume"].to_numpy()}, index=mf.index
            )
            for a, b in D2_PAIRS
        ]
        for rule in ob.RULES:
            p = pd.read_parquet(
                r5.pred_path(rule, c),
                columns=["y", "volume", "set", "M10_bvc1m", "M11_bvc1m_normal"],
            )
            p = p[p["set"] == "main"]
            if not len(p):
                continue
            est: dict[str, NDArray[np.float64]] = {}
            for (a, b), fr in zip(D2_PAIRS, frames, strict=True):
                mb = ob.minute_bvc(fr, rule).reindex(p.index)
                est[a], est[b] = mb["bvc1m_t"].to_numpy(), mb["bvc1m_n"].to_numpy()
            d = diff[rule]
            d["max_abs_t0.25_vs_M10"] = max(
                d["max_abs_t0.25_vs_M10"],
                float(np.nanmax(np.abs(est["t0.25"] - p["M10_bvc1m"].to_numpy(float)))),
            )
            d["max_abs_normal_vs_M11"] = max(
                d["max_abs_normal_vs_M11"],
                float(np.nanmax(np.abs(est["normal"] - p["M11_bvc1m_normal"].to_numpy(float)))),
            )
            d["nan_recomputed"] += int(sum(np.isnan(v).sum() for v in est.values()))
            st = store[rule]
            st["y"].append(p["y"].to_numpy(float))
            st["volume"].append(p["volume"].to_numpy(float))
            for key in D2_DF:
                st[key].append(est[key])
        if k_ % 20 == 0:
            log("D2", k_, c, f"{time.time() - t0:.0f}s")
    res: dict[str, Any] = {}
    gate: dict[str, Any] = {}
    for rule in ob.RULES:
        g = pd.DataFrame({k: np.concatenate(v) for k, v in store[rule].items()})
        res[rule] = {
            "n_rows": len(g),
            "sd_y": float(g["y"].std()),
            **{key: metric_row(g, key) for key in D2_DF},
        }
        gr: dict[str, Any] = {
            "n_rows": len(g),
            "n_rows_report2": int(R2[rule]["n_rows"]),
            "r2_t0.25": res[rule]["t0.25"]["r2"],
            "r2_M10_report2": R2[rule]["M10_bvc1m"]["r2"],
            "r2_normal": res[rule]["normal"]["r2"],
            "r2_M11_report2": R2[rule]["M11_bvc1m_normal"]["r2"],
            **diff[rule],
        }
        gr["abs_diff_r2_t0.25"] = abs(gr["r2_t0.25"] - gr["r2_M10_report2"])
        gr["abs_diff_r2_normal"] = abs(gr["r2_normal"] - gr["r2_M11_report2"])
        gr["abs_diff_mae_t0.25"] = abs(res[rule]["t0.25"]["mae"] - R2[rule]["M10_bvc1m"]["mae"])
        gr["ok"] = bool(
            gr["n_rows"] == gr["n_rows_report2"]
            and gr["abs_diff_r2_t0.25"] <= 1e-6
            and gr["abs_diff_r2_normal"] <= 1e-6
            and gr["nan_recomputed"] == 0
            and gr["max_abs_t0.25_vs_M10"] <= 1e-6
            and gr["max_abs_normal_vs_M11"] <= 1e-6
        )
        gate[rule] = gr
        log(
            "D2",
            rule,
            {k: (round(res[rule][k]["r2"], 4), round(res[rule][k]["mae"], 5)) for k in D2_DF},
        )
    gate["passed"] = all(gate[r]["ok"] for r in ob.RULES)
    log("D2 gate", json.dumps(r5.clean(gate)))
    return res, gate


# ================================================================================== D3 placebos, D4
def _vpin_rows() -> pd.DataFrame:
    # index: open_time
    g = load("5min", ["date", "symbol", "y", "volume", "set", "bucket", *VPIN_SET[1:]])
    return g[g["set"] == "main"]


def tod_shuffle(
    y: NDArray[np.float64], index: pd.DatetimeIndex, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Within one coin: y permuted among the bars of the same UTC 5-minute slot (0..287) on
    different days; slots in order 0..287, one rng.permutation per slot."""
    slot = np.asarray(index.hour * 12 + index.minute // 5)
    out = np.array(y, copy=True)
    for k in range(TOD_SLOTS):
        pos = np.flatnonzero(slot == k)
        if len(pos):
            out[pos] = y[pos[rng.permutation(len(pos))]]
    return out


def d3_placebos() -> tuple[dict[str, Any], dict[str, Any]]:
    g = _vpin_rows()
    rng = np.random.default_rng(0)  # stream of report3.a1_vpin_equal / report2.vpin_analysis
    rng_tod = np.random.default_rng(0)  # separate stream for the new placebo
    keys = CHECK_KEYS + D3_KEYS
    rows: list[dict[str, Any]] = []
    n_log_dropped, n_log_rows, slot_bad = 0, 0, 0
    t0 = time.time()
    for k_, (s, x) in enumerate(_a1_rows(g)):
        xi = cast(pd.DatetimeIndex, x.index)
        sh = {m: x[m].to_numpy() for m in VPIN_SET}
        sh["plc_y"] = rng.permutation(sh["y"])
        sh["plc_M9"] = rng.permutation(sh["M9_mamba"])
        sh["plc_M4"] = rng.permutation(sh["M4_bvc_t"])
        dates = x["date"].to_numpy()
        ud = np.unique(dates)
        perm = dict(zip(ud, rng.permutation(ud), strict=True))
        order = np.argsort(np.array([perm[d] for d in dates]), kind="stable")
        sh["plc_y_day"] = sh["y"][order]
        slot_bad += int((np.asarray(xi.minute) % 5 != 0).sum() + (np.asarray(xi.second) != 0).sum())
        sh["plc_y_tod"] = tod_shuffle(sh["y"], xi, rng_tod)
        sh = {q: sh[q] for q in ["y", *keys]}
        vol, bsz = x["volume"].to_numpy(), x["bucket"].to_numpy()
        roll, _b = ds.vpin_equal(vol, sh, bsz)
        if len(roll) < 100:
            continue
        r: dict[str, Any] = {"symbol": s, "n_windows": len(roll)}
        r.update(_stats(roll, keys))  # linear (A1)
        pos = (roll[["y", "vc", *keys]] > 0).all(axis=1)  # log-linear (A14)
        n_log_dropped += int((~pos).sum())
        n_log_rows += len(pos)
        lr = roll[pos]
        lt, lvc = np.log(lr["y"]), np.log(lr["vc"])
        res_t = lt - np.polyval(np.polyfit(lvc, lt, 1), lvc)
        for m in keys:
            le = np.log(lr[m])
            res_e = le - np.polyval(np.polyfit(lvc, le, 1), lvc)
            r[f"logpcorr_{m}"] = float(np.corrcoef(res_t, res_e)[0, 1])
        dd = pd.to_datetime(pd.Series(dates)).diff().dt.days.fillna(0).to_numpy()  # restarted (A15)
        seg = np.cumsum(dd > 1)
        parts: list[pd.DataFrame] = []
        for kk in np.unique(seg):
            w = seg == kk
            if w.sum() < 200:
                continue
            rr, _bb = ds.vpin_equal(vol[w], {q: v[w] for q, v in sh.items()}, bsz[w])
            if len(rr):
                parts.append(rr)
        if parts:
            rr = pd.concat(parts, ignore_index=True)
            if len(rr) >= 100:
                r.update(_stats(rr, keys, prefix="reset_"))
                r["n_segments"] = len(parts)
        roll2, _b2 = ds.vpin_detail(vol, sh, bsz)  # bars not split (report2.vpin_analysis)
        if len(roll2) >= 100:
            r["ns_level_y"] = float(roll2["y"].mean())
            for m in keys:
                r[f"ns_level_{m}"] = float(roll2[m].mean())
        rows.append(r)
        if k_ % 20 == 0:
            log("D3", k_, s, f"{time.time() - t0:.0f}s")
    d = pd.DataFrame(rows).set_index("symbol")
    dr = d.dropna(subset=["reset_level_y"])
    dn = d.dropna(subset=["ns_level_y"])

    def cross(dd_: pd.DataFrame, pre: str, m: str) -> dict[str, Any]:
        lev, lev_y = dd_[f"{pre}level_{m}"].to_numpy(), dd_[f"{pre}level_y"].to_numpy()
        idx = np.arange(len(dd_))
        return {
            "corr": float(np.corrcoef(lev, lev_y)[0, 1]),
            "ci95": _boot_ci(idx, lambda k: np.corrcoef(lev[k], lev_y[k])[0, 1]),
            "n_coins": len(dd_),
        }

    def mean_ci(v: npt.ArrayLike) -> dict[str, Any]:
        v = np.asarray(v, dtype=float)
        return {
            "mean": float(np.nanmean(v)),
            "ci95": _boot_ci(v, np.nanmean),
            "n_coins": int(np.isfinite(v).sum()),
        }

    def column_set(m: str) -> dict[str, dict[str, Any]]:
        return {
            "linear_pcorr": mean_ci(d[f"pcorr_{m}"]),
            "loglinear_pcorr": mean_ci(d[f"logpcorr_{m}"]),
            "restarted_pcorr": mean_ci(dr[f"reset_pcorr_{m}"]),
            "cross_coin_split": cross(d, "", m),
            "cross_coin_not_split": cross(dn, "ns_", m),
        }

    res: dict[str, Any] = {
        "n_symbols": len(d),
        "n_symbols_restarted": len(dr),
        "n_symbols_not_split": len(dn),
        "loglinear_rows_dropped_nonpositive": n_log_dropped,
        "loglinear_rows": n_log_rows,
        "time_of_day": column_set("plc_y_tod"),
        "day": column_set("plc_y_day"),
    }
    # ---- gate
    R3 = json.loads((Path(OUT) / "report3.json").read_text())["A1_vpin_equal"]
    R4 = json.loads((Path(OUT) / "report4.json").read_text())
    A10, A14, A15 = (
        R4["A10_nosplit_cross"],
        R4["A14_A15"]["A14_log_pcorr"],
        R4["A14_A15"]["A15_gap_reset"],
    )
    v3 = pd.read_csv(Path(OUT) / "vpin3_by_symbol.csv").set_index("symbol")
    day = res["day"]
    gate: dict[str, Any] = {
        "day_linear_pcorr": [day["linear_pcorr"]["mean"], R3["plc_y_day"]["pcorr"]],
        "day_cross_split": [
            day["cross_coin_split"]["corr"],
            R3["plc_y_day"]["cross_symbol_level_corr"],
        ],
        "day_cross_split_ci95": [
            day["cross_coin_split"]["ci95"],
            R3["plc_y_day"]["cross_symbol_level_corr_ci95"],
        ],
        "day_cross_not_split": [
            day["cross_coin_not_split"]["corr"],
            A10["plc_y_day"]["cross_symbol_level_corr"],
        ],
        "day_cross_not_split_ci95": [
            day["cross_coin_not_split"]["ci95"],
            A10["plc_y_day"]["cross_symbol_level_corr_ci95"],
        ],
        "n_symbols": [
            res["n_symbols"],
            R3["n_symbols"],
            res["n_symbols_restarted"],
            A15["n_symbols"],
            res["n_symbols_not_split"],
            A10["n_symbols"],
        ],
        "same_coins_as_vpin3": bool(set(d.index) == set(v3.index)),
        "slot_not_on_5min_grid": slot_bad,
    }
    pc = {
        m: float(np.max(np.abs(d[f"pcorr_{m}"] - v3.loc[d.index, f"pcorr_{m}"])))
        for m in [*CHECK_KEYS, "plc_y_day"]
    }
    gate["max_abs_per_coin_linear_pcorr_vs_vpin3"] = pc
    gate["check_keys_abs_diff"] = {
        m: {
            "linear": abs(float(d[f"pcorr_{m}"].mean()) - R3[m]["pcorr"]),
            "loglinear": abs(float(d[f"logpcorr_{m}"].mean()) - A14[m]["mean"]),
            "restarted": abs(float(dr[f"reset_pcorr_{m}"].mean()) - A15[m]["pcorr"]),
            "cross_split": abs(cross(d, "", m)["corr"] - R3[m]["cross_symbol_level_corr"]),
            "cross_not_split": abs(cross(dn, "ns_", m)["corr"] - A10[m]["cross_symbol_level_corr"]),
        }
        for m in CHECK_KEYS
    }

    def close(a: Any, b: Any) -> bool:
        return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=TOL))

    gate["passed"] = bool(
        close(*gate["day_linear_pcorr"])
        and close(*gate["day_cross_split"])
        and close(*gate["day_cross_split_ci95"])
        and close(*gate["day_cross_not_split"])
        and close(*gate["day_cross_not_split_ci95"])
        and len(set(gate["n_symbols"])) == 1
        and gate["same_coins_as_vpin3"]
        and slot_bad == 0
        and max(pc.values()) <= TOL
        and max(v for x in gate["check_keys_abs_diff"].values() for v in x.values()) <= TOL
    )
    log("D3 gate", json.dumps(r5.clean(gate)))
    log(
        "D3",
        {
            pl: {c: (round(v.get("mean", v.get("corr")), 4)) for c, v in res[pl].items()}
            for pl in ("time_of_day", "day")
        },
    )
    return res, gate


def window_duration_days(
    index: pd.DatetimeIndex,
    volume: NDArray[np.float64],
    bucket_size: NDArray[np.float64],
    k: npt.ArrayLike,
    n: int = ds.VPIN_BUCKETS,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Calendar duration (days) of the n-bucket window ending with bucket k of
    downstream.equal_buckets: from the start of bucket k-n+1 (unit position k-n+1 of the cumulative
    bucket units) to the end of bucket k (position k+1). A position inside a 5-minute bar is placed
    by linear interpolation of the bar's five minutes in proportion to the bar's volume, as the
    pieces of equal_buckets. Also flags windows that contain a gap of more than one day between
    consecutive bars (days outside the universe)."""
    u = np.asarray(volume, dtype=float) / np.asarray(bucket_size, dtype=float)
    C = np.cumsum(u)
    # asi8 is missing from pandas-stubs
    t = index.asi8.astype(float)  # type: ignore[attr-defined]

    def at(q: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
        i = np.minimum(np.searchsorted(C, q, side="left"), len(C) - 1)
        prev = np.where(i > 0, C[np.maximum(i - 1, 0)], 0.0)
        return t[i] + np.clip((q - prev) / u[i], 0.0, 1.0) * BAR_NS, i

    k = np.asarray(k, dtype=float)
    ts, i0 = at(k - n + 1)
    te, i1 = at(k + 1)
    # asi8 is missing from pandas-stubs
    gaps = np.r_[0, np.cumsum(np.diff(index.asi8) > DAY_NS)]  # type: ignore[attr-defined]
    return (te - ts) / DAY_NS, (gaps[i1] - gaps[i0]) > 0


def d4_concentration_volume() -> tuple[dict[str, Any], dict[str, Any]]:
    g = _vpin_rows()
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for k_, (s, x) in enumerate(_a1_rows(g)):
        sh = {m: x[m].to_numpy() for m in ("y", "M4_bvc_t")}
        vol, bsz = x["volume"].to_numpy(), x["bucket"].to_numpy()
        roll, _b = ds.vpin_equal(vol, sh, bsz)
        if len(roll) < 100:
            continue
        dur, span = window_duration_days(
            cast(pd.DatetimeIndex, x.index), vol, bsz, roll.index.to_numpy()
        )
        lrv = -np.log(dur)
        r: dict[str, Any] = {
            "symbol": s,
            "n_windows": len(roll),
            "median_duration_days": float(np.median(dur)),
            "share_windows_spanning_gap": float(span.mean()),
        }
        r.update(_stats(roll, ["M4_bvc_t"]))
        for name, col in (("C", "vc"), ("vpin_true", "y"), ("vpin_M4_bvc_t", "M4_bvc_t")):
            r[f"corr_{name}_lrv"] = float(np.corrcoef(roll[col].to_numpy(), lrv)[0, 1])
        rows.append(r)
        if k_ % 20 == 0:
            log("D4", k_, s, f"{time.time() - t0:.0f}s")
    d = pd.DataFrame(rows).set_index("symbol")
    res: dict[str, Any] = {
        "n_symbols": len(d),
        "median_windows_per_coin": float(d["n_windows"].median()),
        "median_of_coin_median_duration_days": float(d["median_duration_days"].median()),
        "share_windows_spanning_gap_pooled": float(
            (d["share_windows_spanning_gap"] * d["n_windows"]).sum() / d["n_windows"].sum()
        ),
        "coins_with_gap_windows": int((d["share_windows_spanning_gap"] > 0).sum()),
    }
    for name in ("C", "vpin_true", "vpin_M4_bvc_t"):
        v = d[f"corr_{name}_lrv"].to_numpy()
        res[f"within_coin_corr_{name}_vs_minus_log_duration"] = {
            "mean": float(np.nanmean(v)),
            "ci95": _boot_ci(v, np.nanmean),
        }
    R3 = json.loads((Path(OUT) / "report3.json").read_text())["A1_vpin_equal"]
    gate: dict[str, Any] = {
        "n_symbols": [res["n_symbols"], R3["n_symbols"]],
        "corr_vc_true_mean": [float(d["corr_vc_true"].mean()), R3["corr_vc_true_mean"]],
        "corr_vc_M4_bvc_t_mean": [float(d["corr_vc_M4_bvc_t"].mean()), R3["M4_bvc_t"]["corr_vc"]],
        "true_level_mean": [float(d["level_y"].mean()), R3["true_level_mean"]],
        "min_coin_median_duration_days": float(np.nanmin(d["median_duration_days"])),
    }
    gate["passed"] = bool(
        gate["n_symbols"][0] == gate["n_symbols"][1]
        and all(
            abs(a - b) <= TOL
            for a, b in (
                gate["corr_vc_true_mean"],
                gate["corr_vc_M4_bvc_t_mean"],
                gate["true_level_mean"],
            )
        )
    )
    log("D4 gate", json.dumps(r5.clean(gate)))
    log("D4", {k: v for k, v in res.items() if k.startswith("within")})
    return res, gate


# ==================================================================================== choices, main
CHOICES = {
    "common": {
        "label": "all D results are later than supplement C (补充 D, written 2026-12-04T18:03:53Z "
        "before computing); descriptive only, no tests.",
        "data": "local USD-M one-minute klines (orderflow.bars.load_minutes; trades from "
        "report5.minutes_ext) and the stored predictions runs/orderflow/pred2_*; nothing after "
        "2026-08-31; nothing downloaded or trained.",
        "gates": "each part stops if its gate fails; tolerances: 1e-9 for quantities recomputed by "
        "identical code from the same inputs (D3, D4), 1e-6 where float64 recomputations are "
        "compared with stored float32 predictions (D1 time-bar check, D2).",
    },
    "D1": {
        "coin_days": "main-sample coin-days = distinct (coin, date) of the pred2_5min main rows "
        "(27,303; the sets at 15 minutes and 1 hour are identical, so one set serves all three "
        "sizes); 260 test coins.",
        "reference_volume": "sum of the one-minute base-asset volume per UTC day over all minute "
        "data of the coin (whether or not the day is in the universe); days with zero or no minute "
        "data are empty; mean of the non-empty days among the previous 30 calendar days, at least "
        "15 non-empty, else the coin-day is dropped (the x5 denominator of report5.daily_table, "
        "with base instead of quote volume). The D3 bucket column of pred2 uses the previous 30 "
        "daily-bar rows instead; D1 follows its own wording (calendar days).",
        "construction": "threshold = reference of the bar's own UTC day / 288, / 96, / 24. Minutes "
        "of the UTC day in time order, including minutes with zero volume; a bar closes at the "
        "first minute whose accumulated volume reaches the threshold (accumulated = difference of "
        "the day's float64 cumulative sums; a plain sequential loop gives identical bars, see "
        "gate); the next bar starts at the next minute from zero (the overshoot is not carried); "
        "the last incomplete bar of each day is dropped; no bar crosses midnight. Bars are built "
        "on the evaluated days and on the day before each (needed for sigma).",
        "y": "sum of taker-buy volume / sum of volume over the bar's minutes, clipped to [0, 1].",
        "whole_bar": "r = log(close of the last minute / open of the first minute); sigma = sample "
        "standard deviation (ddof = 1, as the rolling std of orderflow.bars.features) of r over "
        "the coin's bars of the same size on the previous calendar UTC day (built with that day's "
        "reference); fewer than 20 bars (including no bars because the previous day has no data or "
        "no reference) -> bar dropped; sigma = 0 -> z undefined -> dropped (features sets +-inf to "
        "NaN). z unclipped (as estimators.classic). Shares T_0.25(z) and Phi(z), uncalibrated.",
        "one_minute": "volume-weighted mean of the stored-construction minute shares "
        "orderflow.bars.minute_features bvc_t (z_k = minute log(close/open) / std of the previous "
        "1,440 minutes, min 720) with the rule of orderflow.bars.minute_bvc (NaN unless minutes "
        "with a defined share carry >= 99.9% of the bar's volume); implemented with "
        "np.add.reduceat over minute positions, because minute_bvc only bins by time; the same "
        "code applied to 5-minute UTC bins reproduces the stored y and M10_bvc1m (gate).",
        "evaluation_rows": "bars on main coin-days where whole-bar t0.25, whole-bar normal and "
        "one-minute t0.25 BVC are all defined (common rows, as usable2 for time bars); the "
        "attrition is reported.",
        "constant": "ten training coins, training period 2021-03-01..2022-12-31, no universe "
        "filter (as train2); volume bars by the same rules (reference from the coin's own minute "
        "data) and the same row rules as the test rows (sigma and one-minute BVC defined, as the "
        "time-bar median of train2 used usable2 rows); median of y pooled over the ten coins. The "
        "median over all complete training bars before the row rules is reported as a diagnostic "
        "only.",
        "metrics": "report2.metric_row: R2 = 1 - MSE / Var(y) with Var ddof = 0, MAE, sd of each "
        "estimate (ddof = 0); sd(y) with ddof = 1 as report2 metrics sd_y; trades per bar = sum of "
        "the one-minute count; n_coin_days counts evaluated coin-days with at least one row.",
        "criterion": '"larger sizes" = 1/96 and 1/24, the counterparts of 15 minutes and 1 hour '
        "where the time-bar whole-bar t0.25 BVC is worse than the constant (report2: R2 -0.67 and "
        '-4.32, against +0.096 at 5 minutes); "worse" / "better" must hold for both R2 and MAE; '
        '"whole-bar BVC" in the second clause = both whole-bar variants (t0.25 and normal); the '
        "reading with t0.25 only is reported as b_holds_if_whole_bar_means_t025_only, and every "
        "component is listed.",
    },
    "D2": {
        "rows": "pred2 main rows at 5min, 15min, 1h and 1d (report2 metrics n_rows; the rows of "
        "Table main and Table daily); y and volume from pred2.",
        "shares": "minute shares T_nu(z_k) and Phi(z_k) with z_k of "
        "orderflow.bars.minute_features, aggregated with orderflow.bars.minute_bvc (99.9% rule). "
        "Minutes whose sigma is 0 with a nonzero return have z = +-inf; the stored construction "
        "keeps them with share 1 or 0 (bvc_t is computed before +-inf are set to NaN), so they are "
        "kept with share 1 or 0 for every nu. Minutes before 2023-01-01 are dropped after the "
        "minute features are computed (bins aligned at UTC midnight, test rows start 2023-01-01).",
        "metrics": "report2.metric_row on float64 shares (report2 used the stored float32 values); "
        "nu = 0.25 and normal are recomputed and checked against the stored M10_bvc1m / "
        "M11_bvc1m_normal and the report2 R2 (gate, 1e-6).",
    },
    "D3": {
        "construction": "as report3.a1_vpin_equal: 5-minute pred2 main rows, coins with >= 30 days "
        "and >= 2,000 bars with a bucket size (report4._a1_rows), buckets = stored pred2 bucket "
        "column (previous-30-row mean daily volume / 50), bars split across buckets "
        "(downstream.vpin_equal), 50-bucket windows, coins with >= 100 windows: 154 coins.",
        "day_placebo": "the existing plc_y_day, rebuilt with the same np.random.default_rng(0) "
        "stream consumed per coin in the order plc_y, plc_M9, plc_M4, day permutation (as "
        "report2/report3/report4.a14_a15), so it equals the stored placebo coin by coin.",
        "time_of_day_placebo": "a separate np.random.default_rng(0) (so the existing streams are "
        "unchanged), consumed in coin order (sorted symbols, as groupby) and within a coin for "
        "slots 0..287 in order, one rng.permutation(n_slot) per slot; slot = hour * 12 + minute // "
        "5 of the bar open time (UTC); bars = the coin's evaluated bars after the bucket filter; y "
        "permuted among the bars of the slot on different days; volumes and bucket sizes "
        "unchanged.",
        "columns": "linear = report4._stats partial correlation (Table vpin, A1); log-linear = A14 "
        "(log VPIN residualized on log concentration; rows with any non-positive series dropped, "
        "filter over y, vc and every series computed here; rows dropped reported); restarted = A15 "
        "(segments at date gaps > 1 day, segments < 200 bars dropped, >= 100 windows); split "
        "cross-coin = correlation across coins of mean VPIN levels (A1); not split = "
        "downstream.vpin_detail (a bar joins the open bucket, as report2.vpin_analysis, coins with "
        ">= 100 windows) and the cross-coin correlation of A10.",
        "intervals": "report3._boot_ci (1,000 coin resamples, default_rng(0) per call) for every "
        "column; Table vpinrob prints intervals only for the cross-coin columns, the "
        "partial-correlation intervals are those of A1/A14/A15 in the json.",
        "gate_extra": "besides the pre-stated gate (day placebo 0.042; 0.24; 0.37), the A14/A15 "
        "series are recomputed in the same loop and must reproduce report3 A1, A14, A15 and A10.",
    },
    "D4": {
        "construction": "the D3 construction (split equal-volume buckets, 50-bucket windows, the "
        "same 154 coins); C-bar = 50-bucket mean of the bucket concentration index "
        "(downstream.equal_buckets vc).",
        "duration": "calendar time from the start of the window's first bucket to the end of its "
        "last bucket; a bucket boundary inside a 5-minute bar is placed by linear interpolation of "
        "the bar's five minutes in proportion to its volume (the pieces of equal_buckets); "
        "relative volume = -log(duration in days). Windows that contain days on which the coin was "
        "outside the universe count those days (calendar time, as worded); their share is "
        "reported.",
        "correlations": "Pearson correlation over all overlapping windows within coin (as Table "
        "vpin) of -log duration with C-bar, with true VPIN and with uncalibrated whole-bar t0.25 "
        "VPIN; mean across coins and report3._boot_ci interval (1,000, seed 0).",
    },
}

PARTS = {
    "D1": (d1_volume_bars, "D1_volume_bars"),
    "D2": (d2_df_sensitivity, "D2_df_sensitivity"),
    "D3": (d3_placebos, "D3_placebos"),
    "D4": (d4_concentration_volume, "D4_concentration_volume"),
}


def main(parts: list[str]) -> None:
    t_start = time.time()
    res: dict[str, Any] = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    res["spec"] = SPEC
    res.setdefault("choices", {})["common"] = CHOICES["common"]
    res.setdefault("gates", {})
    res.setdefault("runtime_seconds", {})
    log("report7 start", parts)
    for part in ("D1", "D2", "D3", "D4"):
        if part not in parts:
            continue
        fn, key = PARTS[part]
        t0 = time.time()
        out, gate = fn()
        res["gates"][part] = r5.clean(gate)
        res["choices"][part] = CHOICES[part]
        res["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if not gate["passed"]:
            res.pop(key, None)
            with RESULT.open("w") as fh:
                json.dump(res, fh, indent=1, allow_nan=False)
            log(part, "GATE FAILED; results not written; stopping")
            sys.exit(1)
        res[key] = r5.clean(out)
        res["runtime_seconds"][part] = time.time() - t0
        with RESULT.open("w") as fh:
            json.dump(res, fh, indent=1, allow_nan=False)
        log(part, "written", f"{time.time() - t0:.0f}s")
    log("report7 done", parts, f"{time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1:] or ["D1", "D2", "D3", "D4"])
