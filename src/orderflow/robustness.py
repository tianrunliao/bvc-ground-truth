"""Section 12 (robustness) and Appendix C: Table robust (in part) and Tables returns, volbars and
dfsens.

per_coin                      per-coin calibration slope and R2 of uncalibrated one-minute BVC
                              (5-minute and hourly bars, coins with at least 30 days).
previous_day_universe         Table robust: the MAE reductions of the three comparisons on the bars
                              of coins that were in the universe on the previous day.
negative_days                 Table robust: share of coin-days with a negative loss differential and
                              the largest day's share of the sum of squares.
return_definitions            Table returns: uncalibrated BVC with close-to-close returns and with a
                              seven-day sigma window.
volume_bars                   Table volbars: volume bars of 1/288, 1/96 and 1/24 of the
                              previous-30-day mean daily volume (orderflow.volume_bars): the
                              training-median constant, whole-bar t0.25 and normal BVC and
                              one-minute t0.25 BVC.
volume_bar_scale              Table volbars, lower panel: s, rho and the implied slope on volume
                              bars, and four groups of bars by their number of minutes.
degrees_of_freedom            Table dfsens: uncalibrated one-minute BVC with nu = 0.1, 0.25, 0.5,
                              1, 5 and the normal on the test coins.
degrees_of_freedom_training   Table dfsens, lower panel: the same on the training coins in the
                              training period, and rho and implied slopes on the test coins.

Reads the stored predictions (runs/orderflow/pred2_*), the local one-minute klines, the universe
membership (selectivity.data), train2_log.json, accuracy.json (metrics) and mechanism.json (scale);
volume_bar_scale and degrees_of_freedom_training read the volume_bars and degrees_of_freedom
results of this module. Trains nothing, downloads nothing, uses no data after 2026-08-31. The
checks of the last four parts stop the run if they fail.

    python -m orderflow.robustness [part ...]   # writes / merges runs/orderflow/robustness.json
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import norm
from scipy.stats import t as tdist

from orderflow import bars as ob
from orderflow import estimators as est
from orderflow import evaluate as ev
from orderflow import volume_bars as vb
from orderflow.common import (
    MIN_DAYS,
    PartResult,
    clean,
    coin_lists,
    load,
    load_key_rows,
    load_vpin_set,
    log,
    metric_row,
    pred_path,
    run_parts,
)
from orderflow.run import DEV, OUT, TRAIN
from orderflow.volume_bars import (
    VB_SIZES,
    VB_TIME_EQUIV,
    check_5min_bars,
    coin_volume_bars,
    day_bounds,
    load_coin,
)

RESULT = Path(OUT) / "robustness.json"
VB_EST = ["M0b_median", "M4_bvc_t", "M3_bvc_normal", "M10_bvc1m"]
DF_GRID = {"t0.1": 0.1, "t0.25": 0.25, "t0.5": 0.5, "t1": 1.0, "t5": 5.0, "normal": None}
DF_PAIRS = [
    ("t0.1", "t0.5"),
    ("t1", "t5"),
    ("t0.25", "normal"),
]  # two shares per ob.minute_bvc call
TOL_SCALE = 1e-9
TOL_TRAINING = 1e-12
MINUTE_GROUPS = 4


# ------------------------------------------------------ per coin, previous day, negative days


def per_coin_stats(preds: dict[str, pd.DataFrame]) -> dict[str, Any]:
    out = {}
    for rule in ("5min", "1h"):
        g = preds[rule]
        g = g[(g["set"] == "main") & g["M10_bvc1m"].notna()]
        days = g.groupby("symbol")["date"].nunique()
        sl_list, r2_list = [], []
        for s, x in g.groupby("symbol"):
            if days[s] < MIN_DAYS:
                continue
            e, y = x["M10_bvc1m"].to_numpy(), x["y"].to_numpy()
            sl_list.append(np.cov(e, y)[0, 1] / np.var(e, ddof=1))
            r2_list.append(1 - np.mean((e - y) ** 2) / np.var(y))
        sl, r2 = np.array(sl_list), np.array(r2_list)
        out[rule] = {
            "n_symbols": len(sl),
            "slope_median": float(np.median(sl)),
            "slope_q25": float(np.quantile(sl, 0.25)),
            "slope_q75": float(np.quantile(sl, 0.75)),
            "share_slope_08_12": float(((sl >= 0.8) & (sl <= 1.2)).mean()),
            "share_r2_positive": float((r2 > 0).mean()),
            "r2_median": float(np.median(r2)),
        }
    return out


def previous_day_universe() -> dict[str, Any]:
    from selectivity.data import load_membership

    member = load_membership()
    prev = member.shift(1, freq="D").stack()
    prev.index.names = ["date", "symbol"]
    pairs = {
        "M10_bvc1m_vs_M0b_median": ("M10_bvc1m", "M0b_median"),
        "M12_bvc1m_cal_vs_M5_bvc_cal": ("M12_bvc1m_cal", "M5_bvc_cal"),
        "M15_gbm_bvc1m_vs_M12_bvc1m_cal": ("M15_gbm_bvc1m", "M12_bvc1m_cal"),
    }
    cols = ["date", "symbol", "y", "set", *sorted({k for p in pairs.values() for k in p})]
    out = {}
    for rule in ob.RULES:
        g = load(rule, cols)
        g = g[g["set"] == "main"]
        keep = (
            prev.reindex(pd.MultiIndex.from_arrays([pd.to_datetime(g["date"]), g["symbol"]]))
            .fillna(False)
            .to_numpy(bool)
        )
        o: dict[str, Any] = {"n_rows": len(g), "share_kept": float(keep.mean())}
        for name, (a, b) in pairs.items():
            ea, eb = (g[a] - g["y"]).abs().to_numpy(float), (g[b] - g["y"]).abs().to_numpy(float)
            o[name] = {
                "all": float(1 - ea.mean() / eb.mean()),
                "prev_day": float(1 - ea[keep].mean() / eb[keep].mean()),
            }
        out[rule] = o
        print("previous_day_universe", rule, o, flush=True)
    return out


def negative_day_shares(preds: dict[str, pd.DataFrame]) -> dict[str, Any]:
    out = {}
    for rule, p in preds.items():
        g = p[p["set"] == "main"]
        for cname, a, b in (
            ("M12_bvc1m_cal_vs_M5_bvc_cal", "M12_bvc1m_cal", "M5_bvc_cal"),
            ("M15_gbm_bvc1m_vs_M12_bvc1m_cal", "M15_gbm_bvc1m", "M12_bvc1m_cal"),
            ("M10_bvc1m_vs_M0b_median", "M10_bvc1m", "M0b_median"),
        ):
            dd = ev.daily_differential(
                (g[a] - g["y"]).abs(), (g[b] - g["y"]).abs(), g["date"], g["symbol"]
            )
            ss = (dd - dd.mean()) ** 2
            out[f"{rule}_{cname}"] = {
                "share_negative_days": float((dd < 0).mean()),
                "max_day_share_of_ss": float(ss.max() / ss.sum()),
            }
    return out


def per_coin() -> dict[str, Any]:
    return per_coin_stats(load_vpin_set())


def negative_days() -> dict[str, Any]:
    return negative_day_shares(load_key_rows())


# ---------------------------------------------------------------- return and sigma definitions
W7 = {"5min": 2016, "15min": 672, "1h": 168, "1d": 30}
RETURN_KEYS = [
    "M0b_median",
    "M3_bvc_normal",
    "M4_bvc_t",
    "M11_bvc1m_normal",
    "M10_bvc1m",
    "M3_cc",
    "M4_cc",
    "M11_cc",
    "M10_cc",
    "M3_7d",
    "M4_7d",
]


def _minute_bvc_cc(minutes: pd.DataFrame) -> pd.DataFrame:
    """As orderflow.bars.minute_features, but with the close-to-close minute return
    log(close_t / close_{t-1})."""
    from scipy.stats import norm
    from scipy.stats import t as tdist

    from orderflow import bars as ob
    from orderflow.estimators import T_DF

    # numpy stubs type np.log(Series) as ndarray; at runtime the ufunc returns a Series
    r = cast(pd.Series, np.log(minutes["close"] / minutes["close"].shift(1)))
    sig = r.rolling(ob.MINUTE_WINDOW, min_periods=ob.MINUTE_MIN_PERIODS).std().shift(1)
    z = (r / sig).replace([np.inf, -np.inf], np.nan)
    m = pd.DataFrame(
        {"bvc_t": tdist.cdf(z, T_DF), "bvc_n": norm.cdf(z), "volume": minutes["volume"]},
        index=minutes.index,
    )
    m.loc[z.isna(), ["bvc_t", "bvc_n"]] = np.nan
    return m


def _zsig(r: pd.Series, w: int) -> pd.Series:
    s = r.rolling(w, min_periods=w // 2).std().shift(1)
    return (r / s).replace([np.inf, -np.inf], np.nan)


def return_definitions() -> dict[str, Any]:
    from scipy.stats import norm
    from scipy.stats import t as tdist

    from orderflow import bars as ob
    from orderflow.estimators import T_DF

    main_coins, _dev = coin_lists()
    acc: dict[str, dict[str, Any]] = {
        rule: {"n": 0, "n_main": 0, "sy": 0.0, "syy": 0.0, **{k: [0.0, 0.0] for k in RETURN_KEYS}}
        for rule in ob.RULES
    }
    check = {rule: {"max_abs_z_diff": 0.0, "max_abs_M10_diff": 0.0} for rule in ob.RULES}
    for k_, c in enumerate(main_coins):
        minutes = ob.load_minutes(c)
        mf = ob.minute_features(minutes)
        mcc = _minute_bvc_cc(minutes)
        for rule in ob.RULES:
            p = pd.read_parquet(pred_path(rule, c), columns=["y", "set", "z", *RETURN_KEYS[:5]])
            p = p[p["set"] == "main"]
            if not len(p):
                continue
            b = ob.aggregate(minutes, rule)
            # numpy stubs type np.log(Series) as ndarray; at runtime the ufunc returns a Series
            r_oc = cast(pd.Series, np.log(b["close"] / b["open"]))
            r_cc = cast(pd.Series, np.log(b["close"] / b["close"].shift(1)))
            z0 = _zsig(r_oc, ob.WINDOW[rule]).reindex(p.index)
            zc = _zsig(r_cc, ob.WINDOW[rule]).reindex(p.index)
            z7 = _zsig(r_oc, W7[rule]).reindex(p.index)
            m0 = ob.minute_bvc(mf, rule).reindex(p.index)
            m1 = ob.minute_bvc(mcc, rule).reindex(p.index)
            g = check[rule]
            g["max_abs_z_diff"] = max(
                g["max_abs_z_diff"],
                float(
                    np.nanmax(
                        np.abs(z0.clip(-ob.CLIP, ob.CLIP).to_numpy() - p["z"].to_numpy(float))
                    )
                ),
            )
            g["max_abs_M10_diff"] = max(
                g["max_abs_M10_diff"],
                float(np.nanmax(np.abs(m0["bvc1m_t"].to_numpy() - p["M10_bvc1m"].to_numpy(float)))),
            )
            est = {k: p[k].to_numpy(float) for k in RETURN_KEYS[:5]}
            est.update(
                {
                    "M3_cc": norm.cdf(zc.to_numpy()),
                    "M4_cc": tdist.cdf(zc.to_numpy(), T_DF),
                    "M11_cc": m1["bvc1m_n"].to_numpy(),
                    "M10_cc": m1["bvc1m_t"].to_numpy(),
                    "M3_7d": norm.cdf(z7.to_numpy()),
                    "M4_7d": tdist.cdf(z7.to_numpy(), T_DF),
                }
            )
            for kk, zs in (("M3_cc", zc), ("M4_cc", zc), ("M3_7d", z7), ("M4_7d", z7)):
                est[kk][zs.isna().to_numpy()] = np.nan
            y = p["y"].to_numpy(float)
            ok = np.isfinite(y) & np.all([np.isfinite(v) for v in est.values()], axis=0)
            a = acc[rule]
            a["n_main"] += len(y)
            a["n"] += int(ok.sum())
            a["sy"] += float(y[ok].sum())
            a["syy"] += float((y[ok] ** 2).sum())
            for kk, v in est.items():
                e = v[ok] - y[ok]
                a[kk][0] += float((e**2).sum())
                a[kk][1] += float(np.abs(e).sum())
        if k_ % 20 == 0:
            log("return_definitions", k_, c)
    out: dict[str, Any] = {"checks": check, "sigma_window_7d_bars": W7, "results": {}}
    for rule, a in acc.items():
        n = a["n"]
        var = a["syy"] / n - (a["sy"] / n) ** 2
        out["results"][rule] = {
            "n_main_rows": a["n_main"],
            "n_common_rows": n,
            **{k: {"r2": 1.0 - a[k][0] / n / var, "mae": a[k][1] / n} for k in RETURN_KEYS},
        }
    if max(max(v.values()) for v in check.values()) > 1e-4:
        raise SystemExit(f"return_definitions check failed: {check}")
    return out


# -------------------------------------------------------------------------------- volume bars


def volume_bars() -> tuple[dict[str, Any], dict[str, Any]]:
    main_coins, dev_coins = coin_lists()
    t0 = time.time()
    # ---- training coins, training period: the constant
    train: dict[str, dict[str, Any]] = {
        s: {"y_final": [], "y_all": [], "n_coins": 0} for s in VB_SIZES
    }
    train_chk: dict[str, dict[str, Any]] = {}
    for k, c in enumerate(dev_coins):
        m, mf, count = load_coin(c)
        days = day_bounds(cast(pd.DatetimeIndex, m.index))[0]
        # pandas-stubs do not allow comparing a DatetimeIndex with a date string
        ev_days = days[(days >= TRAIN[0]) & (days <= TRAIN[1])]  # type: ignore[operator]
        bars, chk = coin_volume_bars(m, mf, count, ev_days, loop_check=(k == 0))
        train_chk[c] = chk
        for s, bf in bars.items():
            train[s]["y_final"].append(bf.loc[bf["complete_all"], "y"].to_numpy())
            train[s]["y_all"].append(bf["y"].to_numpy())
            train[s]["n_coins"] += int(bf["complete_all"].any())
        log(
            "volume_bars train",
            c,
            {s: chk[s]["bars_final"] for s in VB_SIZES},
            f"{time.time() - t0:.0f}s",
        )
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
    log("volume_bars constants", {s: round(v["value"], 6) for s, v in const.items()})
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
        m, mf, count = load_coin(c, first_month="2022-12")
        pred = pd.read_parquet(pred_path("5min", c), columns=["date", "y", "set", "M10_bvc1m"])
        pred = pred[pred["set"] == "main"]
        gg = check_5min_bars(m, mf, count, pred)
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
                "volume_bars test",
                k,
                c,
                {s: chk[s]["bars_final"] for s in VB_SIZES},
                f"{time.time() - t0:.0f}s",
            )
    # ---- checks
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
    check: dict[str, Any] = {
        "five_minute_time_bars_reproduce_pred2": g5,
        "loop_check": loop,
        "invariant_violations": viol,
        "nan_minutes_ohlcv_on_built_days": nan_min,
    }
    check["passed"] = bool(
        g5["missing"] == 0
        and g5["nan_mismatch_M10"] == 0
        and g5["max_abs_y_diff"] <= 1e-6
        and g5["max_abs_M10_diff"] <= 1e-6
        and all(v == 0 for v in viol.values())
        and nan_min == 0
        and all(x["identical"] for d in loop.values() for x in d.values())
        and len(loop) == 2
    )
    log("volume_bars check", json.dumps(clean(check)))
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
            "metrics": {m_: metric_row(g, m_) for m_ in VB_EST},
        }
        log(
            "volume_bars",
            s,
            {m_: (round(v["r2"], 4), round(v["mae"], 5)) for m_, v in res[s]["metrics"].items()},
            "n",
            len(g),
        )
    res["criterion"] = volume_bar_criterion(res)
    res["training_checks"] = {c: {s: chk[s] for s in VB_SIZES} for c, chk in train_chk.items()}
    return res, check


def volume_bar_criterion(res: dict[str, Any]) -> dict[str, Any]:
    """The volume-bar statement of Section 12: uncalibrated whole-bar t0.25 BVC worse than the
    constant at the larger sizes (1/96, 1/24) and one-minute t0.25 BVC better than the constant
    and whole-bar BVC (t0.25 and normal) at all three sizes; worse / better must hold for R2 and
    for MAE."""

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


# ------------------------------------------------------------------------- volume-bar scale
_BAR_FRAME = vb.bar_frame


def _bar_frame_minutes(
    m: pd.DataFrame,
    bvc_t: NDArray[np.float64],
    count: NDArray[np.float64],
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
) -> pd.DataFrame:
    """volume_bars.bar_frame plus the number of one-minute rows in each bar (ends - starts + 1)
    and its clock span in minutes (diagnostic for missing minutes)."""
    bf = _BAR_FRAME(m, bvc_t, count, starts, ends)
    bf["n_minutes"] = (np.asarray(ends) - np.asarray(starts) + 1).astype(np.int64)
    span = (
        # asi8 is missing from pandas-stubs
        (m.index[ends].asi8 - m.index[starts].asi8) // (60 * 10**9) + 1  # type: ignore[attr-defined]
        if len(ends)
        else np.zeros(0, np.int64)
    )
    bf["clock_minutes"] = np.asarray(span, dtype=np.int64)
    return bf


def _slope_from_stored(rho: float, s: float, sd_y_ddof1: float, n: int) -> float:
    """Implied slope rho sd(y) / s as mechanism.scale (sd(y) and s both ddof = 0); the stored sd_y
    has ddof = 1 and is converted with the stored number of rows."""
    return rho * sd_y_ddof1 * np.sqrt((n - 1.0) / n) / s


def volume_bar_scale() -> tuple[dict[str, Any], dict[str, Any]]:
    VB = json.loads(RESULT.read_text())["volume_bars"]
    stored: dict[str, dict[str, Any]] = {}
    for size in VB_SIZES:
        n, sd_y = VB[size]["n_bars"], VB[size]["sd_y"]
        row: dict[str, Any] = {"n_bars": n, "sd_y": sd_y}
        for m_ in ("M10_bvc1m", "M4_bvc_t"):
            M = VB[size]["metrics"][m_]
            row[m_] = {
                "s": M["sd"],
                "rho": M["corr"],
                "implied_slope": _slope_from_stored(M["corr"], M["sd"], sd_y, n),
                "implied_slope_if_sd_y_ddof1": M["corr"] * sd_y / M["sd"],
            }
        stored[size] = row
    log(
        "volume_bar_scale stored",
        {
            s: {m: round(float(v[m]["implied_slope"]), 4) for m in ("M10_bvc1m", "M4_bvc_t")}
            for s, v in stored.items()
        },
    )
    main_coins, _ = coin_lists()
    parts: dict[str, list[pd.DataFrame]] = {size: [] for size in VB_SIZES}
    t0 = time.time()
    vb.bar_frame = _bar_frame_minutes  # runtime wrapper only; volume_bars.py is not changed
    try:
        for k, c in enumerate(main_coins):
            m, mf, count = vb.load_coin(c, first_month="2022-12")
            pred = pd.read_parquet(pred_path("5min", c), columns=["date", "y", "set", "M10_bvc1m"])
            pred = pred[pred["set"] == "main"]
            ev_days = pd.DatetimeIndex(pd.unique(pred["date"]))
            bars, _chk = vb.coin_volume_bars(m, mf, count, ev_days)
            for size, bf in bars.items():
                b = bf[bf["complete_all"]]
                parts[size].append(
                    pd.DataFrame(
                        {
                            "symbol": c,
                            "y": b["y"].to_numpy(),
                            "volume": b["volume"].to_numpy(),
                            "M10_bvc1m": b["M10_bvc1m"].to_numpy(),
                            "n_minutes": b["n_minutes"].to_numpy(),
                            "clock_minutes": b["clock_minutes"].to_numpy(),
                        }
                    )
                )
            if k % 40 == 0:
                log("volume_bar_scale test", k, c, f"{time.time() - t0:.0f}s")
    finally:
        vb.bar_frame = _BAR_FRAME
    check: dict[str, Any] = {}
    res: dict[str, Any] = {"stored_values": stored, "minute_groups": {}}
    for size in VB_SIZES:
        g = pd.concat(parts[size], ignore_index=True)
        g["M0b_median"] = VB[size]["training_constant"]["value"]
        m10, m0 = metric_row(g, "M10_bvc1m"), metric_row(g, "M0b_median")
        S = VB[size]["metrics"]
        gp: dict[str, Any] = {
            "n_bars": [len(g), VB[size]["n_bars"]],
            "n_coins": [int(g["symbol"].nunique()), VB[size]["n_coins"]],
            "M10_r2": [m10["r2"], S["M10_bvc1m"]["r2"]],
            "M10_mae": [m10["mae"], S["M10_bvc1m"]["mae"]],
            "M10_sd": [m10["sd"], S["M10_bvc1m"]["sd"]],
            "M10_corr": [m10["corr"], S["M10_bvc1m"]["corr"]],
            "M0b_mae": [m0["mae"], S["M0b_median"]["mae"]],
            "sd_y": [float(g["y"].std()), VB[size]["sd_y"]],
        }
        gp = {k: [*v, abs(v[0] - v[1])] for k, v in gp.items()}
        gp["bars_rows_differ_from_clock_minutes"] = int(
            (g["n_minutes"] != g["clock_minutes"]).sum()
        )
        gp["ok"] = bool(all(v[2] <= TOL_SCALE for k, v in gp.items() if isinstance(v, list)))
        check[size] = gp
        rank = g["n_minutes"].rank(method="first").to_numpy()
        grp = np.floor((rank - 1.0) * MINUTE_GROUPS / len(g)).astype(np.int64)
        rows: list[dict[str, Any]] = []
        for q in range(MINUTE_GROUPS):
            x = g[grp == q]
            y = x["y"].to_numpy(float)
            mr, mc = metric_row(x, "M10_bvc1m"), metric_row(x, "M0b_median")
            rows.append(
                {
                    "group": q + 1,
                    "n_bars": len(x),
                    "minutes_median": float(x["n_minutes"].median()),
                    "minutes_min": int(x["n_minutes"].min()),
                    "minutes_max": int(x["n_minutes"].max()),
                    "sd_y": float(x["y"].std()),
                    "M10_bvc1m": {
                        "s": mr["sd"],
                        "rho": mr["corr"],
                        "implied_slope": mr["corr"] * float(y.std()) / mr["sd"],
                        "r2": mr["r2"],
                        "mae": mr["mae"],
                    },
                    "M0b_median_mae": mc["mae"],
                }
            )
        res["minute_groups"][size] = rows
        log(
            "volume_bar_scale",
            size,
            [
                (
                    r["minutes_median"],
                    round(r["M10_bvc1m"]["implied_slope"], 3),
                    round(r["M10_bvc1m"]["r2"], 3),
                )
                for r in rows
            ],
        )
    check["passed"] = bool(all(check[s]["ok"] for s in VB_SIZES))
    log("volume_bar_scale check", json.dumps(clean(check)))
    return res, check


# ------------------------------------------------------------------------ degrees of freedom


def degrees_of_freedom() -> tuple[dict[str, Any], dict[str, Any]]:
    main_coins, _ = coin_lists()
    ACC = json.loads((Path(OUT) / "accuracy.json").read_text())["metrics"]
    store: dict[str, dict[str, list[NDArray[np.float64]]]] = {
        rule: {k: [] for k in ["y", "volume", *DF_GRID]} for rule in ob.RULES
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
        for key, nu in DF_GRID.items():
            p_ = norm.cdf(z) if nu is None else tdist.cdf(z, nu)
            sh[key] = np.where(valid, p_, np.nan)
        frames = [
            pd.DataFrame(
                {"bvc_t": sh[a], "bvc_n": sh[b], "volume": mf["volume"].to_numpy()}, index=mf.index
            )
            for a, b in DF_PAIRS
        ]
        for rule in ob.RULES:
            p = pd.read_parquet(
                pred_path(rule, c),
                columns=["y", "volume", "set", "M10_bvc1m", "M11_bvc1m_normal"],
            )
            p = p[p["set"] == "main"]
            if not len(p):
                continue
            est: dict[str, NDArray[np.float64]] = {}
            for (a, b), fr in zip(DF_PAIRS, frames, strict=True):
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
            for key in DF_GRID:
                st[key].append(est[key])
        if k_ % 20 == 0:
            log("degrees_of_freedom", k_, c, f"{time.time() - t0:.0f}s")
    res: dict[str, Any] = {}
    check: dict[str, Any] = {}
    for rule in ob.RULES:
        g = pd.DataFrame({k: np.concatenate(v) for k, v in store[rule].items()})
        res[rule] = {
            "n_rows": len(g),
            "sd_y": float(g["y"].std()),
            **{key: metric_row(g, key) for key in DF_GRID},
        }
        gr: dict[str, Any] = {
            "n_rows": len(g),
            "n_rows_stored": int(ACC[rule]["n_rows"]),
            "r2_t0.25": res[rule]["t0.25"]["r2"],
            "r2_M10_stored": ACC[rule]["M10_bvc1m"]["r2"],
            "r2_normal": res[rule]["normal"]["r2"],
            "r2_M11_stored": ACC[rule]["M11_bvc1m_normal"]["r2"],
            **diff[rule],
        }
        gr["abs_diff_r2_t0.25"] = abs(gr["r2_t0.25"] - gr["r2_M10_stored"])
        gr["abs_diff_r2_normal"] = abs(gr["r2_normal"] - gr["r2_M11_stored"])
        gr["abs_diff_mae_t0.25"] = abs(res[rule]["t0.25"]["mae"] - ACC[rule]["M10_bvc1m"]["mae"])
        gr["ok"] = bool(
            gr["n_rows"] == gr["n_rows_stored"]
            and gr["abs_diff_r2_t0.25"] <= 1e-6
            and gr["abs_diff_r2_normal"] <= 1e-6
            and gr["nan_recomputed"] == 0
            and gr["max_abs_t0.25_vs_M10"] <= 1e-6
            and gr["max_abs_normal_vs_M11"] <= 1e-6
        )
        check[rule] = gr
        log(
            "degrees_of_freedom",
            rule,
            {k: (round(res[rule][k]["r2"], 4), round(res[rule][k]["mae"], 5)) for k in DF_GRID},
        )
    check["passed"] = all(check[r]["ok"] for r in ob.RULES)
    log("degrees_of_freedom check", json.dumps(clean(check)))
    return res, check


def _nu_shares(mf: pd.DataFrame) -> list[pd.DataFrame]:
    """Minute shares T_nu(z_k) and Phi(z_k) of degrees_of_freedom (minutes with sigma 0 and a
    nonzero return keep share 1 or 0, as the stored construction)."""
    valid = mf["bvc_t"].notna().to_numpy()
    z = mf["z"].to_numpy(float).copy()
    bt = mf["bvc_t"].to_numpy(float)
    inf_m = np.isnan(z) & valid
    z[inf_m] = np.where(bt[inf_m] > 0.5, np.inf, -np.inf)
    sh: dict[str, NDArray[np.float64]] = {}
    for key, nu in DF_GRID.items():
        p_ = norm.cdf(z) if nu is None else tdist.cdf(z, nu)
        sh[key] = np.where(valid, p_, np.nan)
    return [
        pd.DataFrame(
            {"bvc_t": sh[a], "bvc_n": sh[b], "volume": mf["volume"].to_numpy()}, index=mf.index
        )
        for a, b in DF_PAIRS
    ]


def degrees_of_freedom_training() -> tuple[dict[str, Any], dict[str, Any]]:
    T2 = json.loads((Path(OUT) / "train2_log.json").read_text())
    MECH = json.loads((Path(OUT) / "mechanism.json").read_text())
    store: dict[str, dict[str, list[NDArray[np.float64]]]] = {
        rule: {k: [] for k in ["y", "volume", "bvc1m_t", *DF_GRID]} for rule in ob.RULES
    }
    diff: dict[str, dict[str, Any]] = {
        rule: {
            "max_abs_t0.25_vs_bvc1m_t": 0.0,
            "max_abs_normal_vs_bvc1m_n": 0.0,
            "nan_recomputed": 0,
        }
        for rule in ob.RULES
    }
    t0 = time.time()
    for c in DEV:  # train2 order
        minutes = ob.load_minutes(c)
        mf = ob.minute_features(minutes)
        mfi = mf.loc[TRAIN[0] : TRAIN[1] + " 23:59"]
        frs = _nu_shares(mfi)
        for rule in ob.RULES:
            f = ob.features(
                ob.aggregate(minutes, rule), rule, ob.minute_bvc(mf, rule)
            )  # = run.frames2
            sel = (
                f["usable2"] & (f["date"] >= TRAIN[0]) & (f["date"] <= TRAIN[1])
            )  # = run.train2 rows
            g = f[sel]
            e: dict[str, NDArray[np.float64]] = {}
            for (a, b), fr in zip(DF_PAIRS, frs, strict=True):
                mb = ob.minute_bvc(fr, rule).reindex(g.index)
                e[a], e[b] = mb["bvc1m_t"].to_numpy(), mb["bvc1m_n"].to_numpy()
            d = diff[rule]
            d["max_abs_t0.25_vs_bvc1m_t"] = max(
                d["max_abs_t0.25_vs_bvc1m_t"],
                float(np.max(np.abs(e["t0.25"] - g["bvc1m_t"].to_numpy(float)))),
            )
            d["max_abs_normal_vs_bvc1m_n"] = max(
                d["max_abs_normal_vs_bvc1m_n"],
                float(np.max(np.abs(e["normal"] - g["bvc1m_n"].to_numpy(float)))),
            )
            d["nan_recomputed"] += int(sum(np.isnan(v).sum() for v in e.values()))
            st = store[rule]
            st["y"].append(g["y"].to_numpy(float))
            st["volume"].append(g["volume"].to_numpy(float))
            st["bvc1m_t"].append(g["bvc1m_t"].to_numpy(float))
            for key in DF_GRID:
                st[key].append(e[key])
        log(
            "degrees_of_freedom_training train",
            c,
            {r: int(sum(len(v) for v in store[r]["y"])) for r in ob.RULES},
            f"{time.time() - t0:.0f}s",
        )
    res: dict[str, Any] = {"training_coins": {}, "test_coins": {}}
    check: dict[str, Any] = {}
    for rule in ob.RULES:
        g = pd.DataFrame({k: np.concatenate(v) for k, v in store[rule].items()})
        y = g["y"].to_numpy(float)
        row: dict[str, Any] = {"n_rows": len(g), "sd_y": float(g["y"].std())}
        for key in DF_GRID:
            mr = metric_row(g, key)
            row[key] = {
                "r2": mr["r2"],
                "mae": mr["mae"],
                "rho": mr["corr"],
                "s": mr["sd"],
                "implied_slope": mr["corr"] * float(y.std()) / mr["sd"],
            }
        res["training_coins"][rule] = row
        L = T2[rule]
        cal = est.fit_calibration(g["t0.25"].to_numpy(), y)
        gr: dict[str, Any] = {
            "n_rows": [len(g), L["n_train"]],
            "median_y": [float(np.median(y)), L["median"]],
            "cal_M12_on_t0.25": [list(cal), L["cal"]["M12_bvc1m_cal"]],
            **diff[rule],
        }
        gr["abs_diff_median"] = abs(gr["median_y"][0] - gr["median_y"][1])
        gr["abs_diff_cal"] = float(
            np.max(np.abs(np.asarray(cal) - np.asarray(L["cal"]["M12_bvc1m_cal"])))
        )
        gr["ok"] = bool(
            gr["n_rows"][0] == gr["n_rows"][1]
            and gr["abs_diff_median"] <= TOL_TRAINING
            and gr["abs_diff_cal"] <= TOL_TRAINING
            and gr["max_abs_t0.25_vs_bvc1m_t"] <= TOL_TRAINING
            and gr["max_abs_normal_vs_bvc1m_n"] <= TOL_TRAINING
            and gr["nan_recomputed"] == 0
        )
        # test coins, stored degrees_of_freedom values (not recomputed)
        D = json.loads(RESULT.read_text())["degrees_of_freedom"][rule]
        tr: dict[str, Any] = {"n_rows": D["n_rows"], "sd_y": D["sd_y"]}
        for key in DF_GRID:
            tr[key] = {
                "rho": D[key]["corr"],
                "s": D[key]["sd"],
                "implied_slope": _slope_from_stored(
                    D[key]["corr"], D[key]["sd"], D["sd_y"], D["n_rows"]
                ),
            }
        res["test_coins"][rule] = tr
        sc = MECH["scale"][rule]["M10_bvc1m"]
        gr["test_t0.25_implied_slope_vs_stored_scale_M10"] = [
            tr["t0.25"]["implied_slope"],
            sc["implied_slope"],
            abs(tr["t0.25"]["implied_slope"] - sc["implied_slope"]),
        ]
        gr["ok"] = bool(gr["ok"] and gr["test_t0.25_implied_slope_vs_stored_scale_M10"][2] <= 1e-6)
        check[rule] = gr
        log(
            "degrees_of_freedom_training",
            rule,
            {k: (round(row[k]["r2"], 4), round(row[k]["implied_slope"], 3)) for k in DF_GRID},
        )
    check["passed"] = bool(all(check[r]["ok"] for r in ob.RULES))
    check["note"] = (
        "train2_log.json stores, for the training rows, n_train, the median of y and the M12 "
        "calibration fitted on the one-minute t0.25 BVC; nothing stored covers the one-minute "
        "normal BVC or the other nu on the training rows, so those are checked against the stored "
        "construction (orderflow.bars.minute_bvc bvc1m_n of the same rows) only."
    )
    log("degrees_of_freedom_training check", json.dumps(clean(check)))
    return res, check


CHOICES = {
    "common": {
        "data": (
            "the stored predictions runs/orderflow/pred2_*, the local USD-M one-minute klines "
            "(orderflow.bars.load_minutes; trades from panel.minutes_ext), the universe membership "
            "of selectivity.data, train2_log.json and the result files accuracy.json and "
            "mechanism.json; nothing after 2026-08-31; nothing downloaded or trained."
        ),
        "checks": (
            "volume_bars, volume_bar_scale, degrees_of_freedom and degrees_of_freedom_training "
            "stop if their check fails, return_definitions if its stored-construction differences "
            "exceed 1e-4; tolerances: 1e-6 where float64 recomputations are compared with stored "
            "float32 predictions (volume_bars time-bar check, degrees_of_freedom), 1e-9 for "
            "volume_bar_scale (rebuilt volume bars), 1e-12 for degrees_of_freedom_training "
            "(identical code on identical inputs), which also checks its derivation of the "
            "test-coin implied slope against mechanism.json scale (1e-6, stored float32 "
            "predictions there)."
        ),
    },
    "volume_bars": {
        "coin_days": (
            "main-sample coin-days = distinct (coin, date) of the pred2_5min main rows (27,303; "
            "the sets at 15 minutes and 1 hour are identical, so one set serves all three sizes); "
            "260 test coins."
        ),
        "reference_volume": (
            "sum of the one-minute base-asset volume per UTC day over all minute data of the coin "
            "(whether or not the day is in the universe); days with zero or no minute data are "
            "empty; mean of the non-empty days among the previous 30 calendar days, at least 15 "
            "non-empty, else the coin-day is dropped (the x5 denominator of panel.daily_table, "
            "with base instead of quote volume). The bucket column of pred2 (equal-volume VPIN) "
            "uses the previous 30 daily-bar rows instead; the volume bars use calendar days."
        ),
        "construction": (
            "threshold = reference of the bar's own UTC day / 288, / 96, / 24. Minutes of the UTC "
            "day in time order, including minutes with zero volume; a bar closes at the first "
            "minute whose accumulated volume reaches the threshold (accumulated = difference of "
            "the day's float64 cumulative sums; a plain sequential loop gives identical bars, see "
            "checks); the next bar starts at the next minute from zero (the overshoot is not "
            "carried); the last incomplete bar of each day is dropped; no bar crosses midnight. "
            "Bars are built on the evaluated days and on the day before each (needed for sigma)."
        ),
        "y": "sum of taker-buy volume / sum of volume over the bar's minutes, clipped to [0, 1].",
        "whole_bar": (
            "r = log(close of the last minute / open of the first minute); sigma = sample standard "
            "deviation (ddof = 1, as the rolling std of orderflow.bars.features) of r over the "
            "coin's bars of the same size on the previous calendar UTC day (built with that day's "
            "reference); fewer than 20 bars (including no bars because the previous day has no "
            "data or no reference) -> bar dropped; sigma = 0 -> z undefined -> dropped (features "
            "sets +-inf to NaN). z unclipped (as estimators.classic). Shares T_0.25(z) and Phi(z), "
            "uncalibrated."
        ),
        "one_minute": (
            "volume-weighted mean of the stored-construction minute shares "
            "orderflow.bars.minute_features bvc_t (z_k = minute log(close/open) / std of the "
            "previous 1,440 minutes, min 720) with the rule of orderflow.bars.minute_bvc (NaN "
            "unless minutes with a defined share carry >= 99.9% of the bar's volume); implemented "
            "with np.add.reduceat over minute positions, because minute_bvc only bins by time; the "
            "same code applied to 5-minute UTC bins reproduces the stored y and M10_bvc1m (checks)."
        ),
        "evaluation_rows": (
            "bars on main coin-days where whole-bar t0.25, whole-bar normal and one-minute t0.25 "
            "BVC are all defined (common rows, as usable2 for time bars); the attrition is "
            "reported."
        ),
        "constant": (
            "ten training coins, training period 2021-03-01..2022-12-31, no universe filter (as "
            "train2); volume bars by the same rules (reference from the coin's own minute data) "
            "and the same row rules as the test rows (sigma and one-minute BVC defined, as the "
            "time-bar median of train2 used usable2 rows); median of y pooled over the ten coins. "
            "The median over all complete training bars before the row rules is reported as a "
            "diagnostic only."
        ),
        "metrics": (
            "common.metric_row: R2 = 1 - MSE / Var(y) with Var ddof = 0, MAE, sd of each estimate "
            "(ddof = 0); sd(y) with ddof = 1 as accuracy.json metrics sd_y; trades per bar = sum "
            "of the one-minute count; n_coin_days counts evaluated coin-days with at least one row."
        ),
        "criterion": (
            '"larger sizes" = 1/96 and 1/24, the counterparts of 15 minutes and 1 hour where the '
            "time-bar whole-bar t0.25 BVC is worse than the constant (accuracy.json metrics: R2 "
            '-0.67 and -4.32, against +0.096 at 5 minutes); "worse" / "better" must hold for both '
            'R2 and MAE; "whole-bar BVC" in the second part = both whole-bar variants (t0.25 and '
            "normal); the reading with t0.25 only is reported as "
            "b_holds_if_whole_bar_means_t025_only, and every component is listed."
        ),
    },
    "volume_bar_scale": {
        "stored": (
            "s = stored sd (ddof 0) and rho = stored corr of robustness.volume_bars metrics; "
            "implied slope = rho sd(y) / s with sd(y) and s both ddof 0 as mechanism.scale, sd(y) "
            "obtained from the stored sd_y (ddof 1) times sqrt((n-1)/n) with the stored n_bars; "
            "the slope with the ddof-1 sd_y as stored is also listed (they differ by a factor "
            "below 1 + 1e-6)."
        ),
        "rebuild": (
            "test coins, main coin-days, bars rebuilt with volume_bars.coin_volume_bars / "
            "volume_bar_bounds / bar_frame and volume_bars.load_coin (volume_bars.bar_frame "
            "wrapped at runtime to add the number of minutes of each bar; volume_bars.py is not "
            "changed); rows = bars where whole-bar t0.25, whole-bar normal and one-minute t0.25 "
            "BVC are all defined (robustness.volume_bars rows); constant = stored "
            "robustness.volume_bars training constant. Check: pooled n, R2, MAE, sd and corr of "
            "one-minute BVC and the constant MAE equal robustness.volume_bars (1e-9)."
        ),
        "minutes": (
            "number of minutes of a bar = number of one-minute klines in it (last position - first "
            "position + 1 in the loaded minute frame, zero-volume minutes included); bars whose "
            "clock span differs from it (missing minutes) are counted in the checks."
        ),
        "groups": (
            "four equal-frequency groups per size over all coins pooled (coins in sorted order, "
            "bars in time order), by rank of the number of minutes with ties broken by row order "
            "(as panel.elasticity_cells and tertiles), group = floor((rank-1) x 4 / N); bars with "
            "the same number of minutes can fall in two adjacent groups (min and max reported)."
        ),
        "group_metrics": (
            "common.metric_row within the group: R2 = 1 - MSE / Var(y) with the group variance "
            "(ddof 0), MAE, s = sd (ddof 0), rho; implied slope = rho sd(y) / s with ddof 0 "
            "(mechanism.scale); sd(y) reported with ddof 1 (as robustness.volume_bars sd_y); "
            "constant MAE of the stored training constant."
        ),
    },
    "degrees_of_freedom": {
        "rows": (
            "pred2 main rows at 5min, 15min, 1h and 1d (accuracy.json metrics n_rows; the rows of "
            "Table main and Table daily); y and volume from pred2."
        ),
        "shares": (
            "minute shares T_nu(z_k) and Phi(z_k) with z_k of orderflow.bars.minute_features, "
            "aggregated with orderflow.bars.minute_bvc (99.9% rule). Minutes whose sigma is 0 with "
            "a nonzero return have z = +-inf; the stored construction keeps them with share 1 or 0 "
            "(bvc_t is computed before +-inf are set to NaN), so they are kept with share 1 or 0 "
            "for every nu. Minutes before 2023-01-01 are dropped after the minute features are "
            "computed (bins aligned at UTC midnight, test rows start 2023-01-01)."
        ),
        "metrics": (
            "common.metric_row on float64 shares (accuracy.metrics used the stored float32 "
            "values); nu = 0.25 and normal are recomputed and checked against the stored M10_bvc1m "
            "/ M11_bvc1m_normal and the R2 of accuracy.json metrics (check, 1e-6)."
        ),
    },
    "degrees_of_freedom_training": {
        "rows": (
            "ten training coins (run.DEV, train2 order), training period 2021-03-01..2022-12-31, "
            "rows of run.train2: usable2 bars of ob.features(ob.aggregate(minutes, rule), rule, "
            "ob.minute_bvc(mf, rule)) (= run.frames2 without the intrabar windows), no universe "
            "filter, pooled over coins."
        ),
        "shares": (
            "as robustness.degrees_of_freedom: minute shares T_nu(z_k) and Phi(z_k) of "
            "orderflow.bars.minute_features z (sigma-0 minutes with a nonzero return keep share 1 "
            "or 0), aggregated with orderflow.bars.minute_bvc (99.9% rule); minute features "
            "computed on the full history, then restricted to the training period (bins aligned at "
            "UTC midnight)."
        ),
        "metrics": (
            "common.metric_row: R2 (Var ddof 0), MAE, rho = corr, s = sd (ddof 0); implied slope "
            "rho sd(y) / s with ddof 0 (mechanism.scale); sd_y ddof 1 (as accuracy.metrics / "
            "robustness.degrees_of_freedom)."
        ),
        "test_coins": (
            "robustness.degrees_of_freedom stored corr and sd (not recomputed); implied slope with "
            "the stored sd_y (ddof 1) converted to ddof 0 with the stored n_rows, as in "
            "robustness.volume_bar_scale."
        ),
        "checks": (
            "n rows = train2_log n_train; median of y = train2_log median; the M12 calibration "
            "(orderflow.estimators.fit_calibration) refitted on the recomputed t0.25 shares = "
            "train2_log cal M12_bvc1m_cal; t0.25 and normal shares equal the stored construction "
            "bvc1m_t / bvc1m_n of the same rows (all 1e-12)."
        ),
    },
}
PARTS: dict[str, Callable[[], PartResult]] = {
    "per_coin": per_coin,
    "previous_day_universe": previous_day_universe,
    "negative_days": negative_days,
    "return_definitions": return_definitions,
    "volume_bars": volume_bars,
    "volume_bar_scale": volume_bar_scale,
    "degrees_of_freedom": degrees_of_freedom,
    "degrees_of_freedom_training": degrees_of_freedom_training,
}


def main(parts: list[str]) -> None:
    run_parts(
        "robustness",
        PARTS,
        parts,
        CHOICES,
        cleaned=(
            "return_definitions",
            "volume_bars",
            "volume_bar_scale",
            "degrees_of_freedom",
            "degrees_of_freedom_training",
        ),
    )


if __name__ == "__main__":
    main(sys.argv[1:] or list(PARTS))
