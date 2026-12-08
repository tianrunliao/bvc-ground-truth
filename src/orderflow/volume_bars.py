"""Volume bars at minute resolution (Section 12, Table volbars): bars that close at the first minute
at which the cumulative volume of the UTC day reaches a fraction (1/288, 1/96, 1/24) of the
previous-30-day mean daily volume, built from the one-minute klines, with the one-minute and
whole-bar BVC shares of each bar. Used by ``robustness.volume_bars`` and
``robustness.volume_bar_scale``; ``bar_frame`` is looked up at call time from this module, so the
latter can rebuild the bars with the number of minutes of each bar.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import norm
from scipy.stats import t as tdist

from orderflow import bars as ob
from orderflow.common import TOL
from orderflow.estimators import T_DF
from orderflow.panel import minutes_ext

VB_SIZES = {"1/288": 288, "1/96": 96, "1/24": 24}
VB_TIME_EQUIV = {"1/288": "5min", "1/96": "15min", "1/24": "1h"}
REF_DAYS, REF_MIN_DAYS = 30, 15
SIGMA_MIN_BARS = 20
MIN_SHARE_VALID = 0.999  # = orderflow.bars.minute_bvc


def reference_volume(minutes: pd.DataFrame) -> pd.Series:
    """Mean daily volume of the previous 30 calendar days per UTC day (days with zero or no minute
    data are empty; NaN unless at least 15 of the 30 days are non-empty); the x5 denominator of
    panel.daily_table, base volume."""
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
    """Plain sequential reference implementation of volume_bar_bounds (used only in the checks)."""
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


def check_5min_bars(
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


def load_coin(
    c: str, first_month: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, NDArray[np.float64]]:
    m = ob.load_minutes(c)
    mf = ob.minute_features(m)
    count = minutes_ext(c, first_month=first_month)["count"].reindex(m.index).to_numpy(float)
    return m, mf, count
