"""Section 9.4 (predictive content of VPIN): Table vpinpred.

regressions   in-sample predictive regressions of the next hour's (and the next six hours') log
              realized volatility of the 154 coins of Table vpin on the latest 50-bucket VPIN of
              uncalibrated whole-bar t0.25 BVC (and of one-minute t0.25 and whole-bar normal BVC),
              the concentration index C-bar and true VPIN, with the current-hour and trailing
              24-hour log realized volatility, log relative volume, UTC hour-of-day dummies, coin
              fixed effects and Driscoll-Kraay standard errors (24 hourly lags): R1-R5.
controls      R1-R5 without the volatility and volume controls, and R0 (the controls only).
lags          R1, R3 and R4 with 48, 168 and 336 hourly lags in the Driscoll-Kraay errors.
halves        R1, R3 and R4 at the 1-hour horizon on the two halves of the sample split at
              2024-11-01.

controls, lags and halves share one computation, which first reproduces the stored regressions
results (its checks are stored with controls).

Reads the stored 5-minute predictions (runs/orderflow/pred2_5min), vpin_equal_buckets_by_coin.csv
(vpin.equal_volume_buckets; the coins must be the same) and the local one-minute klines of the test
period; trains nothing, downloads nothing, uses no data outside 2023-01-01..2026-08-31.

    python -m orderflow.vpin_prediction [part ...]   # writes / merges vpin_prediction.json
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import statsmodels.api as sm
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from orderflow import bars as ob
from orderflow import downstream as ds
from orderflow.common import PartResult, check_failed, clean, load, log, run_parts, vpin_rows
from orderflow.panel import demean, driscoll_kraay
from orderflow.run import OUT, TEST

RESULT = Path(OUT) / "vpin_prediction.json"
TEST_START = pd.Timestamp(TEST[0])


# forecast origins h: every UTC hour of the test period
HOURS = pd.date_range(TEST_START, ob.LAST_DAY + pd.Timedelta(hours=23), freq="h")


# asi8 is missing from pandas-stubs
HOURS_NS: NDArray[np.int64] = HOURS.asi8  # type: ignore[attr-defined]
BAR = pd.Timedelta(minutes=5)
HOUR_NS = 3600 * 10**9
BARS_PER_HOUR = 12
TRAIL_HOURS = 24  # trailing window of the realized-volatility and volume controls
STALE_HOURS = 24  # the last bucket of the hourly VPIN value must end within 24 hours before h
MIN_WINDOWS = 100  # Table vpin: coins with at least 100 rolling values
HORIZONS = {"1h": 1, "6h": 6}  # hours ahead
DK_LAGS = 24
ALPHA = 0.05
TOL_REG = 1e-8


# VPIN series: regression name -> pred2_5min share column (bucket imbalances of downstream)
SHARES = {
    "vpin_y": "y",
    "vpin_M4": "M4_bvc_t",
    "vpin_M10": "M10_bvc1m",
    "vpin_M3": "M3_bvc_normal",
}
BVC = {"M4_bvc_t": "vpin_M4", "M10_bvc1m": "vpin_M10", "M3_bvc_normal": "vpin_M3"}
STANDARDIZED = [*SHARES, "C"]  # C = C-bar, the 50-bucket mean concentration index (vc)
CONTROLS = ["lrv_cur", "lrv_24h", "lvol_ratio"]
HOD = [f"hod_{k:02d}" for k in range(1, 24)]  # UTC hour of h; hour 0 is the reference


# "bvc" stands for the BVC-VPIN of the version; R4 and R5 contain no BVC-VPIN (run once, with M4)
REGRESSIONS: dict[str, tuple[str, ...]] = {
    "R1": ("bvc",),
    "R2": ("bvc", "C"),
    "R3": ("bvc", "C", "vpin_y"),
    "R4": ("vpin_y",),
    "R5": ("vpin_y", "C"),
}
REGRESSIONS_REPEATED = ("R1", "R2", "R3")
DK_LAG_GRID = (48, 168, 336)  # lags: Driscoll-Kraay lags in hours (two days, one week, two weeks)
HALF_SPLIT = "2024-11-01"  # halves: first hour of the second half (about the midpoint)
SPLIT_REGS = ("R1", "R3")  # lags and halves: per BVC version, plus R4 (true VPIN alone)
TOL_FIT = 1e-10  # check: dk_fit against the stored regressions results
TOL_FIT_SE = 1e-8  # check: statsmodels DK standard errors against the calendar-hour formula


# ------------------------------------------------------------------------- bucket end times


def equal_buckets_end(
    volume: npt.ArrayLike, bucket_size: npt.ArrayLike, shares: Mapping[str, npt.ArrayLike]
) -> tuple[pd.DataFrame, NDArray[np.intp]]:
    """downstream.equal_buckets (the same statements, so the same table; checked) plus,
    for every bucket, the position of the bar in which it ends: the bar of its last piece, i.e. the
    bar in which the cumulative bucket units reach the bucket's upper integer."""
    u = np.asarray(volume, dtype=float) / np.asarray(bucket_size, dtype=float)
    none = np.empty(0, dtype=np.intp)
    if len(u) == 0:
        return pd.DataFrame(), none
    C = np.cumsum(u)
    K = int(np.floor(C[-1] + 1e-12))
    if K < 1:
        return pd.DataFrame(), none
    pts = np.unique(np.concatenate([[0.0], C, np.arange(1, K + 1, dtype=float)]))
    length = np.diff(pts)
    mid = 0.5 * (pts[:-1] + pts[1:])
    bar = np.minimum(np.searchsorted(C, mid, side="right"), len(u) - 1)
    bucket = np.floor(mid).astype(np.int64)
    keep = (bucket < K) & (length > 0)
    bar, bucket, length = bar[keep], bucket[keep], length[keep]
    L = np.bincount(bucket, weights=length, minlength=K)
    out: dict[str, NDArray[np.float64]] = {}
    for name, s in shares.items():
        B = np.bincount(bucket, weights=np.asarray(s, dtype=float)[bar] * length, minlength=K)
        out[name] = np.abs(2.0 * B / L - 1.0)
    out["vc"] = np.sqrt(np.bincount(bucket, weights=length**2, minlength=K)) / L
    last_piece = np.searchsorted(bucket, np.arange(K), side="right") - 1
    return pd.DataFrame(out), bar[last_piece].astype(np.intp)


def crossing_bar(
    volume: npt.ArrayLike, bucket_size: npt.ArrayLike, n_buckets: int
) -> NDArray[np.intp]:
    """Bar in which bucket k = 0..n_buckets-1 ends, from the definition: the first bar whose
    cumulative bucket units reach k + 1 (the bar vpin.window_duration_days uses for the end of
    bucket k); the last bucket, whose end may exceed the final cumulative sum by up to 1e-12 (the
    rounding of K in equal_buckets), ends in the last bar."""
    C = np.cumsum(np.asarray(volume, dtype=float) / np.asarray(bucket_size, dtype=float))
    k1 = np.arange(1, n_buckets + 1, dtype=float)
    return np.minimum(np.searchsorted(C, k1, side="left"), len(C) - 1).astype(np.intp)


# --------------------------------------------------------------------------- hourly variables


def fwd_sum(x: NDArray[Any], k: int) -> NDArray[np.float64]:
    """x[h] + ... + x[h + k - 1] for every h (NaN where the window runs past the end)."""
    out = np.full(len(x), np.nan)
    if len(x) >= k:
        out[: len(x) - k + 1] = sliding_window_view(np.asarray(x, dtype=float), k).sum(axis=1)
    return out


def back_sum(x: NDArray[Any], k: int) -> NDArray[np.float64]:
    """x[h - k] + ... + x[h - 1] for every h (NaN where the window starts before the beginning)."""
    out = np.full(len(x), np.nan)
    if len(x) > k:
        out[k:] = fwd_sum(x, k)[: len(x) - k]
    return out


def half_log(s: NDArray[np.float64], ok: NDArray[np.bool_]) -> NDArray[np.float64]:
    """0.5 log s where ok and s > 0, else NaN (a sum of squared returns of 0 has no logarithm)."""
    good = ok & (s > 0)
    return np.where(good, 0.5 * np.log(np.where(good, s, 1.0)), np.nan)


def hourly_rv(bars5: pd.DataFrame, main: NDArray[np.bool_]) -> pd.DataFrame:
    """Dependent variables and controls for every forecast origin h of HOURS, from the coin's
    5-minute klines (orderflow.bars.aggregate: bars without volume are absent) with r = log(close /
    open) of each bar. lrv_next_<H> = 0.5 log sum r^2 over [h, h + H) if all 12 H bars exist and
    every hour of the window lies on a main-sample day of the coin (``main``, per hour of HOURS);
    lrv_cur over [h - 1, h) (12 bars), lrv_24h over [h - 24, h) (288 bars), lvol_ratio = log(volume
    of [h - 1, h) / (volume of [h - 24, h) / 24)), each requiring its bars to be complete."""
    hour = cast(pd.DatetimeIndex, bars5.index).floor("h")
    r = np.log(bars5["close"].to_numpy() / bars5["open"].to_numpy())
    agg = (
        pd.DataFrame(
            {"n": np.ones(len(r)), "s2": r**2, "vol": bars5["volume"].to_numpy()}, index=hour
        )
        .groupby(level=0)
        .sum()
        .reindex(HOURS, fill_value=0.0)
    )
    n, s2, vol = (agg[c].to_numpy() for c in ("n", "s2", "vol"))
    out: dict[str, NDArray[Any]] = {}
    for name, k in HORIZONS.items():
        ok = (fwd_sum(n, k) == k * BARS_PER_HOUR) & (fwd_sum(main, k) == k)
        sk = fwd_sum(s2, k)
        out[f"complete_{name}"] = ok
        out[f"zero_rv_{name}"] = ok & (sk == 0)
        out[f"lrv_next_{name}"] = half_log(sk, ok)
    ok1 = back_sum(n, 1) == BARS_PER_HOUR
    ok24 = back_sum(n, TRAIL_HOURS) == TRAIL_HOURS * BARS_PER_HOUR
    s1, s24 = back_sum(s2, 1), back_sum(s2, TRAIL_HOURS)
    out["complete_controls"] = ok1 & ok24
    out["zero_rv_controls"] = ok1 & ok24 & ((s1 == 0) | (s24 == 0))
    out["lrv_cur"] = half_log(s1, ok1)
    out["lrv_24h"] = half_log(s24, ok24)
    v1, v24 = back_sum(vol, 1), back_sum(vol, TRAIL_HOURS)
    okv = ok1 & ok24
    out["lvol_ratio"] = np.where(
        okv, np.log(np.where(okv, v1, 1.0) / np.where(okv, v24 / TRAIL_HOURS, 1.0)), np.nan
    )
    return pd.DataFrame(out, index=HOURS)


def hourly_vpin(
    end_ns: NDArray[np.int64], values: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.bool_]]:
    """For every h of HOURS, the last rolling value (row of ``values``) whose last bucket ends at or
    before h (``end_ns`` non-decreasing); NaN if there is none or if that bucket ended more than 24
    hours before h. Also returns the flags 'a value exists' and 'it is fresh'."""
    j = np.searchsorted(end_ns, HOURS_NS, side="right") - 1
    has = j >= 0
    jj = np.where(has, j, 0)
    fresh = has & (end_ns[jj] >= HOURS_NS - STALE_HOURS * HOUR_NS)
    v = values[jj].astype(float)
    v[~fresh] = np.nan
    return v, has, fresh


def _regression_coin(
    s: str, x: pd.DataFrame, main_days: NDArray[Any]
) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    """Hourly panel rows (forecast origins h on the coin's main-sample days) and checks of one
    coin; None if it has fewer than 100 rolling values (not in Table vpin)."""
    vol, bsz = x["volume"].to_numpy(), x["bucket"].to_numpy()
    sh = {c: x[c].to_numpy() for c in SHARES.values()}
    table, end_bar = equal_buckets_end(vol, bsz, sh)
    roll = table.rolling(ds.VPIN_BUCKETS).mean().dropna()
    if len(roll) < MIN_WINDOWS:
        return None
    ref_roll, ref_table = ds.vpin_equal(vol, sh, bsz)
    xi = cast(pd.DatetimeIndex, x.index)
    check: dict[str, Any] = {
        "table_equal": bool(table.equals(ref_table)),
        "rolling_equal": bool(roll.equals(ref_roll)),
        "end_bar_equals_crossing_bar": bool(
            np.array_equal(end_bar, crossing_bar(vol, bsz, len(table)))
        ),
        "end_bar_non_decreasing": bool(np.all(np.diff(end_bar) >= 0)),
    }
    # ---- 5-minute klines of the test period (one-minute klines before 2023-01-01 not used)
    minutes = ob.load_minutes(s).loc[TEST_START:]
    bars5 = ob.aggregate(minutes, "5min")
    v5 = bars5["volume"].reindex(xi).to_numpy()
    check["bucket_bars_missing_in_klines"] = int(np.isnan(v5).sum())
    check["bucket_bars_max_abs_volume_diff"] = float(np.nanmax(np.abs(v5 - vol)))
    main = np.asarray(HOURS.floor("D").isin(main_days))
    rv = hourly_rv(bars5, main)
    # ---- hourly VPIN: end time of a rolling value = end of the bar in which its last bucket ends
    k = roll.index.to_numpy()
    end_ns = xi[end_bar[k]].asi8 + BAR.value
    cols = [*SHARES.values(), "vc"]
    v, has, fresh = hourly_vpin(end_ns, roll[cols].to_numpy())
    p = rv.copy()
    for i, name in enumerate([*SHARES, "C"]):
        p[name] = v[:, i]
    p["vpin_exists"] = has
    p["vpin_fresh"] = fresh
    p = p[main]
    p.insert(0, "symbol", s)
    p.index.name = "hour"
    info = {"n_buckets": len(table), "n_windows": len(roll), "n_main_hours": len(p)}
    return p.reset_index(), {**check, **info}


# -------------------------------------------------------------------------------- regressions


def within(d: pd.DataFrame, dep: str) -> tuple[pd.DataFrame, NDArray[np.int64], dict[str, Any]]:
    """Coin fixed effects by the within transformation on the estimation sample ``d``: the VPIN
    series and C-bar standardized within coin (minus the coin mean, divided by the coin standard
    deviation, ddof = 1), the dependent variable, the controls and the 23 UTC hour-of-day dummies
    demeaned within coin (panel.demean). Also the integer hour codes for the Driscoll-Kraay
    groups (hours since the first hour of the sample)."""
    codes = pd.factorize(d["symbol"])[0]
    cnt = np.bincount(codes)
    z: dict[str, NDArray[np.float64]] = {}
    sd_min = np.inf
    for c in STANDARDIZED:
        dm = demean(d[c].to_numpy(), codes)
        sd = np.sqrt(np.bincount(codes, weights=dm**2) / (cnt - 1))
        sd_min = min(sd_min, float(sd.min()))
        z[c] = dm / sd[codes]
    for c in [dep, *CONTROLS]:
        z[c] = demean(d[c].to_numpy(), codes)
    hod = np.asarray(pd.DatetimeIndex(d["hour"]).hour)
    for c in HOD:
        z[c] = demean((hod == int(c[4:])).astype(float), codes)
    hns = pd.DatetimeIndex(d["hour"]).asi8  # type: ignore[attr-defined]  # stubs lack asi8
    hour_code = ((hns - hns.min()) // HOUR_NS).astype(np.int64)
    Z = pd.DataFrame(z, index=d.index)
    info = {
        "min_rows_per_coin": int(cnt.min()),
        "median_rows_per_coin": float(np.median(cnt)),
        "min_within_coin_sd_of_standardized": sd_min,
        "all_transformed_finite": bool(np.isfinite(Z.to_numpy()).all()),
    }
    return Z, hour_code, info


def dk_se_calendar(
    X: NDArray[np.float64], e: NDArray[np.float64], hour_code: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Driscoll-Kraay standard errors written out (check of statsmodels): h_t = sum_i x_it e_it
    for every hour code t = 0..max (zero for hours without observations), S = sum of the
    Bartlett-weighted autocovariances of h_t up to DK_LAGS hours (the formula of
    panel.driscoll_kraay, over calendar hours instead of the distinct hours),
    V = (X'X)^-1 S (X'X)^-1 times statsmodels' 'cluster' factor G / (G - 1) * (N - 1) / (N - K),
    G = distinct hours."""
    T = int(hour_code.max()) + 1
    n, k = X.shape
    H = np.column_stack(
        [np.bincount(hour_code, weights=X[:, j] * e, minlength=T) for j in range(k)]
    )
    S = H.T @ H
    for lag in range(1, DK_LAGS + 1):
        G = H[lag:].T @ H[:-lag]
        S += (1.0 - lag / (DK_LAGS + 1.0)) * (G + G.T)
    XtXi = np.linalg.inv(X.T @ X)
    n_hours = len(np.unique(hour_code))
    V = XtXi @ S @ XtXi * (n_hours / (n_hours - 1.0) * (n - 1.0) / (n - k))
    return np.asarray(np.sqrt(np.diag(V)), dtype=float)


def dk_regression(
    Z: pd.DataFrame,
    dep: str,
    regressors: Sequence[str],
    hour_code: NDArray[np.int64],
    symbols: NDArray[Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """OLS of the within-transformed dependent variable on the regressors, the controls and the
    hour-of-day dummies (no constant), statsmodels cov_type="hac-groupsum" (Driscoll-Kraay:
    x_it e_it summed per hour code, Bartlett weights 1 - l / 25 for l = 0..24, statsmodels' default
    'cluster' small-sample factor). Coefficients, DK standard errors, t and two-sided p (normal,
    statsmodels' default use_t=False) for every regressor except the dummies. Checks: coefficients
    and R2 against panel.driscoll_kraay on the same data, standard errors against
    dk_se_calendar."""
    cols = [*regressors, *CONTROLS, *HOD]
    X = Z[cols].to_numpy()
    yv = Z[dep].to_numpy()
    fit = sm.OLS(yv, X).fit(
        cov_type="hac-groupsum", cov_kwds={"time": hour_code, "maxlags": DK_LAGS}
    )
    b, se, t, p = (
        np.asarray(a, dtype=float) for a in (fit.params, fit.bse, fit.tvalues, fit.pvalues)
    )
    n_hours = len(np.unique(hour_code))
    out: dict[str, Any] = {
        "regressors": list(regressors),
        "controls": CONTROLS,
        "n_hour_dummies": len(HOD),
        "params": {
            c: {"coef": b[i], "se_dk": se[i], "t": t[i], "p_two_sided": p[i]}
            for i, c in enumerate(cols)
            if c not in HOD
        },
        "n_obs": len(yv),
        "n_coins": len(np.unique(symbols)),
        "n_hours": n_hours,
        "r2_within": float(fit.rsquared),
    }
    ref = driscoll_kraay(yv, X, hour_code, lags=DK_LAGS)
    se_cal = dk_se_calendar(X, np.asarray(fit.resid, dtype=float), hour_code)
    check = {
        "max_abs_diff_coef_over_se": float(np.max(np.abs(b - ref["beta"]) / se)),
        "max_rel_diff_se": float(np.max(np.abs(se / se_cal - 1.0))),
        "max_rel_diff_r2": abs(float(fit.rsquared) - ref["r2"]) / abs(ref["r2"]),
        "hour_codes_span": int(hour_code.max()) + 1,
        "hour_codes_distinct": n_hours,
    }
    return out, check


def _sample_counts(p: pd.DataFrame, name: str) -> dict[str, int]:
    """Attrition from the coin x hour rows on main-sample days to the estimation sample."""
    dep = f"lrv_next_{name}"
    vp = p[STANDARDIZED].notna().all(axis=1)
    return {
        "coin_hours_on_main_days": len(p),
        "dependent_window_complete": int(p[f"complete_{name}"].sum()),
        "dependent_zero_rv_dropped": int(p[f"zero_rv_{name}"].sum()),
        "dependent_defined": int(p[dep].notna().sum()),
        "vpin_exists": int(p["vpin_exists"].sum()),
        "vpin_fresh_within_24h": int(p["vpin_fresh"].sum()),
        "vpin_stale_dropped": int((p["vpin_exists"] & ~p["vpin_fresh"]).sum()),
        "vpin_all_series_defined": int(vp.sum()),
        "controls_complete": int(p["complete_controls"].sum()),
        "controls_zero_rv_dropped": int(p["zero_rv_controls"].sum()),
        "controls_defined": int(p[CONTROLS].notna().all(axis=1).sum()),
        "estimation_sample": int(p[[dep, *CONTROLS, *STANDARDIZED]].notna().all(axis=1).sum()),
    }


def regressions() -> tuple[dict[str, Any], dict[str, Any]]:
    g = load("5min", ["date", "symbol", "volume", "set", "bucket", *SHARES.values()])
    g = g[g["set"] == "main"]  # index: open_time
    main_days = g.groupby("symbol")["date"].unique()
    panels: list[pd.DataFrame] = []
    per_coin: dict[str, dict[str, Any]] = {}
    t0 = time.time()
    for k_, (s, x) in enumerate(vpin_rows(g)):
        r = _regression_coin(s, x, np.asarray(main_days[s]))
        if r is not None:
            panels.append(r[0])
            per_coin[s] = r[1]
        if k_ % 40 == 0:
            log("regressions", k_, s, f"{time.time() - t0:.0f}s")
    coins = list(per_coin)
    ref = pd.read_csv(Path(OUT) / "vpin_equal_buckets_by_coin.csv", index_col=0).index.tolist()
    pc = pd.DataFrame.from_dict(per_coin, orient="index")
    check: dict[str, Any] = {
        "n_coins": len(coins),
        "coins_equal_equal_buckets_file": coins == ref,
        "coins_table_not_equal": [c for c in coins if not per_coin[c]["table_equal"]],
        "coins_rolling_not_equal": [c for c in coins if not per_coin[c]["rolling_equal"]],
        "coins_end_bar_not_crossing_bar": [
            c for c in coins if not per_coin[c]["end_bar_equals_crossing_bar"]
        ],
        "coins_end_bar_decreasing": [c for c in coins if not per_coin[c]["end_bar_non_decreasing"]],
        "bucket_bars_missing_in_klines": int(pc["bucket_bars_missing_in_klines"].sum()),
        "bucket_bars_max_abs_volume_diff": float(pc["bucket_bars_max_abs_volume_diff"].max()),
    }
    log("regressions coins", json.dumps(clean(check)))
    panel = pd.concat(panels, ignore_index=True)
    res: dict[str, Any] = {
        "n_coins": len(coins),
        "median_windows_per_coin": float(pc["n_windows"].median()),
        "coin_hours_on_main_days": len(panel),
        "horizons": {},
    }
    dk_checks: dict[str, Any] = {}
    finite: dict[str, bool] = {}
    for name in HORIZONS:
        dep = f"lrv_next_{name}"
        d = panel[panel[[dep, *CONTROLS, *STANDARDIZED]].notna().all(axis=1)]
        d = d.sort_values(["symbol", "hour"]).reset_index(drop=True)
        Z, hour_code, info = within(d, dep)
        finite[name] = info["all_transformed_finite"]
        symbols = d["symbol"].to_numpy()
        hz: dict[str, Any] = {
            "role": "main horizon" if name == "1h" else "longer horizon",
            "attrition": _sample_counts(panel, name),
            "sample": {
                "n_obs": len(d),
                "n_coins": int(d["symbol"].nunique()),
                "n_hours": len(np.unique(hour_code)),
                "first_hour": str(d["hour"].min()),
                "last_hour": str(d["hour"].max()),
                **info,
            },
            "regressions": {},
            "persistence": {},
        }
        for est, var in BVC.items():
            regs: dict[str, Any] = {}
            for rk, spec in REGRESSIONS.items():
                if est != "M4_bvc_t" and rk not in REGRESSIONS_REPEATED:
                    continue
                xs = [var if v == "bvc" else v for v in spec]
                regs[rk], dk_checks[f"{name}/{est}/{rk}"] = dk_regression(
                    Z, dep, xs, hour_code, symbols
                )
            hz["regressions"][est] = regs
            b1, b3 = regs["R1"]["params"][var], regs["R3"]["params"][var]
            same = bool(np.sign(b3["coef"]) == np.sign(b1["coef"]))
            sig = bool(b3["p_two_sided"] < ALPHA)
            hz["persistence"][est] = {
                "vpin_variable": var,
                "coef_R1": b1["coef"],
                "t_R1": b1["t"],
                "p_R1": b1["p_two_sided"],
                "coef_R3": b3["coef"],
                "t_R3": b3["t"],
                "p_R3": b3["p_two_sided"],
                "same_sign_R3_as_R1": same,
                "p_R3_below_0.05": sig,
                "persists_after_C_and_true_vpin": same and sig,
                "proportional_change_R1_to_R3": (b3["coef"] - b1["coef"]) / b1["coef"],
                "R1_positive": bool(b1["coef"] > 0),
            }
            log(
                "regressions",
                name,
                est,
                json.dumps(clean(hz["persistence"][est])),
            )
        cvars = [*STANDARDIZED, *CONTROLS]
        cm = np.corrcoef(Z[cvars].to_numpy().T)
        hz["correlations_within"] = {
            a: {b: cm[i, j] for j, b in enumerate(cvars)} for i, a in enumerate(cvars)
        }
        res["horizons"][name] = hz
        log("regressions", name, "sample", json.dumps(clean(hz["sample"])))
    check["standardized_and_demeaned_finite"] = finite
    check["dk_check_vs_panel_driscoll_kraay"] = dk_checks
    worst = {
        q: max(c[q] for c in dk_checks.values())
        for q in ("max_abs_diff_coef_over_se", "max_rel_diff_se", "max_rel_diff_r2")
    }
    check["dk_check_worst"] = worst
    check["hour_codes_without_observation"] = {
        k: c["hour_codes_span"] - c["hour_codes_distinct"] for k, c in dk_checks.items()
    }
    check["passed"] = bool(
        check["coins_equal_equal_buckets_file"]
        and not check["coins_table_not_equal"]
        and not check["coins_rolling_not_equal"]
        and not check["coins_end_bar_not_crossing_bar"]
        and not check["coins_end_bar_decreasing"]
        and check["bucket_bars_missing_in_klines"] == 0
        and check["bucket_bars_max_abs_volume_diff"] <= TOL_REG
        and all(finite.values())
        and all(v <= TOL_REG for v in worst.values())
    )
    log(
        "regressions check",
        json.dumps(
            clean({k: v for k, v in check.items() if k != "dk_check_vs_panel_driscoll_kraay"})
        ),
    )
    return res, check


# ---------------------------------------------------------------- controls, lags and halves


def dk_se_calendar_lags(
    X: NDArray[np.float64], e: NDArray[np.float64], hour_code: NDArray[np.int64], lags: int
) -> NDArray[np.float64]:
    """dk_se_calendar with the number of lags as a parameter (the same statements; with lags = 24
    it equals dk_se_calendar, checked in the checks of controls)."""
    T = int(hour_code.max()) + 1
    n, k = X.shape
    H = np.column_stack(
        [np.bincount(hour_code, weights=X[:, j] * e, minlength=T) for j in range(k)]
    )
    S = H.T @ H
    for lag in range(1, lags + 1):
        G = H[lag:].T @ H[:-lag]
        S += (1.0 - lag / (lags + 1.0)) * (G + G.T)
    XtXi = np.linalg.inv(X.T @ X)
    n_hours = len(np.unique(hour_code))
    V = XtXi @ S @ XtXi * (n_hours / (n_hours - 1.0) * (n - 1.0) / (n - k))
    return np.asarray(np.sqrt(np.diag(V)), dtype=float)


def dk_fit(
    Z: pd.DataFrame,
    dep: str,
    regressors: Sequence[str],
    hour_code: NDArray[np.int64],
    lags: int = DK_LAGS,
    controls: bool = True,
) -> tuple[dict[str, Any], float]:
    """OLS of the within-transformed dependent variable on the regressors, the three controls (if
    ``controls``) and the 23 hour-of-day dummies, no constant, statsmodels "hac-groupsum" with
    ``lags`` hourly lags (otherwise as dk_regression). Returns coefficients, DK standard errors, t
    and two-sided p of every regressor except the dummies, and the largest relative difference
    of the DK standard errors from dk_se_calendar_lags."""
    cols = [*regressors, *(CONTROLS if controls else []), *HOD]
    X = Z[cols].to_numpy()
    yv = Z[dep].to_numpy()
    fit = sm.OLS(yv, X).fit(cov_type="hac-groupsum", cov_kwds={"time": hour_code, "maxlags": lags})
    b, se, t, p = (
        np.asarray(a, dtype=float) for a in (fit.params, fit.bse, fit.tvalues, fit.pvalues)
    )
    out: dict[str, Any] = {
        "regressors": list(regressors),
        "controls": CONTROLS if controls else [],
        "n_hour_dummies": len(HOD),
        "dk_lags": lags,
        "params": {
            c: {"coef": b[i], "se_dk": se[i], "t": t[i], "p_two_sided": p[i]}
            for i, c in enumerate(cols)
            if c not in HOD
        },
        "n_obs": len(yv),
        "n_hours": len(np.unique(hour_code)),
        "r2_within": float(fit.rsquared),
    }
    se_f = dk_se_calendar_lags(X, np.asarray(fit.resid, dtype=float), hour_code, lags)
    return out, float(np.max(np.abs(se / se_f - 1.0)))


def regression_set(est: str) -> dict[str, tuple[str, ...]]:
    """The regressions of one BVC version: R1-R5 for M4, R1-R3 for M10 and M3, with "bvc"
    replaced by the version's VPIN series."""
    var = BVC[est]
    return {
        rk: tuple(var if v == "bvc" else v for v in spec)
        for rk, spec in REGRESSIONS.items()
        if est == "M4_bvc_t" or rk in REGRESSIONS_REPEATED
    }


def hourly_panel() -> pd.DataFrame:
    """The hourly panel of regressions, rebuilt with its functions (load, vpin_rows,
    _regression_coin)."""
    g = load("5min", ["date", "symbol", "volume", "set", "bucket", *SHARES.values()])
    g = g[g["set"] == "main"]
    main_days = g.groupby("symbol")["date"].unique()
    panels: list[pd.DataFrame] = []
    for s, x in vpin_rows(g):
        r = _regression_coin(s, x, np.asarray(main_days[s]))
        if r is not None:
            panels.append(r[0])
    return pd.concat(panels, ignore_index=True)


def estimation_sample(panel: pd.DataFrame, name: str) -> tuple[pd.DataFrame, str]:
    """Estimation sample of one horizon (the same statements as regressions)."""
    dep = f"lrv_next_{name}"
    d = panel[panel[[dep, *CONTROLS, *STANDARDIZED]].notna().all(axis=1)]
    return d.sort_values(["symbol", "hour"]).reset_index(drop=True), dep


def split_halves(d: pd.DataFrame, dep: str) -> tuple[dict[str, Any], float]:
    """The 1-hour estimation sample split at HALF_SPLIT by forecast origin; each half
    standardized and demeaned within coin on its own rows (coins with fewer than 2 rows or a zero
    within-coin standard deviation of a standardized series in the half are dropped), R1 and R3 of
    each BVC version and R4 with controls and 24 lags."""
    late = np.asarray(pd.DatetimeIndex(d["hour"]) >= pd.Timestamp(HALF_SPLIT))
    out: dict[str, Any] = {}
    worst = 0.0
    for half, mask in ((f"before_{HALF_SPLIT}", ~late), (f"from_{HALF_SPLIT}", late)):
        dh = d[mask]
        n = dh.groupby("symbol").size()
        sd = dh.groupby("symbol")[STANDARDIZED].std(ddof=1)
        bad = n.index[(n < 2) | (sd.fillna(0.0) == 0).any(axis=1)].tolist()
        dh = dh[~dh["symbol"].isin(bad)].reset_index(drop=True)
        Z, hc, info = within(dh, dep)
        regs: dict[str, Any] = {}
        for est in BVC:
            regs[est] = {}
            for rk, xs in regression_set(est).items():
                if rk in SPLIT_REGS or (est == "M4_bvc_t" and rk == "R4"):
                    regs[est][rk], w = dk_fit(Z, dep, xs, hc)
                    worst = max(worst, w)
        out[half] = {
            "sample": {
                "n_obs": len(dh),
                "n_coins": int(dh["symbol"].nunique()),
                "n_hours": len(np.unique(hc)),
                "first_hour": str(dh["hour"].min()),
                "last_hour": str(dh["hour"].max()),
                "coins_dropped": bad,
                **info,
            },
            "regressions": regs,
        }
    return out, worst


def _controls_lags_halves() -> tuple[dict[str, Any], dict[str, Any]]:
    """The computation shared by controls, lags and halves."""
    stored = json.loads(RESULT.read_text())["regressions"]["horizons"]
    t0 = time.time()
    panel = hourly_panel()
    log("controls_lags_halves panel", len(panel), f"{time.time() - t0:.0f}s")
    check: dict[str, Any] = {
        "samples_equal_regressions": {},
        "regressions_reproduced_max_abs_diff": {},
    }
    worst_se = 0.0
    res: dict[str, Any] = {"controls": {}, "lags": {}, "halves": {}}
    for name in HORIZONS:
        d, dep = estimation_sample(panel, name)
        Z, hc, _ = within(d, dep)
        st = stored[name]
        smp = {
            "n_obs": len(d),
            "n_coins": int(d["symbol"].nunique()),
            "n_hours": len(np.unique(hc)),
        }
        check["samples_equal_regressions"][name] = all(st["sample"][k] == v for k, v in smp.items())
        # ---- check: the regressions part with controls and 24 lags, with dk_fit
        with_ctrl: dict[str, dict[str, Any]] = {}
        diff = 0.0
        for est in BVC:
            with_ctrl[est] = {}
            for rk, xs in regression_set(est).items():
                out, w = dk_fit(Z, dep, xs, hc)
                worst_se = max(worst_se, w)
                with_ctrl[est][rk] = out
                ref = st["regressions"][est][rk]
                diff = max(diff, abs(out["r2_within"] - ref["r2_within"]))
                for c, prm in out["params"].items():
                    for q in ("coef", "se_dk", "t", "p_two_sided"):
                        diff = max(diff, abs(prm[q] - ref["params"][c][q]))
        check["regressions_reproduced_max_abs_diff"][name] = diff
        # ---- controls: without the three controls; C-bar alone; R0 = controls only
        noctrl: dict[str, Any] = {}
        for est in BVC:
            noctrl[est] = {}
            for rk, xs in regression_set(est).items():
                noctrl[est][rk], w = dk_fit(Z, dep, xs, hc, controls=False)
                worst_se = max(worst_se, w)
        noctrl["C_alone"], w = dk_fit(Z, dep, ["C"], hc, controls=False)
        worst_se = max(worst_se, w)
        r0, w = dk_fit(Z, dep, [], hc)
        worst_se = max(worst_se, w)
        r2_gain = {
            f"{est}/{rk}": with_ctrl[est][rk]["r2_within"] - r0["r2_within"]
            for est in BVC
            for rk in with_ctrl[est]
        }
        # ---- lags: Driscoll-Kraay lags
        bw: dict[str, Any] = {}
        for lags in DK_LAG_GRID:
            bw[str(lags)] = {}
            for est in BVC:
                bw[str(lags)][est] = {}
                for rk, xs in regression_set(est).items():
                    if rk in SPLIT_REGS or (est == "M4_bvc_t" and rk == "R4"):
                        bw[str(lags)][est][rk], w = dk_fit(Z, dep, xs, hc, lags=lags)
                        worst_se = max(worst_se, w)
            bw[str(lags)]["R3_bvc_p_below_0.05"] = {
                est: bool(bw[str(lags)][est]["R3"]["params"][var]["p_two_sided"] < ALPHA)
                for est, var in BVC.items()
            }
        res["controls"][name] = {
            "sample": smp,
            "without_controls": noctrl,
            "R0_controls_only": r0,
            "r2_gain_over_R0": r2_gain,
            "max_r2_gain_over_R0": max(r2_gain.values()),
        }
        res["lags"][name] = bw
        if name == "1h":
            res["halves"][name], w = split_halves(d, dep)
            worst_se = max(worst_se, w)
        m4 = noctrl["M4_bvc_t"]
        log(
            "controls_lags_halves",
            name,
            json.dumps(
                clean(
                    {
                        "R0_r2": r0["r2_within"],
                        "noctrl_R1_M4": m4["R1"]["params"]["vpin_M4"],
                        "noctrl_R3_M4": m4["R3"]["params"]["vpin_M4"],
                        "R3_M4_p_by_lag": {
                            k: v["M4_bvc_t"]["R3"]["params"]["vpin_M4"]["p_two_sided"]
                            for k, v in bw.items()
                        },
                    }
                )
            ),
        )
    # (the Bybit tick-direction and by-period results are accuracy.bybit_tick_direction and
    # accuracy.bybit_by_period)
    check.update(
        {
            "dk_se_formula_max_rel_diff": worst_se,
            "dk_formula_lags24_equals_dk_se_calendar": None,
        }
    )
    # the lag-parameterized formula equals dk_se_calendar at 24 lags (one regression, exact)
    d, dep = estimation_sample(panel, "1h")
    Z, hc, _ = within(d, dep)
    X = Z[["vpin_M4", *CONTROLS, *HOD]].to_numpy()
    e = np.asarray(sm.OLS(Z[dep].to_numpy(), X).fit().resid, dtype=float)
    check["dk_formula_lags24_equals_dk_se_calendar"] = bool(
        np.array_equal(dk_se_calendar_lags(X, e, hc, DK_LAGS), dk_se_calendar(X, e, hc))
    )
    check["passed"] = bool(
        all(check["samples_equal_regressions"].values())
        and all(v <= TOL_FIT for v in check["regressions_reproduced_max_abs_diff"].values())
        and worst_se <= TOL_FIT_SE
        and check["dk_formula_lags24_equals_dk_se_calendar"]
    )
    log("controls_lags_halves check", json.dumps(clean(check)))
    return res, check


_SHARED: dict[str, Any] = {}


def _shared() -> tuple[dict[str, Any], dict[str, Any]]:
    """The results of controls, lags and halves (one computation per run); its check stops the run
    if it fails."""
    if not _SHARED:
        res, check = _controls_lags_halves()
        if not check["passed"]:
            check_failed("vpin_prediction", "controls", check)
        _SHARED.update(res=res, check=check)
    return _SHARED["res"], _SHARED["check"]


def controls() -> tuple[dict[str, Any], dict[str, Any]]:
    res, check = _shared()
    return res["controls"], check


def lags() -> dict[str, Any]:
    return dict(_shared()[0]["lags"])


def halves() -> dict[str, Any]:
    return dict(_shared()[0]["halves"])


CHOICES = {
    "common": {
        "data": (
            "test period 2023-01-01..2026-08-31, nothing after 2026-08-31; main-sample days = "
            "dates of the pred2_5min rows with set == 'main'."
        ),
        "checks": (
            "regressions stops if its check fails (check values written, results not); controls, "
            "lags and halves stop if the check of their shared computation fails."
        ),
    },
    "regressions": {
        "sample": (
            "pred2_5min main rows; common.vpin_rows (>= 30 days, rows with a positive stored "
            "bucket size, >= 2,000 such bars); split equal-volume buckets of "
            "downstream.equal_buckets with the stored bucket column; 50-bucket rolling means "
            "(downstream.vpin_equal); coins with >= 100 rolling values: the 154 coins of Table "
            "vpin (check: the index of vpin_equal_buckets_by_coin.csv). Share series y, M4_bvc_t, "
            "M10_bvc1m, M3_bvc_normal; C-bar = the rolling mean of vc."
        ),
        "bucket_end": (
            "equal_buckets_end repeats the statements of downstream.equal_buckets and returns for "
            "each bucket the bar of its last piece; check: table and rolling values equal "
            "downstream.equal_buckets / vpin_equal exactly (DataFrame.equals) for every coin, and "
            "the bar equals the first bar whose cumulative bucket units reach k + 1 (crossing_bar; "
            "the last bucket, which equal_buckets lets end up to 1e-12 beyond the final cumulative "
            "sum, in the last bar). End time of a bucket = open time of that bar + 5 minutes. A "
            "rolling value's end time = end time of its last (50th) bucket."
        ),
        "hourly_value": (
            "forecast origins h = every UTC hour 00:00..23:00 of the coin's main-sample days "
            "(dates of all main rows of the coin, before the bucket-size filter); value at h = the "
            "rolling value with the largest bucket index among those whose end time <= h (several "
            "rolling values can end in the same bar; the last is taken); missing if none, or if "
            "its end time < h - 24 hours (end time exactly h - 24 h is kept). The same rolling row "
            "gives all four VPIN series and C-bar, so they are missing together."
        ),
        "realized_volatility": (
            "orderflow.bars.aggregate(orderflow.bars.load_minutes(coin) from 2023-01-01 00:00, "
            "'5min') (all 5-minute bars of the test period, not only the pred2 rows); r = "
            "log(close / open) of each 5-minute bar (as r in orderflow.bars.features); log RV = "
            "0.5 log sum r^2 (natural log). aggregate drops bars without volume, so '12 bars "
            "present with positive volume' = 12 bars in the hour. A window whose sum of r^2 is 0 "
            "has no log RV and is dropped (counts in attrition). Check: every pred2 bar used for "
            "the buckets is a 5-minute kline bar with the same volume."
        ),
        "dependent": (
            "1h (main horizon): [h, h + 1), 12 bars, the hour on a main-sample day of the coin; 6h "
            "(longer horizon): [h, h + 6), 72 bars, every one of the six hours on a main-sample "
            "day. Windows reaching past 2026-08-31 23:59 are incomplete and dropped."
        ),
        "controls": (
            "current hour = [h - 1, h) (12 bars); trailing 24 hours = [h - 24, h) (288 bars, "
            "including the current hour); log relative volume = log(base-asset volume of [h - 1, "
            "h) / (volume of [h - 24, h) / 24)). Completeness required as for the dependent "
            "variable; the main-sample-day condition is applied to the dependent variable only; "
            "one-minute klines before 2023-01-01 are not used, so origins in the first 24 hours of "
            "2023 have no controls."
        ),
        "fixed_effects": (
            "within transformation on each horizon's estimation sample (rows with the dependent "
            "variable, the three controls, the four VPIN series and C-bar all defined; the same "
            "rows for every regression of the horizon): dependent variable, controls and the 23 "
            "dummies for the UTC hour of day of h (hour 0 omitted) demeaned within coin; VPIN "
            "series and C-bar standardized within coin on the same rows (minus coin mean, divided "
            "by the coin standard deviation, ddof = 1), so their coefficients are per within-coin "
            "standard deviation; no constant (equivalent to coin dummies)."
        ),
        "driscoll_kraay": (
            "statsmodels 0.14.5: sm.OLS(y, X).fit(cov_type='hac-groupsum', cov_kwds={'time': "
            "hour_code, 'maxlags': 24}). statsmodels requires 'time' as integer codes of equally "
            "spaced periods (S_hac_groupsum sums x_it e_it with np.bincount over the codes, then "
            "applies the Bartlett HAC over consecutive codes); hour_code = whole hours since the "
            "first hour of the estimation sample, so hours without observations give zero sums and "
            "the 24-lag window is in calendar hours (codes < 2 N, so statsmodels does not "
            "re-factorize them). Defaults kept: Bartlett kernel (weights 1 - l / 25, l = 0..24), "
            "use_correction='cluster' (factor G / (G - 1) * (N - 1) / (N - K), G = distinct hours, "
            "K = regressors including the 23 dummies, the absorbed coin means not counted), "
            "use_t=False: t-statistics with two-sided p-values from the standard normal. Checks "
            "(1e-8): coefficients (difference in standard errors) and R2 equal "
            "panel.driscoll_kraay on the same data; the standard errors equal dk_se_calendar (the "
            "panel.driscoll_kraay formula over calendar hour codes, zero sums for hours without "
            "observations, times the 'cluster' factor). panel.driscoll_kraay itself is not used "
            "for the standard errors because it treats the sorted distinct hours as consecutive; "
            "the number of hours without observations inside each sample's span is listed in the "
            "checks."
        ),
        "r2_within": (
            "statsmodels rsquared of the regression on the within-transformed data without "
            "constant = 1 - SSR / sum of squared demeaned dependent variable (the hour dummies "
            "count towards it)."
        ),
        "persistence": (
            "applied to each BVC version (M4, M10, M3) and horizon: the BVC-VPIN persists "
            "if its R3 coefficient has the sign of its R1 coefficient and two-sided p < 0.05; "
            "proportional change = (coef R3 - coef R1) / coef R1. R4 and R5 contain no BVC-VPIN "
            "and are run once (listed under M4_bvc_t)."
        ),
        "correlations": (
            "pooled Pearson correlations over the estimation sample of the within-transformed "
            "regressors (standardized VPIN series and C-bar, demeaned controls)."
        ),
    },
    "controls": {
        "panel": (
            "controls, lags and halves rebuild the hourly panel of the regressions part with its "
            "functions (common.load, common.vpin_rows, _regression_coin) and use its estimation "
            "sample of each horizon and its within transformation (function within: VPIN series "
            "and C-bar standardized within coin, dependent variable, controls and hour-of-day "
            "dummies demeaned within coin). Check: the samples have the numbers of rows, coins and "
            "hours of the regressions part."
        ),
        "regression": (
            "dk_fit = dk_regression with two parameters: the Driscoll-Kraay lags (statsmodels "
            "'hac-groupsum' maxlags; 24 unless stated) and whether the three controls enter; the "
            "23 hour-of-day dummies always enter, no constant, normal two-sided p. Check: with "
            "controls and 24 lags, dk_fit reproduces every coefficient, standard error, t, p-value "
            "and within R2 of the 22 regressions of vpin_prediction.json regressions within 1e-10; "
            "every standard error of controls, lags and halves equals dk_se_calendar_lags "
            "(dk_se_calendar with the lags as a parameter, identical to it at 24 lags) within a "
            "relative 1e-8."
        ),
        "without_controls": (
            "without the three controls (current-hour and 24-hour log RV, log relative volume), "
            "hour-of-day dummies and coin fixed effects kept, on the rows of the regressions part: "
            "R1-R5 with VPIN_M4, R1-R3 with VPIN_M10 and VPIN_M3, and C-bar alone; R0 = the three "
            "controls and the dummies only. r2_gain_over_R0 = within R2 of each regression of the "
            "regressions part (with controls) minus that of R0."
        ),
    },
    "lags": (
        "with controls, both horizons, Driscoll-Kraay lags 48, 168 and 336 hours: R1 and R3 of "
        "each BVC version and R4; coefficients do not depend on the lags. R3_bvc_p_below_0.05 is "
        "descriptive; the persistence results of the regressions part use 24 lags."
    ),
    "halves": (
        "1-hour horizon only; the estimation sample of the regressions part split by forecast "
        "origin h before / from 2024-11-01 00:00 (about the calendar midpoint of "
        "2023-01-01..2026-08-31); each half is a separate estimation sample: coins with fewer than "
        "2 rows or a zero within-coin standard deviation of a standardized series in the half are "
        "dropped (listed), then the within transformation and the hour codes are recomputed on the "
        "half; R1 and R3 of each BVC version and R4, with controls, 24 lags."
    ),
}
PARTS: dict[str, Callable[[], PartResult]] = {
    "regressions": regressions,
    "controls": controls,
    "lags": lags,
    "halves": halves,
}


def main(parts: list[str]) -> None:
    run_parts(
        "vpin_prediction",
        PARTS,
        parts,
        CHOICES,
        cleaned=("regressions", "controls", "lags", "halves"),
    )


if __name__ == "__main__":
    main(sys.argv[1:] or list(PARTS))
