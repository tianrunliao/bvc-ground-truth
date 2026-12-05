"""Analysis addendum F (JFM long version), written 2026-12-05T09:11:32Z before these computations:
docs/plans/ANALYSIS_ADDENDUM.md, section "补充 F" (responses to SF4, SF6 and MF3(b) of referee
report 1). Every result here is later than supplement E.

F1 (SF4) descriptive summary of the aggTrades check on 60 random test coin-days drawn by
   scripts/aggtrades_sample.py: the A17 statistics of every coin-day and the 5-minute and 1-hour
   bar statistics, summarized across coin-days (median, 5th and 95th percentiles, minimum, maximum)
   overall and by liquidity tercile (terciles of the 260 test coins from bybit_sample.json).
F2 (SF6) Bybit as a second exchange: 12 test coins x 3 nine-day windows drawn and downloaded by
   scripts/bybit_trades.py; 5-minute, 15-minute and 1-hour bars built from each window's nine days
   only, separately for Bybit and Binance, with the code path of orderflow.run.frames2; the nine
   estimators with the stored Binance parameters (no refitting) on the last seven days of each
   window; pooled metrics per venue and bar size, cross-venue agreement of the true shares, the six
   pre-specified one-sided tests on Bybit (Holm) and the same six on Binance, and the
   tick-direction check of Bybit's side field.
F3 (MF3(b)) in-sample VPIN predictive regressions: log realized volatility of the next hour
   (primary) and of the next six hours (secondary) of the 154 coins of Table vpin on the latest
   50-bucket VPIN of uncalibrated whole-bar t0.25 BVC (and, repeated, of one-minute t0.25 BVC and
   of whole-bar normal BVC), the concentration index C-bar and true VPIN, with the current-hour and
   trailing 24-hour log realized volatility, log relative volume, UTC hour-of-day dummies, coin
   fixed effects and Driscoll-Kraay standard errors (statsmodels "hac-groupsum", 24 hourly lags).
G  addendum G (section "补充 G", written 2026-12-05T11:00:30Z before these computations; post hoc,
   after referee report 9): F3 without the volatility and volume controls and with the controls
   only (G1), Driscoll-Kraay lags of 48, 168 and 336 hours (G2), the Bybit side x tickDirection
   counts of the manifest (G3), the two halves of the F3 sample split at 2024-11-01 (G4) and the
   Bybit metrics of F2 before / from 2024-04-23 (G5). G leaves F1-F3 and their results unchanged.

Reads the stored predictions (runs/orderflow/pred2_*), runs/orderflow/vpin3_by_symbol.csv (F3 gate),
the manifests runs/orderflow/aggtrades_sample.json and bybit_sample.json, the stored aggTrades
minute aggregates (data/aggtrades_check/um), the Bybit minute aggregates (data/bybit_minute), the
stored models (train_log.json, df_select.json, train2_log.json, gbm_*.txt, gbm15_*.txt) and the
local one-minute klines; trains nothing, downloads nothing, uses no data outside
2023-01-01..2026-08-31.  Each part has a gate; if it fails the gate values are written to
report9.json and the run stops.

    python -m orderflow.report9 F1 F2 F3     # writes / merges runs/orderflow/report9.json
    python -m orderflow.report9 G            # addendum G only (merged into report9.json)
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
from orderflow import evaluate as ev
from orderflow import report5 as r5
from orderflow.estimators import apply_calibration
from orderflow.report2 import metric_row
from orderflow.report3 import load
from orderflow.report4 import _a1_rows
from orderflow.run import OUT, TEST, _cal_inputs, _x15, load_models, test_coins

SPEC = r5.SPEC + ' -- section "补充 F" (written 2026-12-05T09:11:32Z, before these computations)'
RESULT = Path(OUT) / "report9.json"
LOG = Path(OUT) / "report9.log"

# ------------------------------------------------------------------------------------------- F3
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
HORIZONS = {"1h": 1, "6h": 6}  # hours ahead; 1h primary, 6h secondary
DK_LAGS = 24
ALPHA = 0.05
TOL_F3 = 1e-8
# VPIN series: regression name -> pred2_5min share column (bucket imbalances of downstream)
SHARES = {
    "vpin_y": "y",
    "vpin_M4": "M4_bvc_t",
    "vpin_M10": "M10_bvc1m",
    "vpin_M3": "M3_bvc_normal",
}
BVC = {"M4_bvc_t": "vpin_M4", "M10_bvc1m": "vpin_M10", "M3_bvc_normal": "vpin_M3"}  # M4 primary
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


def log(*args: object) -> None:
    msg = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + " ".join(str(a) for a in args)
    print(msg, flush=True)
    with LOG.open("a") as fh:
        fh.write(msg + "\n")


# ================================================================================ F3 bucket times
def equal_buckets_end(
    volume: npt.ArrayLike, bucket_size: npt.ArrayLike, shares: Mapping[str, npt.ArrayLike]
) -> tuple[pd.DataFrame, NDArray[np.intp]]:
    """downstream.equal_buckets (the same statements, so the same table; checked in the gate) plus,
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
    cumulative bucket units reach k + 1 (the bar report7.window_duration_days uses for the end of
    bucket k); the last bucket, whose end may exceed the final cumulative sum by up to 1e-12 (the
    rounding of K in equal_buckets), ends in the last bar."""
    C = np.cumsum(np.asarray(volume, dtype=float) / np.asarray(bucket_size, dtype=float))
    k1 = np.arange(1, n_buckets + 1, dtype=float)
    return np.minimum(np.searchsorted(C, k1, side="left"), len(C) - 1).astype(np.intp)


# ============================================================================ F3 hourly variables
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


def _f3_coin(
    s: str, x: pd.DataFrame, main_days: NDArray[Any]
) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    """Hourly panel rows (forecast origins h on the coin's main-sample days) and gate values for one
    coin; None if it has fewer than 100 rolling values (not in Table vpin)."""
    vol, bsz = x["volume"].to_numpy(), x["bucket"].to_numpy()
    sh = {c: x[c].to_numpy() for c in SHARES.values()}
    table, end_bar = equal_buckets_end(vol, bsz, sh)
    roll = table.rolling(ds.VPIN_BUCKETS).mean().dropna()
    if len(roll) < MIN_WINDOWS:
        return None
    ref_roll, ref_table = ds.vpin_equal(vol, sh, bsz)
    xi = cast(pd.DatetimeIndex, x.index)
    gate: dict[str, Any] = {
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
    gate["bucket_bars_missing_in_klines"] = int(np.isnan(v5).sum())
    gate["bucket_bars_max_abs_volume_diff"] = float(np.nanmax(np.abs(v5 - vol)))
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
    return p.reset_index(), {**gate, **info}


# ================================================================================ F3 regressions
def within(d: pd.DataFrame, dep: str) -> tuple[pd.DataFrame, NDArray[np.int64], dict[str, Any]]:
    """Coin fixed effects by the within transformation on the estimation sample ``d``: the VPIN
    series and C-bar standardized within coin (minus the coin mean, divided by the coin standard
    deviation, ddof = 1), the dependent variable, the controls and the 23 UTC hour-of-day dummies
    demeaned within coin (report5._demean). Also the integer hour codes for the Driscoll-Kraay
    groups (hours since the first hour of the sample)."""
    codes = pd.factorize(d["symbol"])[0]
    cnt = np.bincount(codes)
    z: dict[str, NDArray[np.float64]] = {}
    sd_min = np.inf
    for c in STANDARDIZED:
        dm = r5._demean(d[c].to_numpy(), codes)
        sd = np.sqrt(np.bincount(codes, weights=dm**2) / (cnt - 1))
        sd_min = min(sd_min, float(sd.min()))
        z[c] = dm / sd[codes]
    for c in [dep, *CONTROLS]:
        z[c] = r5._demean(d[c].to_numpy(), codes)
    hod = np.asarray(pd.DatetimeIndex(d["hour"]).hour)
    for c in HOD:
        z[c] = r5._demean((hod == int(c[4:])).astype(float), codes)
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
    report5.driscoll_kraay, over calendar hours instead of the distinct hours),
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
    and R2 against report5.driscoll_kraay on the same data, standard errors against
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
    ref = r5.driscoll_kraay(yv, X, hour_code, lags=DK_LAGS)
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


def f3_vpin_regressions() -> tuple[dict[str, Any], dict[str, Any]]:
    g = load("5min", ["date", "symbol", "volume", "set", "bucket", *SHARES.values()])
    g = g[g["set"] == "main"]  # index: open_time
    main_days = g.groupby("symbol")["date"].unique()
    panels: list[pd.DataFrame] = []
    per_coin: dict[str, dict[str, Any]] = {}
    t0 = time.time()
    for k_, (s, x) in enumerate(_a1_rows(g)):
        r = _f3_coin(s, x, np.asarray(main_days[s]))
        if r is not None:
            panels.append(r[0])
            per_coin[s] = r[1]
        if k_ % 40 == 0:
            log("F3", k_, s, f"{time.time() - t0:.0f}s")
    coins = list(per_coin)
    ref = pd.read_csv(Path(OUT) / "vpin3_by_symbol.csv", index_col=0).index.tolist()
    pc = pd.DataFrame.from_dict(per_coin, orient="index")
    gate: dict[str, Any] = {
        "n_coins": len(coins),
        "coins_equal_vpin3_by_symbol": coins == ref,
        "coins_table_not_equal": [c for c in coins if not per_coin[c]["table_equal"]],
        "coins_rolling_not_equal": [c for c in coins if not per_coin[c]["rolling_equal"]],
        "coins_end_bar_not_crossing_bar": [
            c for c in coins if not per_coin[c]["end_bar_equals_crossing_bar"]
        ],
        "coins_end_bar_decreasing": [c for c in coins if not per_coin[c]["end_bar_non_decreasing"]],
        "bucket_bars_missing_in_klines": int(pc["bucket_bars_missing_in_klines"].sum()),
        "bucket_bars_max_abs_volume_diff": float(pc["bucket_bars_max_abs_volume_diff"].max()),
    }
    log("F3 coins", json.dumps(r5.clean(gate)))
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
            "role": "primary" if name == "1h" else "secondary",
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
            "judgement": {},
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
            hz["judgement"][est] = {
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
                "R1_positive_as_expected": bool(b1["coef"] > 0),
            }
            log(
                "F3",
                name,
                est,
                json.dumps(r5.clean(hz["judgement"][est])),
            )
        cvars = [*STANDARDIZED, *CONTROLS]
        cm = np.corrcoef(Z[cvars].to_numpy().T)
        hz["correlations_within"] = {
            a: {b: cm[i, j] for j, b in enumerate(cvars)} for i, a in enumerate(cvars)
        }
        res["horizons"][name] = hz
        log("F3", name, "sample", json.dumps(r5.clean(hz["sample"])))
    gate["standardized_and_demeaned_finite"] = finite
    gate["dk_check_vs_report5_driscoll_kraay"] = dk_checks
    worst = {
        q: max(c[q] for c in dk_checks.values())
        for q in ("max_abs_diff_coef_over_se", "max_rel_diff_se", "max_rel_diff_r2")
    }
    gate["dk_check_worst"] = worst
    gate["hour_codes_without_observation"] = {
        k: c["hour_codes_span"] - c["hour_codes_distinct"] for k, c in dk_checks.items()
    }
    gate["passed"] = bool(
        gate["coins_equal_vpin3_by_symbol"]
        and not gate["coins_table_not_equal"]
        and not gate["coins_rolling_not_equal"]
        and not gate["coins_end_bar_not_crossing_bar"]
        and not gate["coins_end_bar_decreasing"]
        and gate["bucket_bars_missing_in_klines"] == 0
        and gate["bucket_bars_max_abs_volume_diff"] <= TOL_F3
        and all(finite.values())
        and all(v <= TOL_F3 for v in worst.values())
    )
    log(
        "F3 gate",
        json.dumps(
            r5.clean({k: v for k, v in gate.items() if k != "dk_check_vs_report5_driscoll_kraay"})
        ),
    )
    return res, gate


# ============================================================================== F1 aggTrades check
AGG_SAMPLE = Path(OUT) / "aggtrades_sample.json"
BYBIT_SAMPLE = Path(OUT) / "bybit_sample.json"
AGG_MINUTES = Path(ob.ROOT) / "data" / "aggtrades_check" / "um"
F1_COIN_DAYS = 60
TERCILES = ("T1", "T2", "T3")
# per coin-day statistics of scripts/aggtrades_check.check_one as stored in the manifest (the spec's
# list first: minutes on both sides, identical volume / taker-buy volume, |dy| median / p99 / max,
# whole-day relative differences, correlation of the volume difference with the next minute's)
F1_MINUTE_STATS = [
    "agg_minutes",
    "kline_minutes_with_volume",
    "volume_share_identical",
    "taker_buy_volume_share_identical",
    "y_abs_diff_median",
    "y_abs_diff_p99",
    "y_max_abs_diff",
    "volume_daily_rel_diff",
    "taker_buy_volume_daily_rel_diff",
    "volume_diff_corr_next_minute",
    "common_minutes",
    "only_aggtrades",
    "only_klines",
    "volume_max_rel_diff",
    "taker_buy_volume_max_rel_diff",
    "count_share_identical",
    "count_max_rel_diff",
    "count_daily_rel_diff",
]
F1_BAR_RULES = ("5min", "1h")
F1_BAR_STATS = [
    "y_max_abs_diff",
    "y_abs_diff_p99",
    "y_corr",
    "y_abs_diff_median",
    "aggtrades_bars",
    "kline_bars",
    "common_bars",
]
F1_RECOMPUTED = [
    "agg_minutes",
    "kline_minutes_with_volume",
    "volume_daily_rel_diff",
    "taker_buy_volume_daily_rel_diff",
]
QUANTILES = {"p05": 0.05, "median": 0.5, "p95": 0.95}
EXPECTED_P99 = 0.01  # spec: minute |dy| 99th percentile expected below 0.01
TOL_F1 = 1e-12


def spread(v: pd.Series) -> dict[str, Any]:
    """Across coin-days: median, 5th and 95th percentiles (pandas linear interpolation), minimum
    and maximum of the defined values of one statistic; n_undefined counts missing values (a
    correlation with a constant side is stored as None)."""
    x = pd.to_numeric(v, errors="coerce").dropna().astype(float)
    return {
        "n": len(x),
        "n_undefined": int(len(v) - len(x)),
        **{k: float(x.quantile(q)) for k, q in QUANTILES.items()},
        "min": float(x.min()),
        "max": float(x.max()),
    }


def f1_table(sample: Mapping[str, Any], tercile: Mapping[str, str]) -> pd.DataFrame:
    """One row per drawn coin-day: symbol, day, liquidity tercile, the A17 minute statistics and the
    bar statistics ('<rule>/<statistic>') of the coin-day's accepted (last) attempt."""
    rows: list[dict[str, Any]] = []
    for r in sample["coin_days"]:
        a = r["attempts"][-1]
        row: dict[str, Any] = {"symbol": r["symbol"], "day": r["day"]}
        row["tercile"] = tercile[r["symbol"]]
        row.update({k: a[k] for k in F1_MINUTE_STATS})
        for rule in F1_BAR_RULES:
            row.update({f"{rule}/{k}": a["bars"][rule][k] for k in F1_BAR_STATS})
        rows.append(row)
    return pd.DataFrame(rows)


def f1_recompute(symbol: str, day: str) -> dict[str, float]:
    """Gate: minute counts and whole-day relative differences of volume and taker-buy volume
    recomputed from the stored aggTrades minute aggregates (data/aggtrades_check/um/<SYM>/<day>
    .parquet) and the local one-minute klines (orderflow.bars.load_minutes), with A17's definitions
    (kline minutes with volume > 0; totals over the minutes present on both sides)."""
    a = pd.read_parquet(AGG_MINUTES / symbol / f"{day}.parquet").set_index("open_time")
    idx = cast(pd.DatetimeIndex, a.index)
    if idx.tz is not None:
        a.index = idx.tz_convert("UTC").tz_localize(None)
    start = pd.Timestamp(day)
    k = ob.load_minutes(symbol).loc[start : start + pd.Timedelta(hours=23, minutes=59)]
    kv = k[k["volume"] > 0]
    common = a.index.intersection(kv.index)
    out = {"agg_minutes": float(len(a)), "kline_minutes_with_volume": float(len(kv))}
    for col in ("volume", "taker_buy_volume"):
        tk = float(kv.loc[common, col].astype(float).sum())
        out[f"{col}_daily_rel_diff"] = (float(a.loc[common, col].astype(float).sum()) - tk) / tk
    return out


def _main_days(symbol: str) -> set[str]:
    """Main-sample days of a test coin: dates of pred2_5min rows with set == "main"."""
    p = pd.read_parquet(r5.pred_path("5min", symbol), columns=["date", "set"])
    return {str(d.date()) for d in pd.DatetimeIndex(p.loc[p["set"] == "main", "date"].unique())}


def f1_aggtrades_summary() -> tuple[dict[str, Any], dict[str, Any]]:
    sample = json.loads(AGG_SAMPLE.read_text())
    tercile: dict[str, str] = json.loads(BYBIT_SAMPLE.read_text())["liquidity_tercile"]
    cd = sample["coin_days"]
    coins = [r["symbol"] for r in cd]
    excluded = set(sample["excluded_a17_coin_days"])
    gate: dict[str, Any] = {
        "coin_days": len(cd),
        "coin_days_status_ok": sum(r["status"] == "ok" for r in cd),
        "distinct_coins": len(set(coins)),
        "coins_equal_draw_order": coins == sample["draw_order"],
        "candidates_equal_test_coins": sample["candidates"] == test_coins(),
        "tercile_table_coins": len(tercile),
        "coins_without_tercile": [c for c in coins if c not in tercile],
        "redraws": sample["totals"]["redraws"],
    }
    ok = (
        gate["coin_days_status_ok"] == F1_COIN_DAYS == len(cd) and not gate["coins_without_tercile"]
    )
    not_main, a17, missing = [], [], []
    worst = dict.fromkeys(F1_RECOMPUTED, 0.0)
    for r in cd if ok else []:
        s, d = r["symbol"], r["day"]
        if d not in _main_days(s):
            not_main.append(f"{s}:{d}")
        if f"{s}:{d}" in excluded:
            a17.append(f"{s}:{d}")
        if not (AGG_MINUTES / s / f"{d}.parquet").exists():
            missing.append(f"{s}:{d}")
            continue
        rc = f1_recompute(s, d)
        for k in F1_RECOMPUTED:
            worst[k] = max(worst[k], abs(rc[k] - float(r["attempts"][-1][k])))
    gate.update(
        {
            "days_not_main_sample": not_main,
            "a17_coin_days_drawn": a17,
            "minute_files_missing": missing,
            "recomputed_max_abs_diff": worst,
        }
    )
    gate["passed"] = bool(
        ok
        and gate["distinct_coins"] == F1_COIN_DAYS
        and gate["coins_equal_draw_order"]
        and gate["candidates_equal_test_coins"]
        and not not_main
        and not a17
        and not missing
        and all(v <= TOL_F1 for v in worst.values())
    )
    log("F1 gate", json.dumps(r5.clean(gate)))
    if not gate["passed"]:
        return {}, gate
    t = f1_table(sample, tercile)
    stats = [*F1_MINUTE_STATS, *(f"{r}/{k}" for r in F1_BAR_RULES for k in F1_BAR_STATS)]
    res: dict[str, Any] = {
        "n_coin_days": len(t),
        "coin_days_by_tercile": {g: int((t["tercile"] == g).sum()) for g in TERCILES},
        "tercile_ranges_liquidity": json.loads(BYBIT_SAMPLE.read_text())["tercile_ranges"],
        "first_day": str(t["day"].min()),
        "last_day": str(t["day"].max()),
        "summary": {k: spread(t[k]) for k in stats},
        "by_tercile": {
            g: {k: spread(t.loc[t["tercile"] == g, k]) for k in stats} for g in TERCILES
        },
        "expectation": {
            "volume_daily_rel_diff_exactly_zero": int((t["volume_daily_rel_diff"] == 0).sum()),
            "taker_buy_volume_daily_rel_diff_exactly_zero": int(
                (t["taker_buy_volume_daily_rel_diff"] == 0).sum()
            ),
            "max_abs_volume_daily_rel_diff": float(t["volume_daily_rel_diff"].abs().max()),
            "max_abs_taker_buy_volume_daily_rel_diff": float(
                t["taker_buy_volume_daily_rel_diff"].abs().max()
            ),
            "minute_y_abs_diff_p99_below_0.01": int((t["y_abs_diff_p99"] < EXPECTED_P99).sum()),
            "n_coin_days": len(t),
        },
        "coin_days": {
            f"{s}:{d}": g for s, d, g in zip(t["symbol"], t["day"], t["tercile"], strict=True)
        },
    }
    log("F1", json.dumps(r5.clean({k: res["summary"][k] for k in ("y_abs_diff_p99", "1h/y_corr")})))
    return res, gate


# ================================================================================== F2 Bybit check
BYBIT_PQ = str(Path(ob.ROOT) / "data" / "bybit_minute")  # str like ob.PQ_DIR
F2_RULES = ("5min", "15min", "1h")
F2_COINS, F2_PER_TERCILE, F2_WINDOWS, F2_DAYS, F2_WARMUP = 12, 4, 3, 9, 2
F2_EST = [
    "M0b_median",
    "M3_bvc_normal",
    "M4_bvc_t",
    "M5_bvc_cal",
    "M10_bvc1m",
    "M11_bvc1m_normal",
    "M12_bvc1m_cal",
    "M6_gbm",
    "M15_gbm_bvc1m",
]
F2_TESTS = {"M10_vs_M0b": ("M10_bvc1m", "M0b_median"), "M12_vs_M5": ("M12_bvc1m_cal", "M5_bvc_cal")}
VENUES = ("bybit", "binance")
OHLC = ["open", "high", "low", "close"]
# descriptive split (not in the spec): Bybit files dated 2024-04-22 or earlier have no ZeroPlusTick
TICK_SPLIT = "2024-04-23"
PERIODS = {f"before_{TICK_SPLIT}": False, f"from_{TICK_SPLIT}": True}
SPLIT_RULES = ("5min", "1h")


def window_span(days: Sequence[str]) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last minute of a window of consecutive UTC days."""
    return pd.Timestamp(days[0]), pd.Timestamp(days[-1]) + pd.Timedelta(hours=23, minutes=59)


def fill_grid(m: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, int]:
    """Bybit minutes of [start, end] on the full minute grid, as the Binance klines show minutes
    without trades: volume = taker_buy_volume = 0 and open = high = low = close = the close of the
    previous minute (carried through runs of empty minutes). Also the number of filled minutes. A
    window whose first minute has no trade keeps NaN prices there (the F2 gate requires a trade)."""
    grid = pd.date_range(start, end, freq="min", name=m.index.name)
    x = m.loc[start:end].reindex(grid)
    empty = x["close"].isna().to_numpy()
    x[["volume", "taker_buy_volume"]] = x[["volume", "taker_buy_volume"]].fillna(0.0)
    prev_close = x["close"].ffill()
    for c in OHLC:
        x[c] = x[c].fillna(prev_close)
    return x, int(empty.sum())


def flat_violations(m: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> tuple[int, int]:
    """Zero-volume minutes of [start, end] and how many of them are not open = high = low = close =
    previous close with zero taker-buy volume (the previous close may precede the window)."""
    prev = m["close"].shift(1).loc[start:end]
    x = m.loc[start:end]
    zero = (x["volume"] == 0).to_numpy()
    flat = (x[OHLC].eq(prev, axis=0).all(axis=1) & (x["taker_buy_volume"] == 0)).to_numpy()
    return int(zero.sum()), int((zero & ~flat).sum())


def window_frames(minutes: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """orderflow.run.frames2 on one window's minutes: minute_features, then per bar size aggregate,
    minute_bvc and features (no daily bars, no intrabar windows)."""
    mf = ob.minute_features(minutes)
    return {
        rule: ob.features(ob.aggregate(minutes, rule), rule, ob.minute_bvc(mf, rule))
        for rule in F2_RULES
    }


def f2_models() -> dict[str, Any]:
    """Stored Binance parameters as orderflow.run.predict2 loads them: load_models (whole-bar
    calibration, LightGBM), train2_log.json (training median, one-minute calibration) and the
    gbm15 boosters."""
    import lightgbm as lgb

    return {
        "old": load_models(),
        "log2": json.loads((Path(OUT) / "train2_log.json").read_text()),
        "gbm15": {r: lgb.Booster(model_file=Path(OUT, f"gbm15_{r}.txt")) for r in F2_RULES},
    }


def f2_estimates(g: pd.DataFrame, rule: str, models: Mapping[str, Any]) -> pd.DataFrame:
    """The nine F2 columns for the rows g of a features frame with the statements of
    orderflow.run.predict2 (stored Binance parameters, float32 as stored), plus y, volume, date."""
    old, L, gbm15 = models["old"][rule], models["log2"][rule], models["gbm15"][rule]
    c = _cal_inputs(g)
    out = pd.DataFrame(
        {"date": g["date"], "y": g["y"].astype("float32"), "volume": g["volume"]}, index=g.index
    )
    out["M0b_median"] = np.float32(L["median"])
    out["M3_bvc_normal"] = c["M3_bvc_normal"].astype("float32")
    out["M4_bvc_t"] = c["M4_bvc_t"].astype("float32")
    out["M5_bvc_cal"] = apply_calibration(c["M4_bvc_t"], old["cal"]).astype("float32")
    out["M10_bvc1m"] = g["bvc1m_t"].astype("float32")
    out["M11_bvc1m_normal"] = g["bvc1m_n"].astype("float32")
    out["M12_bvc1m_cal"] = apply_calibration(c["bvc1m_t"], L["cal"]["M12_bvc1m_cal"]).astype(
        "float32"
    )
    out["M6_gbm"] = np.clip(old["gbm"].predict(g[ob.FEATURES].to_numpy()), 0, 1).astype("float32")
    out["M15_gbm_bvc1m"] = np.clip(gbm15.predict(_x15(g)), 0, 1).astype("float32")
    return out


def _stored_diff(mine: pd.DataFrame, stored: pd.DataFrame) -> dict[str, Any]:
    """Recomputed Binance columns against the stored pred2 rows with the same open_time: rows
    compared, y mismatches (exact float32 comparison), max absolute difference and share of exactly
    equal values per estimator column."""
    ov = mine.index.intersection(stored.index)
    a, b = mine.loc[ov], stored.loc[ov]
    out: dict[str, Any] = {
        "rows": len(ov),
        "y_mismatches": int((a["y"].to_numpy() != b["y"].to_numpy()).sum()),
    }
    for k in F2_EST:
        d = np.abs(a[k].to_numpy(np.float64) - b[k].to_numpy(np.float64))
        out[k] = (float(d.max()) if len(d) else 0.0, int((d == 0).sum()))
    return out


def _f2_coin(
    coin: Mapping[str, Any], models: Mapping[str, Any], manifest_minutes: Mapping[str, int]
) -> tuple[dict[str, list[pd.DataFrame]], dict[str, Any]]:
    """Evaluation rows of one coin's three windows for both venues (key '<venue>/<rule>'; the two
    venues' frames of a rule have the same rows in the same order) and the coin's gate values."""
    sym = coin["symbol"]
    bn_all = ob.load_minutes(sym)
    by_all = ob.load_minutes(sym, pq_dir=BYBIT_PQ)
    main_days = _main_days(sym)
    stored = {
        r: pd.read_parquet(r5.pred_path(r, sym), columns=["date", "y", *F2_EST]) for r in F2_RULES
    }
    rows: dict[str, list[pd.DataFrame]] = {f"{v}/{r}": [] for v in VENUES for r in F2_RULES}
    info: dict[str, Any] = {"windows": [], "stored": {r: [] for r in F2_RULES}}
    for w in coin["windows"]:
        days, ev_days = w["days"], pd.DatetimeIndex(w["evaluation_days"])
        start, end = window_span(days)
        grid = pd.date_range(start, end, freq="min")
        bn = bn_all.loc[start:end]
        by_raw = by_all.loc[start:end]
        by, n_filled = fill_grid(by_all, start, end)
        n_zero, n_bad = flat_violations(bn_all, start, end)
        wi: dict[str, Any] = {
            "start": days[0],
            "days": len(days),
            "days_not_main_sample": [d for d in days if d not in main_days],
            "binance_full_grid": bool(bn.index.equals(grid)),
            "binance_zero_volume_minutes": n_zero,
            "binance_zero_volume_not_flat": n_bad,
            "bybit_minutes_with_trades": len(by_raw),
            "bybit_minutes_manifest": sum(manifest_minutes[f"{sym}:{d}"] for d in days),
            "bybit_first_minute_traded": bool(len(by_raw) > 0 and by_raw.index[0] == start),
            "bybit_filled_minutes": n_filled,
            "bybit_nan_after_fill": int(by[OHLC].isna().to_numpy().sum()),
            "rows": {},
        }
        fb, fn = window_frames(by), window_frames(bn)
        for rule in F2_RULES:
            gb, gn = fb[rule], fn[rule]
            mb = gb["usable2"] & gb["date"].isin(ev_days)
            mn = gn["usable2"] & gn["date"].isin(ev_days)
            common = gb.index[mb.to_numpy()].intersection(gn.index[mn.to_numpy()])
            en_all = f2_estimates(gn[mn], rule, models)
            st = stored[rule]
            st_ev = st[st["date"].isin(ev_days)]
            sd = _stored_diff(en_all, st_ev)
            sd["binance_rows_not_in_stored"] = len(en_all.index.difference(st_ev.index))
            sd["stored_rows_not_in_binance_rows"] = len(st_ev.index.difference(en_all.index))
            info["stored"][rule].append(sd)
            eb = f2_estimates(gb.loc[common], rule, models)
            for venue, e in (("bybit", eb), ("binance", en_all.loc[common])):
                rows[f"{venue}/{rule}"].append(e.assign(symbol=sym, window=w["index"]))
            wi["rows"][rule] = {
                "bybit_usable2": int(mb.sum()),
                "binance_usable2": int(mn.sum()),
                "common": len(common),
            }
        info["windows"].append(wi)
    return rows, info


def f2_metrics(d: pd.DataFrame) -> dict[str, Any]:
    """Pooled metrics of one venue and bar size: report2.metric_row per estimator (MAE, R2 = 1 -
    MSE / var(y), corr = rho, sd = s, ...), the MAE reduction relative to M0b and the implied
    slope rho sd(y) / s (sd with ddof = 0, as report2.scale)."""
    y = d["y"].to_numpy(float)
    sd_y = float(y.std())
    out: dict[str, Any] = {
        "n_rows": len(d),
        "n_coins": int(d["symbol"].nunique()),
        "n_coin_days": int(d.groupby(["symbol", "date"]).ngroups),
        "mean_y": float(y.mean()),
        "sd_y": sd_y,
        "estimators": {},
    }
    base = metric_row(d, "M0b_median")["mae"]
    for m in F2_EST:
        r = metric_row(d, m)
        r["mae_reduction_vs_M0b"] = 1.0 - r["mae"] / base
        r["implied_slope"] = None if r["corr"] is None else r["corr"] * sd_y / r["sd"]
        out["estimators"][m] = r
    return out


def f2_tests(D: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    """The six pre-specified comparisons of one venue (M10 vs M0b and M12 vs M5 at each bar size):
    evaluate.daily_differential of the absolute errors, evaluate.one_sided_less (H1: the first has
    the smaller error), Holm over the six one-sided p-values."""
    res: dict[str, Any] = {}
    for rule, d in D.items():
        y = d["y"].to_numpy(float)
        for name, (a, b) in F2_TESTS.items():
            ea, eb = np.abs(d[a].to_numpy(float) - y), np.abs(d[b].to_numpy(float) - y)
            r = ev.one_sided_less(ev.daily_differential(ea, eb, d["date"], d["symbol"]))
            r.update(
                {
                    "mae_a": float(ea.mean()),
                    "mae_b": float(eb.mean()),
                    "pct_reduction": float(1 - ea.mean() / eb.mean()),
                }
            )
            res[f"{name}_{rule}"] = r
    adj = ev.holm({k: v["p_one_sided"] for k, v in res.items()})
    for k, p in adj.items():
        res[k]["p_holm"] = p
    return res


def cross_venue(yb: NDArray[np.float64], yn: NDArray[np.float64]) -> dict[str, Any]:
    """Pearson correlation and mean absolute difference of the true shares of the same bars."""
    return {
        "n_rows": len(yb),
        "corr": float(np.corrcoef(yb, yn)[0, 1]),
        "mean_abs_diff": float(np.abs(yb - yn).mean()),
    }


def tick_shares(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pooled tick-direction check over Bybit day files: share of side == Buy trades with
    tickDirection PlusTick or ZeroPlusTick, of side == Sell trades with MinusTick or ZeroMinusTick,
    and the files with any ZeroPlusTick / ZeroMinusTick trade."""
    b = sum(int(r["buy_trades"]) for r in recs)
    s = sum(int(r["sell_trades"]) for r in recs)

    def has(tick: str) -> int:
        return sum(any(t.get(tick, 0) > 0 for t in r["side_tick_counts"].values()) for r in recs)

    return {
        "files": len(recs),
        "buy_trades": b,
        "sell_trades": s,
        "buy_share_plus_or_zeroplus": sum(int(r["buy_plus_or_zeroplus"]) for r in recs) / b,
        "sell_share_minus_or_zerominus": sum(int(r["sell_minus_or_zerominus"]) for r in recs) / s,
        "files_with_zero_plus_tick": has("ZeroPlusTick"),
        "files_with_zero_minus_tick": has("ZeroMinusTick"),
    }


def f2_tick(manifest: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """Tick-direction check from the manifest counts: per coin-day, per coin and pooled, each also
    split by file date before / from 2024-04-23 (descriptive addition); and whether the per-coin
    shares equal the manifest's tick_check_by_coin."""
    dl: Mapping[str, Mapping[str, Any]] = manifest["downloads"]
    coins = [c["symbol"] for c in manifest["coins"]]

    def split(keys: Sequence[str]) -> dict[str, Any]:
        out = {"all": tick_shares([dl[k] for k in keys])}
        for name, late in PERIODS.items():
            sub = [dl[k] for k in keys if (k.split(":")[1] >= TICK_SPLIT) == late]
            if sub:
                out[name] = tick_shares(sub)
        return out

    by_coin = {c: split([k for k in dl if k.split(":")[0] == c]) for c in coins}
    ref = manifest["tick_check_by_coin"]
    same = all(
        by_coin[c]["all"][q] == ref[c][q] and by_coin[c]["all"]["files"] == ref[c]["days"]
        for c in coins
        for q in ("buy_share_plus_or_zeroplus", "sell_share_minus_or_zerominus")
    )
    res = {
        "pooled": split(list(dl)),
        "by_coin": by_coin,
        "by_coin_day": {
            k: {
                "buy_share_plus_or_zeroplus": r["buy_plus_or_zeroplus"] / r["buy_trades"],
                "sell_share_minus_or_zerominus": r["sell_minus_or_zerominus"] / r["sell_trades"],
            }
            for k, r in dl.items()
        },
    }
    return res, same


def f2_bybit() -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = json.loads(BYBIT_SAMPLE.read_text())
    coins = manifest["coins"]
    minutes = {k: int(r["minutes"]) for k, r in manifest["downloads"].items()}
    tick, tick_same = f2_tick(manifest)
    gate: dict[str, Any] = {
        "manifest_status": manifest["status"],
        "files_selected": manifest["totals"]["files_selected"],
        "files_stored": manifest["totals"]["files_stored"],
        "download_failures": len(manifest["download_failures"]),
        "n_coins": len(coins),
        "coins_per_tercile": {t: sum(c["tercile"] == t for c in coins) for t in TERCILES},
        "windows_per_coin": sorted({len(c["windows"]) for c in coins}),
        "days_per_window": sorted({len(w["days"]) for c in coins for w in c["windows"]}),
        "warmup_days_per_window": sorted(
            {len(w["warmup_days"]) for c in coins for w in c["windows"]}
        ),
        "windows_overlapping_within_coin": [
            c["symbol"]
            for c in coins
            if len({d for w in c["windows"] for d in w["days"]}) != F2_WINDOWS * F2_DAYS
        ],
        "tick_check_equals_manifest": tick_same,
    }
    models = f2_models()
    acc: dict[str, list[pd.DataFrame]] = {f"{v}/{r}": [] for v in VENUES for r in F2_RULES}
    per_coin: dict[str, dict[str, Any]] = {}
    t0 = time.time()
    for c in coins:
        rows, info = _f2_coin(c, models, minutes)
        for k, v in rows.items():
            acc[k].extend(v)
        per_coin[c["symbol"]] = info
        log("F2", c["symbol"], json.dumps(info["windows"][0]["rows"]), f"{time.time() - t0:.0f}s")
    W = [w for i in per_coin.values() for w in i["windows"]]
    stored: dict[str, Any] = {}
    for rule in F2_RULES:
        S = [s for i in per_coin.values() for s in i["stored"][rule]]
        stored[rule] = {
            "rows_compared": sum(s["rows"] for s in S),
            "y_mismatches": sum(s["y_mismatches"] for s in S),
            "binance_rows_not_in_stored": sum(s["binance_rows_not_in_stored"] for s in S),
            "stored_rows_not_in_binance_rows": sum(s["stored_rows_not_in_binance_rows"] for s in S),
            "max_abs_diff": {k: max(s[k][0] for s in S) for k in F2_EST},
            "share_exactly_equal": {
                k: sum(s[k][1] for s in S) / n_cmp if (n_cmp := sum(s["rows"] for s in S)) else None
                for k in F2_EST
            },
        }
    D = {k: pd.concat(v) for k, v in acc.items()}
    finite = {
        k: bool(np.isfinite(d[["y", *F2_EST]].to_numpy(np.float64)).all()) for k, d in D.items()
    }
    aligned = all(
        D[f"bybit/{r}"].index.equals(D[f"binance/{r}"].index)
        and (D[f"bybit/{r}"]["symbol"].to_numpy() == D[f"binance/{r}"]["symbol"].to_numpy()).all()
        for r in F2_RULES
    )
    gate.update(
        {
            "window_days_not_main_sample": [
                f"{s}:{d}"
                for s, i in per_coin.items()
                for w in i["windows"]
                for d in w["days_not_main_sample"]
            ],
            "binance_windows_not_full_grid": sum(not w["binance_full_grid"] for w in W),
            "binance_zero_volume_minutes": sum(w["binance_zero_volume_minutes"] for w in W),
            "binance_zero_volume_minutes_not_flat_at_previous_close": sum(
                w["binance_zero_volume_not_flat"] for w in W
            ),
            "bybit_windows_first_minute_without_trade": sum(
                not w["bybit_first_minute_traded"] for w in W
            ),
            "bybit_windows_minutes_not_equal_manifest": sum(
                w["bybit_minutes_with_trades"] != w["bybit_minutes_manifest"] for w in W
            ),
            "bybit_filled_minutes": sum(w["bybit_filled_minutes"] for w in W),
            "bybit_nan_prices_after_fill": sum(w["bybit_nan_after_fill"] for w in W),
            "evaluation_rows_finite": finite,
            "venues_aligned": aligned,
            "binance_vs_stored_pred2": stored,
        }
    )
    gate["passed"] = bool(
        gate["manifest_status"] == "complete"
        and gate["files_stored"] == gate["files_selected"] == F2_COINS * F2_WINDOWS * F2_DAYS
        and gate["download_failures"] == 0
        and gate["n_coins"] == F2_COINS
        and all(v == F2_PER_TERCILE for v in gate["coins_per_tercile"].values())
        and gate["windows_per_coin"] == [F2_WINDOWS]
        and gate["days_per_window"] == [F2_DAYS]
        and gate["warmup_days_per_window"] == [F2_WARMUP]
        and not gate["windows_overlapping_within_coin"]
        and tick_same
        and not gate["window_days_not_main_sample"]
        and gate["binance_windows_not_full_grid"] == 0
        and gate["binance_zero_volume_minutes_not_flat_at_previous_close"] == 0
        and gate["bybit_windows_first_minute_without_trade"] == 0
        and gate["bybit_windows_minutes_not_equal_manifest"] == 0
        and gate["bybit_nan_prices_after_fill"] == 0
        and all(finite.values())
        and aligned
        and all(s["rows_compared"] > 0 and s["y_mismatches"] == 0 for s in stored.values())
    )
    log("F2 gate", json.dumps(r5.clean(gate)))
    if not gate["passed"]:
        return {}, gate
    res: dict[str, Any] = {
        "sample": {
            "coins": {
                c["symbol"]: {
                    "tercile": c["tercile"],
                    "window_starts": [w["start"] for w in c["windows"]],
                }
                for c in coins
            },
            "replacements": [
                {"dropped": r["symbol"], "tercile": r["tercile"], "replacement": r["replacement"]}
                for r in manifest["replacements"]
            ],
            "evaluation_coin_days": sum(
                len(w["evaluation_days"]) for c in coins for w in c["windows"]
            ),
        },
        "rows": {
            rule: {
                q: sum(w["rows"][rule][q] for w in W)
                for q in ("bybit_usable2", "binance_usable2", "common")
            }
            for rule in F2_RULES
        },
        "metrics": {v: {r: f2_metrics(D[f"{v}/{r}"]) for r in F2_RULES} for v in VENUES},
        "tests": {v: f2_tests({r: D[f"{v}/{r}"] for r in F2_RULES}) for v in VENUES},
        "expected_signs": {},
        "cross_venue_true_share": {},
        "cross_venue_true_share_by_period": {},
        "tick_direction": tick,
    }
    for venue in VENUES:
        res["expected_signs"][venue] = {}
        for r in F2_RULES:
            mae = {m: x["mae"] for m, x in res["metrics"][venue][r]["estimators"].items()}
            res["expected_signs"][venue][r] = {
                "M10_mae_below_M0b": bool(mae["M10_bvc1m"] < mae["M0b_median"]),
                "M12_mae_below_M5": bool(mae["M12_bvc1m_cal"] < mae["M5_bvc_cal"]),
                "M4_mae_above_M0b": bool(mae["M4_bvc_t"] > mae["M0b_median"]),
            }
    for rule in F2_RULES:
        b, n = D[f"bybit/{rule}"], D[f"binance/{rule}"]
        yb, yn = b["y"].to_numpy(np.float64), n["y"].to_numpy(np.float64)
        res["cross_venue_true_share"][rule] = cross_venue(yb, yn)
        if rule in SPLIT_RULES:
            late = (b["date"] >= pd.Timestamp(TICK_SPLIT)).to_numpy()
            res["cross_venue_true_share_by_period"][rule] = {
                name: {
                    **cross_venue(yb[late == lt], yn[late == lt]),
                    "n_coin_days": int(b[late == lt].groupby(["symbol", "date"]).ngroups),
                    "coins": sorted(b.loc[late == lt, "symbol"].unique().tolist()),
                }
                for name, lt in PERIODS.items()
            }
    for venue in VENUES:
        p_holm = {k: t["p_holm"] for k, t in res["tests"][venue].items()}
        log("F2", venue, json.dumps(r5.clean(p_holm)))
    return res, gate


# ========================================================================= G (addendum G, round 9)
SPEC_G = (
    'jfm_paper/ANALYSIS_ADDENDUM.md section "补充 G" (written 2026-12-05T11:00:30Z, before these '
    "computations; post hoc, later than addendum F and after its results; responds to referee "
    "report 9, whose scratch scripts had computed most of these quantities)"
)
G_LAGS = (48, 168, 336)  # G2: Driscoll-Kraay lags in hours (two days, one week, two weeks)
G_SPLIT = "2024-11-01"  # G4: first hour of the second half (referee's choice, about the midpoint)
G_SPLIT_REGS = ("R1", "R3")  # G2 and G4: per BVC version, plus R4 (true VPIN alone)
TOL_G = 1e-10  # gate: G regression function against the stored F3 results
TOL_G_SE = 1e-8  # gate: statsmodels DK standard errors against the calendar-hour formula
TICKS = ("PlusTick", "MinusTick", "ZeroPlusTick", "ZeroMinusTick")


def dk_se_calendar_lags(
    X: NDArray[np.float64], e: NDArray[np.float64], hour_code: NDArray[np.int64], lags: int
) -> NDArray[np.float64]:
    """dk_se_calendar with the number of lags as a parameter (the same statements; with lags = 24
    it equals dk_se_calendar, checked in the G gate)."""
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


def g_fit(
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


def g_regressions(est: str) -> dict[str, tuple[str, ...]]:
    """The F3 regressions of one BVC version: R1-R5 for M4, R1-R3 for M10 and M3, with "bvc"
    replaced by the version's VPIN series."""
    var = BVC[est]
    return {
        rk: tuple(var if v == "bvc" else v for v in spec)
        for rk, spec in REGRESSIONS.items()
        if est == "M4_bvc_t" or rk in REGRESSIONS_REPEATED
    }


def g_panel() -> pd.DataFrame:
    """The F3 hourly panel, rebuilt with the F3 functions (load, _a1_rows, _f3_coin)."""
    g = load("5min", ["date", "symbol", "volume", "set", "bucket", *SHARES.values()])
    g = g[g["set"] == "main"]
    main_days = g.groupby("symbol")["date"].unique()
    panels: list[pd.DataFrame] = []
    for s, x in _a1_rows(g):
        r = _f3_coin(s, x, np.asarray(main_days[s]))
        if r is not None:
            panels.append(r[0])
    return pd.concat(panels, ignore_index=True)


def g_sample(panel: pd.DataFrame, name: str) -> tuple[pd.DataFrame, str]:
    """F3 estimation sample of one horizon (the same statements as f3_vpin_regressions)."""
    dep = f"lrv_next_{name}"
    d = panel[panel[[dep, *CONTROLS, *STANDARDIZED]].notna().all(axis=1)]
    return d.sort_values(["symbol", "hour"]).reset_index(drop=True), dep


def g_halves(d: pd.DataFrame, dep: str) -> tuple[dict[str, Any], float]:
    """G4: the 1-hour estimation sample split at G_SPLIT by forecast origin; each half
    standardized and demeaned within coin on its own rows (coins with fewer than 2 rows or a zero
    within-coin standard deviation of a standardized series in the half are dropped), R1 and R3 of
    each BVC version and R4 with controls and 24 lags."""
    late = np.asarray(pd.DatetimeIndex(d["hour"]) >= pd.Timestamp(G_SPLIT))
    out: dict[str, Any] = {}
    worst = 0.0
    for half, mask in ((f"before_{G_SPLIT}", ~late), (f"from_{G_SPLIT}", late)):
        dh = d[mask]
        n = dh.groupby("symbol").size()
        sd = dh.groupby("symbol")[STANDARDIZED].std(ddof=1)
        bad = n.index[(n < 2) | (sd.fillna(0.0) == 0).any(axis=1)].tolist()
        dh = dh[~dh["symbol"].isin(bad)].reset_index(drop=True)
        Z, hc, info = within(dh, dep)
        regs: dict[str, Any] = {}
        for est in BVC:
            regs[est] = {}
            for rk, xs in g_regressions(est).items():
                if rk in G_SPLIT_REGS or (est == "M4_bvc_t" and rk == "R4"):
                    regs[est][rk], w = g_fit(Z, dep, xs, hc)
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


def g_tick(manifest: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """G3: side x tickDirection counts of the stored Bybit manifest, by file date before / from
    2024-04-23 and pooled: zero-tick shares and how zero ticks are coded, and the uptick share of
    Buy and the downtick share of Sell among trades at a price change (PlusTick or MinusTick),
    pooled and per coin. Gate values: per file, the counts sum to buy_trades / sell_trades, and the
    F2 check shares recomputed from the counts."""
    dl: Mapping[str, Mapping[str, Any]] = manifest["downloads"]
    bad_sum = [
        k
        for k, r in dl.items()
        if sum(r["side_tick_counts"].get("Buy", {}).values()) != r["buy_trades"]
        or sum(r["side_tick_counts"].get("Sell", {}).values()) != r["sell_trades"]
    ]

    def summary(keys: Sequence[str]) -> dict[str, Any]:
        c = {
            side: {
                tk: sum(int(dl[k]["side_tick_counts"].get(side, {}).get(tk, 0)) for k in keys)
                for tk in TICKS
            }
            for side in ("Buy", "Sell")
        }
        other = {
            side: sum(
                int(v)
                for k in keys
                for tk, v in dl[k]["side_tick_counts"].get(side, {}).items()
                if tk not in TICKS
            )
            for side in ("Buy", "Sell")
        }
        nb = sum(int(dl[k]["buy_trades"]) for k in keys)
        ns = sum(int(dl[k]["sell_trades"]) for k in keys)
        b, s = c["Buy"], c["Sell"]
        bz, sz = b["ZeroPlusTick"] + b["ZeroMinusTick"], s["ZeroPlusTick"] + s["ZeroMinusTick"]
        bp, sp = b["PlusTick"] + b["MinusTick"], s["PlusTick"] + s["MinusTick"]
        return {
            "files": len(keys),
            "coins": sorted({k.split(":")[0] for k in keys}),
            "buy_trades": nb,
            "sell_trades": ns,
            "counts": c,
            "other_tick_values": other,
            "buy_zero_tick_share": bz / nb,
            "sell_zero_tick_share": sz / ns,
            "buy_zero_ticks_coded_zero_minus": b["ZeroMinusTick"] / bz if bz else None,
            "sell_zero_ticks_coded_zero_minus": s["ZeroMinusTick"] / sz if sz else None,
            "buy_uptick_share_at_price_change": b["PlusTick"] / bp if bp else None,
            "sell_downtick_share_at_price_change": s["MinusTick"] / sp if sp else None,
            "buy_share_plus_or_zeroplus": (b["PlusTick"] + b["ZeroPlusTick"]) / nb,
            "sell_share_minus_or_zerominus": (s["MinusTick"] + s["ZeroMinusTick"]) / ns,
        }

    def split(keys: Sequence[str]) -> dict[str, Any]:
        out = {"all": summary(keys)}
        for name, late in PERIODS.items():
            sub = [k for k in keys if (k.split(":")[1] >= TICK_SPLIT) == late]
            if sub:
                out[name] = summary(sub)
        return out

    coins = [c["symbol"] for c in manifest["coins"]]
    pooled = split(list(dl))
    by_coin = {
        c: {
            p: {
                q: v[q]
                for q in (
                    "files",
                    "buy_uptick_share_at_price_change",
                    "sell_downtick_share_at_price_change",
                )
            }
            for p, v in split([k for k in dl if k.split(":")[0] == c]).items()
        }
        for c in coins
    }
    gate = {"files_counts_not_summing_to_trades": bad_sum}
    return {"pooled": pooled, "by_coin": by_coin}, gate


def g_bybit_periods() -> tuple[dict[str, Any], dict[str, Any]]:
    """G5: the F2 evaluation rows rebuilt with _f2_coin; gate: the pooled metrics of both venues
    equal report9.json F2 metrics; result: f2_metrics of the Bybit rows by evaluation date before /
    from 2024-04-23."""
    manifest = json.loads(BYBIT_SAMPLE.read_text())
    minutes = {k: int(r["minutes"]) for k, r in manifest["downloads"].items()}
    models = f2_models()
    acc: dict[str, list[pd.DataFrame]] = {f"{v}/{r}": [] for v in VENUES for r in F2_RULES}
    for c in manifest["coins"]:
        rows, _ = _f2_coin(c, models, minutes)
        for k, v in rows.items():
            acc[k].extend(v)
    D = {k: pd.concat(v) for k, v in acc.items()}
    mine = r5.clean({v: {r: f2_metrics(D[f"{v}/{r}"]) for r in F2_RULES} for v in VENUES})
    stored = json.loads(RESULT.read_text())["F2"]["metrics"]
    same = json.dumps(mine, sort_keys=True) == json.dumps(stored, sort_keys=True)
    res: dict[str, Any] = {}
    for rule in F2_RULES:
        b = D[f"bybit/{rule}"]
        late = (b["date"] >= pd.Timestamp(TICK_SPLIT)).to_numpy()
        res[rule] = {name: f2_metrics(b[late == lt]) for name, lt in PERIODS.items()}
    return res, {"f2_metrics_equal_stored": same}


def g_after_review() -> tuple[dict[str, Any], dict[str, Any]]:
    stored_f3 = json.loads(RESULT.read_text())["F3"]["horizons"]
    t0 = time.time()
    panel = g_panel()
    log("G panel", len(panel), f"{time.time() - t0:.0f}s")
    gate: dict[str, Any] = {"samples_equal_F3": {}, "F3_reproduced_max_abs_diff": {}}
    worst_se = 0.0
    res: dict[str, Any] = {
        "spec": SPEC_G,
        "label": "not specified in advance (post hoc, after referee report 9)",
        "horizons": {},
    }
    for name in HORIZONS:
        d, dep = g_sample(panel, name)
        Z, hc, _ = within(d, dep)
        st = stored_f3[name]
        smp = {
            "n_obs": len(d),
            "n_coins": int(d["symbol"].nunique()),
            "n_hours": len(np.unique(hc)),
        }
        gate["samples_equal_F3"][name] = all(st["sample"][k] == v for k, v in smp.items())
        # ---- gate: the F3 regressions with controls and 24 lags, with g_fit
        with_ctrl: dict[str, dict[str, Any]] = {}
        diff = 0.0
        for est in BVC:
            with_ctrl[est] = {}
            for rk, xs in g_regressions(est).items():
                out, w = g_fit(Z, dep, xs, hc)
                worst_se = max(worst_se, w)
                with_ctrl[est][rk] = out
                ref = st["regressions"][est][rk]
                diff = max(diff, abs(out["r2_within"] - ref["r2_within"]))
                for c, prm in out["params"].items():
                    for q in ("coef", "se_dk", "t", "p_two_sided"):
                        diff = max(diff, abs(prm[q] - ref["params"][c][q]))
        gate["F3_reproduced_max_abs_diff"][name] = diff
        # ---- G1: without the three controls; C-bar alone; R0 = controls only
        noctrl: dict[str, Any] = {}
        for est in BVC:
            noctrl[est] = {}
            for rk, xs in g_regressions(est).items():
                noctrl[est][rk], w = g_fit(Z, dep, xs, hc, controls=False)
                worst_se = max(worst_se, w)
        noctrl["C_alone"], w = g_fit(Z, dep, ["C"], hc, controls=False)
        worst_se = max(worst_se, w)
        r0, w = g_fit(Z, dep, [], hc)
        worst_se = max(worst_se, w)
        r2_gain = {
            f"{est}/{rk}": with_ctrl[est][rk]["r2_within"] - r0["r2_within"]
            for est in BVC
            for rk in with_ctrl[est]
        }
        # ---- G2: Driscoll-Kraay lags
        bw: dict[str, Any] = {}
        for lags in G_LAGS:
            bw[str(lags)] = {}
            for est in BVC:
                bw[str(lags)][est] = {}
                for rk, xs in g_regressions(est).items():
                    if rk in G_SPLIT_REGS or (est == "M4_bvc_t" and rk == "R4"):
                        bw[str(lags)][est][rk], w = g_fit(Z, dep, xs, hc, lags=lags)
                        worst_se = max(worst_se, w)
            bw[str(lags)]["R3_bvc_p_below_0.05"] = {
                est: bool(bw[str(lags)][est]["R3"]["params"][var]["p_two_sided"] < ALPHA)
                for est, var in BVC.items()
            }
        hz: dict[str, Any] = {
            "sample": smp,
            "G1_without_controls": noctrl,
            "G1_R0_controls_only": r0,
            "G1_r2_gain_over_R0": r2_gain,
            "G1_max_r2_gain_over_R0": max(r2_gain.values()),
            "G2_dk_lags": bw,
        }
        if name == "1h":
            hz["G4_halves"], w = g_halves(d, dep)
            worst_se = max(worst_se, w)
        res["horizons"][name] = hz
        m4 = noctrl["M4_bvc_t"]
        log(
            "G",
            name,
            json.dumps(
                r5.clean(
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
    # ---- G3 and G5 (Bybit)
    manifest = json.loads(BYBIT_SAMPLE.read_text())
    tick, gate_tick = g_tick(manifest)
    stored_tick = json.loads(RESULT.read_text())["F2"]["tick_direction"]["pooled"]
    gate_tick["f2_shares_equal_stored"] = all(
        tick["pooled"][p][q] == stored_tick[p][q]
        for p in stored_tick
        for q in ("buy_share_plus_or_zeroplus", "sell_share_minus_or_zerominus", "files")
    )
    res["G3_tick_direction"] = tick
    res["G5_bybit_by_period"], gate_g5 = g_bybit_periods()
    log("G3", json.dumps(r5.clean({p: v for p, v in tick["pooled"].items() if p != "all"}))[:900])
    gate.update(
        {
            "dk_se_formula_max_rel_diff": worst_se,
            "dk_formula_lags24_equals_dk_se_calendar": None,
            "G3": gate_tick,
            "G5": gate_g5,
        }
    )
    # the lag-parameterized formula equals dk_se_calendar at 24 lags (one regression, exact)
    d, dep = g_sample(panel, "1h")
    Z, hc, _ = within(d, dep)
    X = Z[["vpin_M4", *CONTROLS, *HOD]].to_numpy()
    e = np.asarray(sm.OLS(Z[dep].to_numpy(), X).fit().resid, dtype=float)
    gate["dk_formula_lags24_equals_dk_se_calendar"] = bool(
        np.array_equal(dk_se_calendar_lags(X, e, hc, DK_LAGS), dk_se_calendar(X, e, hc))
    )
    gate["passed"] = bool(
        all(gate["samples_equal_F3"].values())
        and all(v <= TOL_G for v in gate["F3_reproduced_max_abs_diff"].values())
        and worst_se <= TOL_G_SE
        and gate["dk_formula_lags24_equals_dk_se_calendar"]
        and not gate_tick["files_counts_not_summing_to_trades"]
        and gate_tick["f2_shares_equal_stored"]
        and gate_g5["f2_metrics_equal_stored"]
    )
    log("G gate", json.dumps(r5.clean(gate)))
    return res, gate


# ==================================================================================== choices, main
CHOICES = {
    "common": {
        "label": "all F results are later than supplement E (补充 F, written 2026-12-05T09:11:32Z "
        "before computing).",
        "data": "test period 2023-01-01..2026-08-31, nothing after 2026-08-31; main-sample days = "
        "dates of the pred2_5min rows with set == 'main'.",
        "gates": "each part stops if its gate fails (gate values written, results not).",
    },
    "F1": {
        "source": "runs/orderflow/aggtrades_sample.json written by scripts/aggtrades_sample.py "
        "(coin and day draws, per coin-day statistics of aggtrades_check.check_one and bar "
        "statistics of aggtrades_sample.bar_stats; its own choices are stored there). Every "
        "statistic the spec lists is in the manifest, so nothing is recomputed except in the gate.",
        "statistics": "all numeric per coin-day statistics of the manifest: the spec's list "
        "(minutes on the aggTrades side = agg_minutes and on the kline side = "
        "kline_minutes_with_volume; "
        "share of minutes with identical volume and with identical taker-buy volume; median, 99th "
        "percentile and maximum of the minute |dy|; whole-day relative differences of volume and "
        "taker-buy volume; correlation of the minute volume difference with the next minute's) "
        "and the other A17 fields (common and one-sided minutes, maximum relative differences, "
        "trade-count comparisons); bar statistics at 5 minutes and 1 hour: maximum, 99th "
        "percentile and median of the bar |dy|, correlation, bar counts. Each coin-day uses its "
        "accepted "
        "attempt (no redraw happened).",
        "summary": "across the 60 coin-days: median, 5th and 95th percentiles (pandas "
        "Series.quantile, linear interpolation), minimum and maximum of the defined values; "
        "undefined values (correlation None when one side is constant) are excluded and counted "
        "(n_undefined). Signed statistics (daily relative differences, correlations) are "
        "summarized signed.",
        "terciles": "liquidity_tercile of runs/orderflow/bybit_sample.json (report5 B3 liquidity "
        "of the 260 test coins, report5.tertiles: equal-count groups, T1 least liquid); each "
        "coin-day gets its coin's tercile, so the group sizes follow the unstratified draw.",
        "expectation": "'daily relative difference 0 or close to 0': coin-days with the volume "
        "and the taker-buy volume difference exactly 0 and the maximum absolute values (no "
        "threshold for 'close to 0' is set); 'minute |dy| p99 below 0.01': coin-days with "
        "y_abs_diff_p99 < 0.01.",
        "gate": "60 coin-days with status ok; 60 distinct coins equal to the draw order; the "
        "candidate list equals orderflow.run.test_coins(); every coin in the tercile table; every "
        "day a main-sample day of its coin (pred2_5min, set == 'main') and not an A17 coin-day; "
        "the minute aggregate file exists; agg_minutes, kline minutes with volume and the two "
        "whole-day relative differences recomputed from data/aggtrades_check/um and "
        "orderflow.bars.load_minutes equal the manifest within 1e-12.",
    },
    "F2": {
        "sample": "runs/orderflow/bybit_sample.json written by scripts/bybit_trades.py (liquidity "
        "terciles, the 12 coins, replacements, three 9-day windows per coin, per-file sha256, "
        "bytes and side x tickDirection counts; its own choices are stored there).",
        "minutes": "Bybit: orderflow.bars.load_minutes(coin, pq_dir='data/bybit_minute'); "
        "Binance: orderflow.bars.load_minutes(coin); both restricted to the window's nine UTC "
        "days (day 1 00:00 to day 9 23:59), so the standardization windows and lags of both "
        "venues use only the window's minutes and bars.",
        "empty_minutes": "checked first: in all 36 windows the Binance klines have every minute "
        "and each zero-volume minute has open = high = low = close = previous close and zero "
        "taker-buy "
        "volume (gate). Bybit minutes without trades (no row) are therefore added on the full "
        "minute grid with volume = taker_buy_volume = 0 and open = high = low = close = the "
        "previous minute's close (carried through runs of empty minutes). The gate requires a "
        "Bybit trade in the first minute of every window, so every filled minute has a previous "
        "close inside the window (it holds for all 36). load_minutes reads only the kline columns "
        "(no trade count), and no estimator uses trade counts, so no trades column is filled.",
        "bars": "window_frames repeats orderflow.run.frames2 for 5min, 15min and 1h: "
        "minute_features on the window's minutes, then aggregate (bars without volume dropped, "
        "on both venues), minute_bvc and features (usable2); daily bars and intrabar windows are "
        "not built.",
        "evaluation_rows": "bars whose date (UTC day of the bar's open time) is one of the "
        "window's seven evaluation days and whose usable2 is true on both venues, intersected by "
        "open_time; the same rows for every estimator and both venues.",
        "estimators": "statements of orderflow.run.predict2 with the stored Binance parameters, "
        "no refitting: M0b_median = train2_log.json[rule]['median'] (median of y on the training "
        "rows, run.train2); M3_bvc_normal and M4_bvc_t = estimators.classic; M5_bvc_cal = "
        "apply_calibration(M4_bvc_t, load_models()[rule]['cal']); M10_bvc1m / M11_bvc1m_normal = "
        "bvc1m_t / bvc1m_n; M12_bvc1m_cal = apply_calibration(bvc1m_t, train2_log.json "
        "cal['M12_bvc1m_cal']); M6_gbm = clip(gbm_<rule>.predict(FEATURES), 0, 1); M15_gbm_bvc1m "
        "= clip(gbm15_<rule>.predict(run._x15), 0, 1). Predictions and y cast to float32 as "
        "predict2 stores them.",
        "metrics": "absolute errors in float64 from the float32 values; report2.metric_row per "
        "venue and bar size over the pooled evaluation rows (MAE; R2 = 1 - MSE / var(y), var "
        "with ddof 0; corr = rho; sd = s with ddof 0; bias, volume-weighted MAE, direction "
        "accuracy); MAE reduction = 1 - MAE / MAE(M0b_median); sd(y) with ddof 0; implied slope = "
        "rho sd(y) / s (as report2.scale); None for the constant.",
        "tests": "per bar size M10_bvc1m vs M0b_median and M12_bvc1m_cal vs M5_bvc_cal: "
        "evaluate.daily_differential of |a - y| - |b - y| (mean within coin-day, then across the "
        "coins of each date), evaluate.one_sided_less (selectivity.stats.newey_west_t with its "
        "default lag floor(4 (T / 100)^(2/9)) over the T sorted dates, normal p, one-sided, H1: "
        "a has the smaller error); evaluate.holm over the six Bybit p-values; the same six on the "
        "Binance side of the same rows with their own Holm adjustment (comparison only). The "
        "dates are those of 36 windows spread over 2023-2026, so the series is not a run of "
        "consecutive days; the Newey-West lags run over the sorted dates as in the main tests.",
        "expected_signs": "pooled MAE comparisons on each venue and bar size: M10 below M0b, M12 "
        "below M5, M4 above M0b (the spec states the last for 1-hour bars only; reported for "
        "all three).",
        "cross_venue": "Pearson correlation and mean absolute difference of the two venues' "
        "float32 true shares over the evaluation rows of each bar size.",
        "gate_vs_stored": "Binance side: rows with usable2 on the evaluation days that also exist "
        "(same open_time) in runs/orderflow/pred2_<rule>/<coin>.parquet; y must match exactly "
        "(float32); for the nine estimator columns the maximum absolute difference and the "
        "share of exactly equal values are reported, not gated (the window-only history can change "
        "the start of the rolling standardization). Row counts present on one side only are "
        "listed.",
        "tick_check": "from the manifest counts over all 27 day files per coin (warm-up days "
        "included): per coin-day, per coin and pooled share of side == Buy trades with "
        "PlusTick or ZeroPlusTick and of side == Sell trades with MinusTick or ZeroMinusTick "
        "(ratios of summed counts); gate: the per-coin shares equal the manifest's "
        "tick_check_by_coin.",
        "descriptive_additions_not_in_spec": "Bybit files dated 2024-04-22 or earlier contain no "
        "ZeroPlusTick trade and their Buy-side share is low while the Sell-side share is high; "
        "therefore (1) the tick shares are also given per coin and pooled for files dated before "
        "2024-04-23 and from 2024-04-23, and (2) as a check of the side field that does not "
        "depend on tickDirection, the cross-venue correlation and mean absolute difference of the "
        "true shares are given separately for evaluation days before and from 2024-04-23 (5-minute "
        "and 1-hour bars). Neither split is in the spec; both are descriptive.",
    },
    "F3": {
        "sample": "pred2_5min main rows; report4._a1_rows (>= 30 days, rows with a positive stored "
        "bucket size, >= 2,000 such bars); split equal-volume buckets of downstream.equal_buckets "
        "with the stored bucket column; 50-bucket rolling means (downstream.vpin_equal); coins "
        "with >= 100 rolling values: the 154 coins of Table vpin (gate: the index of "
        "vpin3_by_symbol.csv). Share series y, M4_bvc_t, M10_bvc1m, M3_bvc_normal; C-bar = the "
        "rolling mean of vc.",
        "bucket_end": "equal_buckets_end repeats the statements of downstream.equal_buckets and "
        "returns for each bucket the bar of its last piece; gate: table and rolling values equal "
        "downstream.equal_buckets / vpin_equal exactly (DataFrame.equals) for every coin, and the "
        "bar equals the first bar whose cumulative bucket units reach k + 1 (crossing_bar; the "
        "last bucket, which equal_buckets lets end up to 1e-12 beyond the final cumulative sum, in "
        "the last bar). End time of a bucket = open time of that bar + 5 minutes. A rolling "
        "value's end time = end time of its last (50th) bucket.",
        "hourly_value": "forecast origins h = every UTC hour 00:00..23:00 of the coin's "
        "main-sample days (dates of all main rows of the coin, before the bucket-size filter); "
        "value at h = the rolling value with the largest bucket index among those whose end time "
        "<= h (several rolling values can end in the same bar; the last is taken); missing if "
        "none, or if its end time < h - 24 hours (end time exactly h - 24 h is kept). The same "
        "rolling row gives all four VPIN series and C-bar, so they are missing together.",
        "realized_volatility": "orderflow.bars.aggregate(orderflow.bars.load_minutes(coin) from "
        "2023-01-01 00:00, '5min') (all 5-minute bars of the test period, not only the pred2 "
        "rows); r = log(close / open) of each 5-minute bar (as r in orderflow.bars.features); log "
        "RV = 0.5 log sum r^2 (natural log). aggregate drops bars without volume, so '12 bars "
        "present with positive volume' = 12 bars in the hour. A window whose sum of r^2 is 0 has "
        "no log RV and is dropped (counts in attrition). Gate: every pred2 bar used for the "
        "buckets is a 5-minute kline bar with the same volume.",
        "dependent": "1h (primary): [h, h + 1), 12 bars, the hour on a main-sample day of the "
        "coin; 6h (secondary): [h, h + 6), 72 bars, every one of the six hours on a main-sample "
        "day. Windows reaching past 2026-08-31 23:59 are incomplete and dropped.",
        "controls": "current hour = [h - 1, h) (12 bars); trailing 24 hours = [h - 24, h) (288 "
        "bars, including the current hour); log relative volume = log(base-asset volume of [h - "
        "1, h) / (volume of [h - 24, h) / 24)). Completeness required as for the dependent "
        "variable; the main-sample-day condition is applied to the dependent variable only (as "
        "worded); one-minute klines before 2023-01-01 are not used, so origins in the first 24 "
        "hours of 2023 have no controls.",
        "fixed_effects": "within transformation on each horizon's estimation sample (rows with "
        "the dependent variable, the three controls, the four VPIN series and C-bar all defined; "
        "the same rows for every regression of the horizon): dependent variable, controls and the "
        "23 dummies for the UTC hour of day of h (hour 0 omitted) demeaned within coin; VPIN "
        "series and C-bar standardized within coin on the same rows (minus coin mean, divided by "
        "the coin standard deviation, ddof = 1), so their coefficients are per within-coin "
        "standard deviation; no constant (equivalent to coin dummies).",
        "driscoll_kraay": "statsmodels 0.14.5: sm.OLS(y, X).fit(cov_type='hac-groupsum', "
        "cov_kwds={'time': hour_code, 'maxlags': 24}). statsmodels requires 'time' as integer "
        "codes of equally spaced periods (S_hac_groupsum sums x_it e_it with np.bincount over the "
        "codes, then applies the Bartlett HAC over consecutive codes); hour_code = whole hours "
        "since the first hour of the estimation sample, so hours without observations give zero "
        "sums and the 24-lag window is in calendar hours (codes < 2 N, so statsmodels does not "
        "re-factorize them). Defaults kept: Bartlett kernel (weights 1 - l / 25, l = 0..24), "
        "use_correction='cluster' (factor G / (G - 1) * (N - 1) / (N - K), G = distinct hours, K "
        "= regressors including the 23 dummies, the absorbed coin means not counted), "
        "use_t=False: t-statistics with two-sided p-values from the standard normal. Checks (gate, "
        "1e-8): coefficients (difference in standard errors) and R2 equal "
        "report5.driscoll_kraay on the same data; the standard errors equal dk_se_calendar (the "
        "report5 formula over calendar hour codes, zero sums for hours without observations, "
        "times the 'cluster' factor). report5.driscoll_kraay itself is not used for the standard "
        "errors because it treats the sorted distinct hours as consecutive; the number of hours "
        "without observations inside each sample's span is listed in the gate.",
        "r2_within": "statsmodels rsquared of the regression on the within-transformed data "
        "without constant = 1 - SSR / sum of squared demeaned dependent variable (the hour dummies "
        "count towards it).",
        "judgement": "pre-registered rule applied to each BVC version (M4 primary, M10, M3) and "
        "horizon: the R3 coefficient of the BVC-VPIN has the sign of its R1 coefficient and "
        "two-sided p < 0.05; proportional change = (coef R3 - coef R1) / coef R1. R4 and R5 "
        "contain no BVC-VPIN and are run once (listed under M4_bvc_t).",
        "correlations": "pooled Pearson correlations over the estimation sample of the "
        "within-transformed regressors (standardized VPIN series and C-bar, demeaned controls).",
    },
    "G": {
        "label": "addendum G (补充 G, written 2026-12-05T11:00:30Z before these computations, "
        "after referee report 9, whose read-only scratch scripts had computed most of these "
        "quantities); "
        "every G result is not specified in advance, has no expectation and no decision rule. G "
        "changes neither the F1-F3 code nor the F1, F2 and F3 entries of report9.json.",
        "panel": "G1, G2 and G4 rebuild the F3 hourly panel with the F3 functions (report3.load, "
        "report4._a1_rows, _f3_coin) and use the F3 estimation sample of each horizon and the F3 "
        "within transformation (function within: VPIN series and C-bar standardized within coin, "
        "dependent variable, controls and hour-of-day dummies demeaned within coin). Gate: the "
        "samples have the F3 numbers of rows, coins and hours.",
        "regression": "g_fit = dk_regression with two parameters: the Driscoll-Kraay lags "
        "(statsmodels 'hac-groupsum' maxlags; 24 unless stated) and whether the three controls "
        "enter; the 23 hour-of-day dummies always enter, no constant, normal two-sided p. Gate: "
        "with controls and 24 lags, g_fit reproduces every coefficient, standard error, t, "
        "p-value and within R2 of the 22 F3 regressions in report9.json within 1e-10; every G "
        "standard error equals dk_se_calendar_lags (dk_se_calendar with the lags as a parameter, "
        "identical to it at 24 lags) within a relative 1e-8.",
        "G1": "without the three controls (current-hour and 24-hour log RV, log relative volume), "
        "hour-of-day dummies and coin fixed effects kept, on the F3 rows: R1-R5 with VPIN_M4, "
        "R1-R3 with VPIN_M10 and VPIN_M3, and C-bar alone; R0 = the three controls and the dummies "
        "only. r2_gain_over_R0 = within R2 of each F3 regression (with controls) minus that of R0.",
        "G2": "with controls, both horizons, Driscoll-Kraay lags 48, 168 and 336 hours: R1 and R3 "
        "of each BVC version and R4; coefficients do not depend on the lags. "
        "R3_bvc_p_below_0.05 is descriptive and does not change the F3 judgement (24 lags).",
        "G3": "counts of side x tickDirection per Bybit day file stored in bybit_sample.json (no "
        "download, no minute data); periods by file date before / from 2024-04-23 (the split of "
        "the F2 descriptive addition) and all; zero ticks = ZeroPlusTick + ZeroMinusTick; trades "
        "at a price change = PlusTick + MinusTick; shares are ratios of summed counts; per coin "
        "only the two price-change shares. Gate: the counts of every file sum to its buy_trades "
        "and sell_trades, and the F2 check shares recomputed from them equal report9.json F2.",
        "G4": "1-hour horizon only; the F3 estimation sample split by forecast origin h before / "
        "from 2024-11-01 00:00 (referee's split, about the calendar midpoint of 2023-01-01.."
        "2026-08-31); each half is a separate estimation sample: coins with fewer than 2 rows or a "
        "zero within-coin standard deviation of a standardized series in the half are dropped "
        "(listed), then the within transformation and the hour codes are recomputed on the half; "
        "R1 and R3 of each BVC version and R4, with controls, 24 lags.",
        "G5": "the F2 evaluation rows rebuilt with _f2_coin and f2_models (gate: f2_metrics of "
        "both venues and all bar sizes equal report9.json F2 metrics exactly); f2_metrics of the "
        "Bybit rows by evaluation date before / from 2024-04-23; no tests.",
    },
}

PARTS: dict[str, tuple[Callable[[], tuple[dict[str, Any], dict[str, Any]]], str]] = {
    "F1": (f1_aggtrades_summary, "F1"),
    "F2": (f2_bybit, "F2"),
    "F3": (f3_vpin_regressions, "F3"),
    "G": (g_after_review, "G"),
}


def main(parts: list[str]) -> None:
    unknown = [p for p in parts if p not in PARTS]
    if unknown:
        sys.exit(f"report9: no such part {unknown}; implemented: {list(PARTS)}")
    t_start = time.time()
    res: dict[str, Any] = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    res["spec"] = SPEC
    res.setdefault("choices", {})["common"] = CHOICES["common"]
    res.setdefault("gates", {})
    res.setdefault("runtime_seconds", {})
    log("report9 start", parts)
    for part in PARTS:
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
    log("report9 done", parts, f"{time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1:] or list(PARTS))
