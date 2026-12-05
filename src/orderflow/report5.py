"""Analysis addendum B (JFM long version; added after the analysis plan). Spec: ANALYSIS_ADDENDUM.md

B0 descriptive statistics, B1 aggregation elasticity of the dispersion of true and estimated
shares, B2 coin-day panel regressions of the loss differentials on moderators (coin fixed effects,
Driscoll-Kraay standard errors), B3 heterogeneity of the main comparisons by coin groups, years,
training coins and funding times. Every result here was added after the analysis plan and must be
labelled so in the paper.

Reads the existing per-bar predictions (runs/orderflow/pred2_*), the local USD-M one-minute klines
(data/minute_um/parquet, with ``count`` and ``quote_volume``), the local spot one-minute klines
(data/minute_spot/parquet) and the rank table data/broad_universe/volume_ranks.csv; trains
nothing, downloads nothing, uses no data after 2026-08-31.  Before any result a sanity gate
recomputes the pooled MAE of M10_bvc1m and M0b_median (5-minute and hourly test bars) and compares
it with runs/orderflow/report2.json; if they differ in the first four significant digits it writes
runs/orderflow/report5_gate_failed.txt and stops.

Writes (merging) runs/orderflow/report5.json and appends to runs/orderflow/report5.log.
Usage: python -m orderflow.report5 [B0 B1 B2 B3]      (default: all four)"""

from __future__ import annotations

import glob
import json
import math
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats as sps

from orderflow import bars as ob
from orderflow import evaluate as ev
from orderflow.run import DEV, OUT, TRAIN
from selectivity.stats import newey_west_t

SPEC = "docs/plans/ANALYSIS_ADDENDUM.md"
REPO = ob.ROOT
SPOT_PQ_DIR = str(Path(REPO, "data", "minute_spot", "parquet"))  # str like ob.PQ_DIR
RANKS_PATH = Path(REPO, "data", "broad_universe", "volume_ranks.csv")
SPOT_COINS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT"]  # = report3.EASLEY_COINS
SPOT_START, SPOT_END = "2021-01-01", "2023-07-31 23:59"  # = FRL appendix / report4.A19
RESULT = Path(OUT, "report5.json")
LOG = Path(OUT, "report5.log")
GATE_FAIL = Path(OUT, "report5_gate_failed.txt")

NW_LAGS = 7  # the paper: Newey-West with seven lags
RULES2 = ("5min", "1h")
EST6 = ["M0b_median", "M4_bvc_t", "M5_bvc_cal", "M10_bvc1m", "M12_bvc1m_cal", "M15_gbm_bvc1m"]
COMPS = {
    "C-a": ("M4_bvc_t", "M0b_median"),
    "C-b": ("M10_bvc1m", "M0b_median"),
    "C-c": ("M12_bvc1m_cal", "M5_bvc_cal"),
    "C-d": ("M15_gbm_bvc1m", "M12_bvc1m_cal"),
}
B1_SERIES = ["y", "M4_bvc_t", "M10_bvc1m", "M12_bvc1m_cal", "M15_gbm_bvc1m"]
B1_GROUPS, B1_MIN_CELL = 20, 30
MIN_BARS_DAY = {"5min": 50, "1h": 12}
XVARS = ["x1", "x2", "x3", "x4", "x5"]
FUNDING_TOD = (
    23 * 60 + 55,
    0,
    7 * 60 + 55,
    8 * 60,
    15 * 60 + 55,
    16 * 60,
)  # minutes after midnight UTC
EXT_COLS = ["open_time", "open", "close", "volume", "quote_volume", "taker_buy_volume", "count"]
LAST_MINUTE = ob.LAST_DAY + pd.Timedelta(hours=23, minutes=59)

CHOICES = {
    "common": {
        "sample": 'test coins = rows of runs/orderflow/pred2_<scale>/ with set == "main" (predict2 '
        "already kept only universe days; the gate also checks every main coin-day against "
        'selectivity.data.load_membership); training coins = set == "dev".',
        "nw_lags": "Newey-West / Driscoll-Kraay with 7 Bartlett lags everywhere "
        "(selectivity.stats.newey_west_t called with lags=7; its default floor(4 (T/100)^(2/9)) "
        "also gives 7 for the 1,339 full-sample days but fewer for one-year subsamples).",
        "p_values": "normal reference distribution for all t statistics (as "
        "selectivity.stats.newey_west_t).",
        "errors": "absolute errors computed in float64 from the stored float32 predictions.",
        "gate": "pooled MAE of M10_bvc1m and M0b_median over all pred2 main rows (the "
        'report2.metrics sample) at 5min and 1h must equal report2.json metrics[rule][m]["mae"] '
        "after formatting both with %.4g, and the row count must equal report2 n_rows; the share "
        "of main coin-days in load_membership is recorded only.",
        "bar_trades_volume": "n (trades per bar) and quote volume per bar = sums of the one-minute "
        "count and quote_volume over the minutes of the bar, aggregated exactly like "
        "orderflow.bars.aggregate (UTC bins); the bar volume and y recomputed this way are checked "
        "against pred2.",
    }
}


# ------------------------------------------------------------------------------------ logging, json
def log(*args: object) -> None:
    msg = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + " ".join(str(a) for a in args)
    print(msg, flush=True)
    with LOG.open("a") as fh:
        fh.write(msg + "\n")


def clean(o: Any) -> Any:
    """JSON-safe copy: numpy scalars to python, NaN/inf to None."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(o) else None
    return o


# --------------------------------------------------------------------------------------- statistics
def _demean(a: npt.ArrayLike, codes: npt.NDArray[np.intp]) -> npt.NDArray[np.float64]:
    """Subtract the mean of each group (codes = 0..G-1) from a 1-d or 2-d array."""
    a = np.asarray(a, dtype=float)
    G = int(codes.max()) + 1
    cnt = np.bincount(codes, minlength=G).astype(float)
    if a.ndim == 1:
        return a - (np.bincount(codes, weights=a, minlength=G) / cnt)[codes]
    out = np.empty_like(a)
    for k in range(a.shape[1]):
        out[:, k] = a[:, k] - (np.bincount(codes, weights=a[:, k], minlength=G) / cnt)[codes]
    return out


def driscoll_kraay(
    y: npt.ArrayLike,
    X: npt.ArrayLike,
    time_index: npt.ArrayLike,
    entity: npt.ArrayLike | None = None,
    lags: int = NW_LAGS,
) -> dict[str, Any]:
    """OLS of y on X with Driscoll-Kraay (1998) standard errors.

    With ``entity`` the regression has entity fixed effects: y and X are demeaned within entity
    (X must then not contain a constant).  Residuals e_it; h_t = sum_i x_it e_it per period
    (periods = sorted unique values of ``time_index``);
    S = sum_t h_t h_t' + sum_{l=1..lags} (1 - l/(lags+1)) sum_t (h_t h_{t-l}' + h_{t-l} h_t');
    V = (X'X)^{-1} S (X'X)^{-1}.  No small-sample factor."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float).reshape(len(y), -1)
    if entity is not None:
        codes = pd.factorize(np.asarray(entity))[0]
        y, X = _demean(y, codes), _demean(X, codes)
    tcodes, periods = pd.factorize(np.asarray(time_index), sort=True)
    T, K = len(periods), X.shape[1]
    XtXi = np.linalg.inv(X.T @ X)
    beta = XtXi @ (X.T @ y)
    e = y - X @ beta
    H = np.column_stack([np.bincount(tcodes, weights=X[:, k] * e, minlength=T) for k in range(K)])
    S = H.T @ H
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        G = H[lag:].T @ H[:-lag]
        S += w * (G + G.T)
    V = XtXi @ S @ XtXi
    se = np.sqrt(np.diag(V))
    tss = float(((y - y.mean()) ** 2).sum()) if entity is None else float((y**2).sum())
    return {
        "beta": beta,
        "se": se,
        "t": beta / se,
        "cov": V,
        "resid": e,
        "n": len(y),
        "periods": int(T),
        "r2": 1.0 - float(e @ e) / tss,
    }


def white_ols(y: npt.ArrayLike, X: npt.ArrayLike) -> dict[str, Any]:
    """OLS with White (HC0) standard errors (used only in the tests as a reference)."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float).reshape(len(y), -1)
    XtXi = np.linalg.inv(X.T @ X)
    beta = XtXi @ (X.T @ y)
    e = y - X @ beta
    V = XtXi @ ((X * e[:, None] ** 2).T @ X) @ XtXi
    return {"beta": beta, "se": np.sqrt(np.diag(V))}


def fe_ols_cluster(
    y: npt.NDArray[Any], X: npt.NDArray[Any], cluster: npt.ArrayLike
) -> dict[str, Any]:
    """OLS with fixed effects for ``cluster`` (within-demeaned) and standard errors clustered by the
    same unit, multiplied by G/(G-1).  Clusters with a single observation carry no within variation
    and are dropped."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float).reshape(len(y), -1)
    cl = np.asarray(cluster)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X, cl = y[ok], X[ok], cl[ok]
    codes = pd.factorize(cl)[0]
    keep = np.bincount(codes)[codes] >= 2
    y, X, codes = y[keep], X[keep], pd.factorize(codes[keep])[0]
    G, K = int(codes.max()) + 1, X.shape[1]
    yd, Xd = _demean(y, codes), _demean(X, codes)
    XtXi = np.linalg.inv(Xd.T @ Xd)
    beta = XtXi @ (Xd.T @ yd)
    e = yd - Xd @ beta
    U = np.column_stack([np.bincount(codes, weights=Xd[:, k] * e, minlength=G) for k in range(K)])
    V = XtXi @ (U.T @ U) @ XtXi * G / (G - 1.0)
    se = np.sqrt(np.diag(V))
    return {"beta": beta, "se": se, "t": beta / se, "n": len(y), "clusters": G}


def nw(series: pd.Series, lags: int = NW_LAGS) -> dict[str, Any]:
    """Newey-West t (selectivity.stats.newey_west_t, 7 lags) of the mean of a daily series;
    one-sided p for mean < 0."""
    t, p_two = newey_west_t(series, lags=lags)
    p = p_two / 2.0 if t < 0 else 1.0 - p_two / 2.0
    return {
        "mean": float(series.mean()),
        "t": float(t),
        "p_two_sided": float(p_two),
        "p_one_sided_less": float(p),
        "days": int(series.notna().sum()),
    }


def p_one_sided(t: float, direction: str) -> float:
    return float(sps.norm.sf(t)) if direction == "greater" else float(sps.norm.cdf(t))


def p_two_sided(t: float) -> float:
    return float(2.0 * sps.norm.sf(abs(t)))


# ------------------------------------------------------------------------------------ B1 elasticity
def elasticity_cells(
    size: npt.ArrayLike,
    coin: npt.ArrayLike,
    values: Mapping[str, npt.ArrayLike],
    groups: int = B1_GROUPS,
    min_cell: int = B1_MIN_CELL,
) -> pd.DataFrame:
    """Within each coin, sort bars by ``size`` into ``groups`` equal-frequency groups (ties broken
    by row order); per (coin, group) cell: number of bars, mean of log(size) and the standard
    deviation (ddof=1) of each series in ``values``.  Cells with fewer than ``min_cell`` bars are
    dropped."""
    size = np.asarray(size, dtype=float)
    codes = pd.factorize(np.asarray(coin))[0]
    rank = pd.Series(size).groupby(codes).rank(method="first").to_numpy()
    cnt = np.bincount(codes)[codes]
    grp = np.floor((rank - 1.0) * groups / cnt).astype(np.int64)
    df = pd.DataFrame(
        {"cell": codes.astype(np.int64) * groups + grp, "coin": codes, "logsize": np.log(size)}
    )
    for k, v in values.items():
        df[k] = np.asarray(v, dtype=float)
    # dict[str, Any]: pandas-stubs do not model named aggregation passed through ** unpacking
    agg: dict[str, Any] = {
        "coin": ("coin", "first"),
        "n": ("coin", "size"),
        "logsize": ("logsize", "mean"),
    }
    agg.update({f"sd_{k}": (k, "std") for k in values})
    cells = df.groupby("cell").agg(**agg)
    return cells[cells["n"] >= min_cell]


def elasticity(
    size: npt.ArrayLike,
    coin: npt.ArrayLike,
    values: Mapping[str, npt.ArrayLike],
    groups: int = B1_GROUPS,
    min_cell: int = B1_MIN_CELL,
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """B1: slope gamma of log sd on the cell mean of log size with coin fixed effects,
    coin-clustered SE. Returns ({series: fit dict}, cells)."""
    cells = elasticity_cells(size, coin, values, groups, min_cell)
    fits: dict[str, dict[str, Any]] = {}
    for k in values:
        sd = cells[f"sd_{k}"].to_numpy()
        ly = np.where(sd > 0, np.log(np.where(sd > 0, sd, 1.0)), np.nan)
        f = fe_ols_cluster(ly, cells["logsize"].to_numpy(), cells["coin"].to_numpy())
        g, s = float(f["beta"][0]), float(f["se"][0])
        fits[k] = {
            "gamma": g,
            "se": s,
            "t": g / s,
            "ci95": [g - 1.959964 * s, g + 1.959964 * s],
            "n_cells": f["n"],
            "n_coins": f["clusters"],
            "n_cells_sd_zero": int((sd <= 0).sum()),
        }
    return fits, cells


# -------------------------------------------------------------------------------------- data access
def pred_path(rule: str, symbol: str) -> str:
    return str(Path(OUT, f"pred2_{rule}", f"{symbol}.parquet"))


def coin_lists() -> tuple[list[str], list[str]]:
    # glob.glob kept: unlike Path.glob it skips dotfiles (e.g. macOS "._*.parquet" metadata files)
    files = sorted(glob.glob(os.path.join(OUT, "pred2_5min", "*.parquet")))  # noqa: PTH118, PTH207
    coins = [Path(f).name[: -len(".parquet")] for f in files]
    return [c for c in coins if c not in DEV], [c for c in coins if c in DEV]


def minutes_ext(
    symbol: str, pq_dir: str = ob.PQ_DIR, first_month: str | None = None
) -> pd.DataFrame:
    """One-minute klines with count and quote_volume, loaded like orderflow.bars.load_minutes."""
    # glob.glob kept: unlike Path.glob it skips dotfiles (e.g. macOS "._*.parquet" metadata files)
    files = sorted(glob.glob(os.path.join(pq_dir, symbol, "*.parquet")))  # noqa: PTH118, PTH207
    if first_month:
        files = [f for f in files if Path(f).name[:7] >= first_month]
    m = pd.concat([pd.read_parquet(f, columns=EXT_COLS) for f in files])
    m = m.drop_duplicates("open_time").set_index("open_time").sort_index()
    idx = cast(pd.DatetimeIndex, m.index)
    if idx.tz is not None:
        m.index = idx.tz_localize(None)
    return m.loc[:LAST_MINUTE].astype(float)


def bar_extras(m: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Trades, quote volume and close == open per bar, with the bins and drops of
    orderflow.bars.aggregate."""
    b = m.resample(rule).agg(
        {
            "open": "first",
            "close": "last",
            "volume": "sum",
            "taker_buy_volume": "sum",
            "count": "sum",
            "quote_volume": "sum",
        }
    )
    b = b.dropna(subset=["open", "close"])
    b = b[b["volume"] > 0]
    nan_count = m["count"].isna().astype(float).resample(rule).sum().reindex(b.index)
    return pd.DataFrame(
        {
            "n": b["count"],
            "qv": b["quote_volume"],
            "eq": (b["close"] == b["open"]),
            "vol_chk": b["volume"],
            "y_chk": (b["taker_buy_volume"] / b["volume"]).clip(0.0, 1.0),
            "nan_count_minutes": nan_count,
        },
        index=b.index,
    )


def daily_table(m: pd.DataFrame) -> pd.DataFrame:
    """Coin-day moderators from the one-minute klines of each UTC day (B2, B3)."""
    day = cast(pd.DatetimeIndex, m.index).floor("D")
    lr = np.log(m["close"]).diff()
    gap = m.index.to_series().diff()
    # no return across months missing from the archive
    lr[(gap > pd.Timedelta(days=1)).to_numpy()] = np.nan
    act = m["volume"] > 0
    d = (
        pd.DataFrame(
            {
                "qv": m["quote_volume"],
                "cnt": m["count"],
                "r2": lr**2,
                "eq": ((m["close"] == m["open"]) & act).astype(float),
                "act": act.astype(float),
            },
            index=m.index,
        )
        .groupby(day)
        .sum()
    )
    s = d["qv"].reindex(pd.date_range(d.index.min(), d.index.max(), freq="D"))
    s = s.where(s > 0)
    prev = s.rolling(30, min_periods=15).mean().shift(1).reindex(d.index)
    prev_n = s.notna().astype(float).rolling(30, min_periods=1).sum().shift(1).reindex(d.index)
    out = pd.DataFrame(index=d.index)
    out["qv_day"] = d["qv"]
    out["rv_day"] = np.sqrt(d["r2"])
    out["x2"] = np.log(out["rv_day"])
    out["x3"] = np.log(d["qv"] / d["cnt"])
    out["x4"] = d["eq"] / d["act"]
    out["x5"] = np.log(d["qv"] / prev)
    out["prev30_nonempty_days"] = prev_n
    return out.replace([np.inf, -np.inf], np.nan)


def collect(rules: list[str], with_dev: bool = True) -> dict[str, Any]:
    """One pass over the coins: enriched test-coin bars per scale, the coin-day table and the
    training-coin bars."""
    main_coins, dev_coins = coin_lists()
    base = ["date", "symbol", "y", "volume", "z"]
    frames: dict[str, list[pd.DataFrame]] = {r: [] for r in rules}
    daily = []
    chk = {
        r: {
            "max_rel_volume_diff": 0.0,
            "max_abs_y_diff": 0.0,
            "bars_missing_extras": 0,
            "bars_with_missing_count_minute": 0,
        }
        for r in rules
    }
    t0 = time.time()
    for k, c in enumerate(main_coins):
        m = minutes_ext(c, first_month="2022-12")
        dt = daily_table(m)
        dt["symbol"] = c
        daily.append(dt.loc["2023-01-01":].reset_index(names="date"))
        for r in rules:
            cols = base + (EST6 if r in RULES2 else []) + ["set"]
            p = pd.read_parquet(pred_path(r, c), columns=cols)
            p = p[p["set"] == "main"].drop(columns="set")
            x = bar_extras(m, r).reindex(p.index)
            ck = chk[r]
            ck["bars_missing_extras"] += int(x["n"].isna().sum())
            ck["bars_with_missing_count_minute"] += int((x["nan_count_minutes"] > 0).sum())
            ck["max_rel_volume_diff"] = max(
                ck["max_rel_volume_diff"],
                float(np.nanmax(np.abs(x["vol_chk"].to_numpy() / p["volume"].to_numpy() - 1))),
            )
            ck["max_abs_y_diff"] = max(
                ck["max_abs_y_diff"],
                float(np.nanmax(np.abs(x["y_chk"].to_numpy() - p["y"].to_numpy(float)))),
            )
            f = pd.DataFrame(
                {
                    "open_time": p.index,
                    "date": p["date"].to_numpy(),
                    "symbol": c,
                    "y": p["y"].to_numpy(np.float32),
                    "z": p["z"].to_numpy(np.float32),
                    "volume": p["volume"].to_numpy(np.float64),
                    "n": x["n"].to_numpy(np.float64),
                    "qv": x["qv"].to_numpy(np.float64),
                    "eq": x["eq"].to_numpy(bool),
                }
            )
            for e in EST6 if r in RULES2 else []:
                f[e] = p[e].to_numpy(np.float32)
            frames[r].append(f)
        if k % 20 == 0:
            log("collect", k, c, f"{time.time() - t0:.0f}s")
    out: dict[str, Any] = {"main": {}, "checks": chk}
    for r in rules:
        g = pd.concat(frames[r], ignore_index=True)
        g["symbol"] = g["symbol"].astype("category")
        out["main"][r] = g
    out["daily"] = pd.concat(daily, ignore_index=True).set_index(["symbol", "date"])
    if with_dev:
        out["dev"] = {}
        for r in RULES2:
            parts = []
            for c in dev_coins:
                p = pd.read_parquet(pred_path(r, c), columns=["date", "symbol", "y", "set", *EST6])
                parts.append(p[p["set"] == "dev"].drop(columns="set").reset_index())
            g = pd.concat(parts, ignore_index=True)
            g["symbol"] = g["symbol"].astype("category")
            out["dev"][r] = g
    log("collect done", {r: len(out["main"][r]) for r in rules}, f"{time.time() - t0:.0f}s", chk)
    return out


# --------------------------------------------------------------------------------------------- gate
def gate() -> dict[str, Any]:
    from selectivity.data import load_membership

    r2 = json.loads(Path(OUT, "report2.json").read_text())
    stacked = load_membership().stack()
    res: dict[str, Any] = {}
    ok = True
    for rule in RULES2:
        # glob.glob kept: unlike Path.glob it skips dotfiles (e.g. macOS "._*.parquet" files)
        files = sorted(glob.glob(os.path.join(OUT, f"pred2_{rule}", "*.parquet")))  # noqa: PTH118, PTH207
        g = pd.concat(
            [
                pd.read_parquet(
                    f, columns=["date", "symbol", "set", "y", "M10_bvc1m", "M0b_median"]
                )
                for f in files
            ]
        )
        g = g[g["set"] == "main"]
        cd = g[["date", "symbol"]].drop_duplicates()
        inu = stacked.reindex(
            pd.MultiIndex.from_arrays([pd.to_datetime(cd["date"]), cd["symbol"]])
        ).fillna(False)
        o: dict[str, Any] = {
            "n_rows": len(g),
            "n_rows_report2": int(r2["metrics"][rule]["n_rows"]),
            "share_coin_days_in_universe": float(np.asarray(inu, dtype=bool).mean()),
        }
        ok &= o["n_rows"] == o["n_rows_report2"]
        for m in ("M10_bvc1m", "M0b_median"):
            mae = float(np.abs(g[m].to_numpy(float) - g["y"].to_numpy(float)).mean())
            ref = float(r2["metrics"][rule][m]["mae"])
            match = f"{mae:.4g}" == f"{ref:.4g}"
            o[m] = {
                "mae_recomputed": mae,
                "mae_report2": ref,
                "rel_diff": abs(mae - ref) / abs(ref),
                "match_4sig": match,
            }
            ok &= match
        res[rule] = o
    res["passed"] = bool(ok)
    return res


# ----------------------------------------------------------------------------------------------- B0
def describe(
    y: npt.ArrayLike,
    z: pd.Series,
    n: pd.Series,
    qv: pd.Series,
    eq: pd.Series,
    n_coins: int,
) -> dict[str, Any]:
    y = np.asarray(y, dtype=float)
    return {
        "n_coins": int(n_coins),
        "n_bars": len(y),
        "y_mean": float(y.mean()),
        "y_median": float(np.median(y)),
        "y_sd": float(y.std(ddof=1)),
        "y_q05": float(np.quantile(y, 0.05)),
        "y_q95": float(np.quantile(y, 0.95)),
        "median_trades_per_bar": float(np.median(n)),
        "median_quote_volume_per_bar_usdt": float(np.median(qv)),
        "share_close_eq_open": float(np.mean(eq)),
        "median_abs_z": float(np.median(np.abs(z))),
    }


def _side_sample(
    symbol: str, pq_dir: str, start: str | None, end: str | None
) -> dict[str, pd.DataFrame]:
    """Bars of a training coin (training period) or a spot pair with the evaluation rows of the
    test coins (orderflow.bars.features + minute_bvc, usable2), plus trades, quote volume and
    close == open."""
    m = ob.load_minutes(symbol, pq_dir)
    mx = minutes_ext(symbol, pq_dir)
    if start is not None:
        m, mx = m.loc[start:end], mx.loc[start:end]
    mf = ob.minute_features(m)
    out: dict[str, pd.DataFrame] = {}
    for rule in ob.RULES:
        bars = ob.aggregate(m, rule)
        f = ob.features(bars, rule, ob.minute_bvc(mf, rule))
        sel = f["usable2"]
        if start is None:
            sel &= (f["date"] >= TRAIN[0]) & (f["date"] <= TRAIN[1])
        g = f[sel]
        x = bar_extras(mx, rule).reindex(g.index)
        out[rule] = pd.DataFrame(
            {
                "y": g["y"],
                "z": g["z"],
                "n": x["n"],
                "qv": x["qv"],
                "eq": (bars["close"] == bars["open"]).reindex(g.index),
            }
        )
    return out


def b0(data: dict[str, Any]) -> dict[str, Any]:
    t2 = json.loads(Path(OUT, "train2_log.json").read_text())
    r4 = json.loads(Path(OUT, "report4.json").read_text())
    res: dict[str, Any] = {
        "test_coins_test_period": {},
        "training_coins_training_period": {},
        "spot_five_coins": {},
        "checks": {},
    }
    for rule in ob.RULES:
        g = data["main"][rule]
        res["test_coins_test_period"][rule] = describe(
            g["y"], g["z"], g["n"], g["qv"], g["eq"], g["symbol"].nunique()
        )
    for name, coins, pq, start, end, ref in (
        (
            "training_coins_training_period",
            DEV,
            ob.PQ_DIR,
            None,
            None,
            {r: t2[r]["n_train"] for r in ob.RULES},
        ),
        (
            "spot_five_coins",
            SPOT_COINS,
            SPOT_PQ_DIR,
            SPOT_START,
            SPOT_END,
            {r: r4["A19_spot_accuracy"][r]["n_bars"] for r in ob.RULES},
        ),
    ):
        parts: dict[str, list[pd.DataFrame]] = {r: [] for r in ob.RULES}
        for c in coins:
            for r, f in _side_sample(c, pq, start, end).items():
                parts[r].append(f)
            log("B0", name, c)
        for r in ob.RULES:
            f = pd.concat(parts[r])
            res[name][r] = describe(f["y"], f["z"], f["n"], f["qv"], f["eq"], len(coins))
            res["checks"][f"{name}_{r}"] = {
                "n_bars": len(f),
                "n_bars_reference": int(ref[r]),
                "bars_missing_trades": int(f["n"].isna().sum()),
            }
        log("B0", name, {r: res[name][r]["n_bars"] for r in ob.RULES})
    return res


B0_CHOICES = {
    "training_coins_training_period": "ten training coins, 2021-03-01..2022-12-31, rows usable2 of "
    "orderflow.bars.features with minute_bvc (the rows train2 fitted on; n_bars "
    "checked against train2_log.json n_train).",
    "spot_five_coins": "BTC/ETH/SOL/XRP/ADA spot, 2021-01-01..2023-07-31, the rows of report4.A19 "
    "(usable2; n_bars checked against report4.json A19 n_bars).",
    "abs_z": "test coins: the stored z of pred2 (clipped at +-5); training and spot: the unclipped "
    "z of orderflow.bars.features. The clip does not change the median of |z|.",
    "y_sd": "ddof=1; quantiles by numpy linear interpolation.",
    "close_eq_open": "bar-level close == open with the bar open/close of orderflow.bars.aggregate.",
}


# ----------------------------------------------------------------------------------------------- B1
def b1(data: dict[str, Any]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    tests: dict[str, dict[str, Any]] = {}
    for rule in RULES2:
        g = data["main"][rule]
        coin = g["symbol"].cat.codes.to_numpy()
        vals = {k: g[k].to_numpy(float) for k in B1_SERIES}
        fits, cells = elasticity(g["n"].to_numpy(float), coin, vals)
        # gamma_M4 - gamma_y: same cells and regressor, so it is the slope of log sd_M4 - log sd_y
        dly = np.log(cells["sd_M4_bvc_t"].to_numpy()) - np.log(cells["sd_y"].to_numpy())
        fd = fe_ols_cluster(dly, cells["logsize"].to_numpy(), cells["coin"].to_numpy())
        diff = {
            "diff": float(fd["beta"][0]),
            "se": float(fd["se"][0]),
            "t": float(fd["t"][0]),
            "n_cells": fd["n"],
            "n_coins": fd["clusters"],
        }
        rv = g["volume"] / g.groupby("symbol", observed=True)["volume"].transform("median")
        fits_rv, cells_rv = elasticity(rv.to_numpy(float), coin, vals)
        res[rule] = {
            "n_bars": len(g),
            "n_coins": int(g["symbol"].nunique()),
            "by_trades": {
                "n_cells": len(cells),
                "n_bars_in_cells": int(cells["n"].sum()),
                "n_coins_with_cells": int(cells["coin"].nunique()),
                "mean_log_n_range": [float(cells["logsize"].min()), float(cells["logsize"].max())],
                "gamma": fits,
                "gamma_M4_minus_gamma_y": diff,
            },
            "robust_by_relative_volume": {
                "n_cells": len(cells_rv),
                "n_bars_in_cells": int(cells_rv["n"].sum()),
                "gamma": fits_rv,
            },
        }
        ty = fits["y"]["t"]
        tests[f"{rule}_gamma_y_lt_0"] = {
            "hypothesis": "gamma_y < 0",
            "estimate": fits["y"]["gamma"],
            "se": fits["y"]["se"],
            "t": ty,
            "p_one_sided": p_one_sided(ty, "less"),
        }
        tests[f"{rule}_gamma_M4_gt_gamma_y"] = {
            "hypothesis": "gamma_M4_bvc_t > gamma_y",
            "estimate": diff["diff"],
            "se": diff["se"],
            "t": diff["t"],
            "p_one_sided": p_one_sided(diff["t"], "greater"),
        }
        log(
            "B1",
            rule,
            {k: (round(v["gamma"], 4), round(v["se"], 4)) for k, v in fits.items()},
            diff,
        )
    holm = ev.holm({k: v["p_one_sided"] for k, v in tests.items()})
    for k in tests:
        tests[k]["p_holm"] = holm[k]
    res["tests"] = tests
    res["holm_family"] = sorted(tests)
    return res


B1_CHOICES = {
    "groups": "20 equal-frequency groups of the coin's test bars by n (rank with ties broken by "
    "time order; group = floor((rank-1)*20/N_coin)); cells with < 30 bars dropped; coins left with "
    "a single cell dropped from the regression (no within variation).",
    "regressor": "cell mean of log n; dependent variable log of the cell standard deviation "
    "(ddof=1); cells with sd 0 would be dropped (counted in n_cells_sd_zero).",
    "se": "coin-clustered, factor G/(G-1); 95% interval gamma +- 1.96 se.",
    "test_gamma_M4_gt_gamma_y": "slope of (log sd_M4 - log sd_y) on the cell mean of log n with "
    "coin fixed effects and coin-clustered SE (equals gamma_M4 - gamma_y with the covariance of "
    "the two estimates).",
    "holm": "over the four one-sided tests (gamma_y < 0 and gamma_M4 > gamma_y, 5min and 1h).",
    "robustness": "relative volume = bar volume / median bar volume of the coin's test bars at the "
    "same scale (the FRL appendix decile definition, report4.a11_volume_deciles); same cell rules; "
    "no tests.",
}


# ----------------------------------------------------------------------------------------------- B2
def coin_day_panel(g: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    y = g["y"].to_numpy(float)
    cols = {"n": g["n"].to_numpy(float)}
    for c, (a, b) in COMPS.items():
        cols[c] = 100.0 * (np.abs(g[a].to_numpy(float) - y) - np.abs(g[b].to_numpy(float) - y))
    d = pd.DataFrame(cols)
    d["symbol"] = g["symbol"].astype(str).to_numpy()
    d["date"] = g["date"].to_numpy()
    p = d.groupby(["symbol", "date"]).agg(  # type: ignore[call-overload]  # pandas-stubs: named aggregation via ** unpacking not modelled
        n_bars=("n", "size"), mean_n=("n", "mean"), **{c: (c, "mean") for c in COMPS}
    )
    p["x1"] = np.log(p["mean_n"])
    p = p.join(daily[["x2", "x3", "x4", "x5", "prev30_nonempty_days"]], how="left")
    return p.replace([np.inf, -np.inf], np.nan)


def _coef_table(fit: dict[str, Any], names: list[str]) -> dict[str, dict[str, float]]:
    return {
        nm: {"beta": float(b), "se": float(s), "t": float(t), "p_two_sided": p_two_sided(float(t))}
        for nm, b, s, t in zip(names, fit["beta"], fit["se"], fit["t"], strict=True)
    }


def b2(data: dict[str, Any]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    tests: dict[str, dict[str, Any]] = {}
    for rule in RULES2:
        p = coin_day_panel(data["main"][rule], data["daily"])
        s: dict[str, Any] = {"coin_days_all": len(p)}
        p = p[p["n_bars"] >= MIN_BARS_DAY[rule]]
        s["coin_days_min_bars"] = len(p)
        s["missing_after_min_bars"] = {x: int(p[x].isna().sum()) for x in XVARS}
        s["x5_missing_prev30_nonempty_lt15"] = int((p["prev30_nonempty_days"].fillna(0) < 15).sum())
        p = p.dropna(subset=XVARS + list(COMPS))
        s["coin_days_final"] = len(p)
        s["n_coins"] = int(p.index.get_level_values("symbol").nunique())
        s["n_days"] = int(p.index.get_level_values("date").nunique())
        s["n_bars"] = int(p["n_bars"].sum())
        raw = {x: {"mean": float(p[x].mean()), "sd": float(p[x].std(ddof=0))} for x in XVARS}
        Z = np.column_stack([(p[x] - raw[x]["mean"]) / raw[x]["sd"] for x in XVARS])
        corr = pd.DataFrame(Z, columns=XVARS).corr().round(4).to_dict()
        ent = p.index.get_level_values("symbol").to_numpy()
        day = p.index.get_level_values("date").to_numpy()
        out: dict[str, Any] = {"sample": s, "x_raw": raw, "x_corr": corr}
        for c in COMPS:
            d = p[c].to_numpy(float)
            fe = driscoll_kraay(d, Z, day, entity=ent)
            po = driscoll_kraay(d, np.column_stack([np.ones(len(d)), Z]), day)
            out[c] = {
                "mean_d_pp": float(d.mean()),
                "fe_dk": {
                    "coef": _coef_table(fe, XVARS),
                    "r2_within": fe["r2"],
                    "n_obs": fe["n"],
                    "n_days": fe["periods"],
                    "n_coins": s["n_coins"],
                },
                "pooled_dk": {
                    "coef": _coef_table(po, ["const", *XVARS]),
                    "r2": po["r2"],
                    "n_obs": po["n"],
                    "n_days": po["periods"],
                },
            }
            b1c = out[c]["fe_dk"]["coef"]["x1"]
            direction = {"C-a": "greater", "C-c": "less"}.get(c)
            tests[f"{rule}_{c}_beta1"] = {
                "hypothesis": cast(
                    "dict[str | None, str]", {"greater": "beta1 > 0", "less": "beta1 < 0"}
                ).get(direction, "no direction (two-sided)"),
                "beta": b1c["beta"],
                "se": b1c["se"],
                "t": b1c["t"],
                "p": p_one_sided(b1c["t"], direction) if direction else b1c["p_two_sided"],
                "sides": "one" if direction else "two",
            }
            log(
                "B2",
                rule,
                c,
                {
                    k: (round(v["beta"], 4), round(v["t"], 2))
                    for k, v in out[c]["fe_dk"]["coef"].items()
                },
            )
        res[rule] = out
    holm8 = ev.holm({k: v["p"] for k, v in tests.items()})
    directional = [k for k, v in tests.items() if v["sides"] == "one"]
    holm4 = ev.holm({k: tests[k]["p"] for k in directional})
    for k in tests:
        tests[k]["p_holm"] = holm8[k]
        if k in holm4:
            tests[k]["alt_p_holm_4_directional_only"] = holm4[k]
    res["tests"] = tests
    res["holm_family"] = sorted(tests)
    return res


B2_CHOICES = {
    "valid_bars": "bars of the evaluation sample (pred2 main rows; no estimator is missing there); "
    "at least 50 per coin-day at 5 minutes, 12 at 1 hour.",
    "d": "mean over the coin-day's bars of |A-y| - |B-y|, times 100 (percentage points).",
    "x1": "log of the mean, over the coin-day's evaluated bars at the regression's own scale, of "
    "trades per bar (sum of the one-minute count).",
    "x2": "log sqrt(sum of squared one-minute close-to-close log returns of the UTC day); the "
    "first minute of a day uses the last close before it; no return across gaps longer than one "
    "day (months missing from the archive).",
    "x3": "log(sum quote_volume / sum count) over all minutes of the UTC day.",
    "x4": "share of the day's one-minute klines with volume > 0 whose close equals the open "
    "(minutes without volume excluded, their open/close carry no trade).",
    "x5": "log(day quote volume / mean daily quote volume of the previous 30 calendar days), both "
    "from the one-minute files (sum of quote_volume per UTC day); days with zero or no minute data "
    "are empty; coin-days with fewer than 15 non-empty days among the previous 30 dropped. "
    "volume_ranks.csv was not usable: it holds the daily RANK (1 = largest) of trailing 30-day "
    "mean quote volume among coins listed >= 90 days "
    "(experiments/broad_universe_data.volume_ranks), not quote volume, so per the addendum's note "
    "the minute-data daily volume is used instead.",
    "standardization": "x1..x5 standardized (mean 0, sd ddof=0) on the final panel of each scale "
    "separately; x_raw reports the raw means and sds.",
    "regression": "joint regression of d on x1..x5; FE = within-coin demeaning, no constant; "
    "pooled = with constant; both with Driscoll-Kraay SE (driscoll_kraay(), 7 Bartlett lags, "
    "periods = sorted unique days in the panel, no small-sample factor).",
    "holm": 'the addendum names a family of 8 coefficients ("comparison x scale"): beta1 of C-a, '
    "C-b, C-c, C-d at 5min and 1h (FE specification). C-a (beta1 > 0) and C-c (beta1 < 0) are "
    "one-sided as pre-specified; C-b and C-d have no pre-specified direction, so their p is "
    "two-sided. Holm over these 8 is reported as p_holm; alt_p_holm_4_directional_only (Holm over "
    "the 4 directional tests only) is reported for transparency and is less conservative.",
}


# ----------------------------------------------------------------------------------------------- B3
def group_stats(g: pd.DataFrame, with_test: bool = True) -> dict[str, Any]:
    y = g["y"].to_numpy(float)
    vy = float(y.var())
    o: dict[str, Any] = {
        "n_coins": int(g["symbol"].nunique()),
        "n_bars": len(g),
        "r2": {m: 1.0 - float(((g[m].to_numpy(float) - y) ** 2).mean()) / vy for m in EST6},
    }
    for c in ("C-c", "C-d"):
        a, b = COMPS[c]
        ea, eb = np.abs(g[a].to_numpy(float) - y), np.abs(g[b].to_numpy(float) - y)
        r = {
            "mae_a": float(ea.mean()),
            "mae_b": float(eb.mean()),
            "pct_reduction": float(1.0 - ea.mean() / eb.mean()),
        }
        if with_test:
            dd = ev.daily_differential(
                ea, eb, g["date"].to_numpy(), g["symbol"].astype(str).to_numpy()
            )
            q = nw(dd)
            r.update(
                {
                    "mean_daily_diff": q["mean"],
                    "t_nw7": q["t"],
                    "p_one_sided_less": q["p_one_sided_less"],
                    "days": q["days"],
                }
            )
        o[c] = r
    return o


def coin_characteristics(g5: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    days = g5[["symbol", "date"]].drop_duplicates()
    days["symbol"] = days["symbol"].astype(str)
    dd = daily.reindex(pd.MultiIndex.from_frame(days[["symbol", "date"]]))
    by = dd.groupby(level="symbol")
    ranks = pd.read_csv(RANKS_PATH, index_col=0, parse_dates=True)
    first_rank = ranks.apply(lambda s: s.first_valid_index())
    first_test = days.groupby("symbol")["date"].min()
    ch = pd.DataFrame(
        {
            "liquidity_median_daily_quote_volume": by["qv_day"].median(),
            "volatility_mean_daily_rv": by["rv_day"].mean(),
            "trades_median_per_5min_bar": g5.groupby(g5["symbol"].astype(str))["n"].median(),
            "discreteness_mean_x4": by["x4"].mean(),
        }
    )
    ch["first_rank_date"] = first_rank.reindex(ch.index)
    ch["listing_date"] = ch["first_rank_date"] - pd.Timedelta(days=LISTING_AGE_DAYS)
    ch["listing_age_days"] = (first_test.reindex(ch.index) - ch["listing_date"]).dt.days.astype(
        float
    )
    ch["listing_censored"] = ch["listing_date"] <= pd.Timestamp(ARCHIVE_FIRST_DAY)
    return ch


# scripts/broad_universe_data.LISTING_AGE_DAYS: ranks start 90 days after listing
LISTING_AGE_DAYS = 90
# scripts/broad_universe_data.FIRST_MONTH: first month of the daily archive
ARCHIVE_FIRST_DAY = "2020-12-01"


GROUP_VARS = {
    "liquidity": "liquidity_median_daily_quote_volume",
    "volatility": "volatility_mean_daily_rv",
    "trades_per_bar": "trades_median_per_5min_bar",
    "price_discreteness": "discreteness_mean_x4",
    "listing_age": "listing_age_days",
}


def tertiles(v: pd.Series) -> pd.Series:
    r = v.rank(method="first")
    return pd.Series(np.floor((r - 1) * 3 / len(v)).astype(int) + 1, index=v.index).map(
        lambda k: f"T{k}"
    )


def b3(data: dict[str, Any]) -> dict[str, Any]:
    ch = coin_characteristics(data["main"]["5min"], data["daily"])
    groups: dict[str, dict[str, Any]] = {}
    for gname, var in GROUP_VARS.items():
        lab = tertiles(ch[var])
        groups[gname] = {
            "variable": var,
            "labels": lab,
            "ranges": {
                t: [float(ch.loc[lab == t, var].min()), float(ch.loc[lab == t, var].max())]
                for t in ("T1", "T2", "T3")
            },
            "n_coins": {t: int((lab == t).sum()) for t in ("T1", "T2", "T3")},
        }
    res: dict[str, Any] = {
        "coin_groups": {
            k: {kk: vv for kk, vv in v.items() if kk != "labels"} for k, v in groups.items()
        },
        "coin_characteristics": {
            s: {k: (str(v.date()) if isinstance(v, pd.Timestamp) else v) for k, v in row.items()}
            for s, row in ch.iterrows()
        },
        "listing_censored_coins": int(ch["listing_censored"].sum()),
        "results": {},
    }
    for rule in RULES2:
        g = data["main"][rule]
        sym = g["symbol"].astype(str)
        out: dict[str, Any] = {"all_test": group_stats(g)}
        for gname, info in groups.items():
            lab = sym.map(info["labels"]).to_numpy()
            out[gname] = {t: group_stats(g[lab == t]) for t in ("T1", "T2", "T3")}
        yr = pd.DatetimeIndex(g["date"]).year
        out["year"] = {str(y): group_stats(g[yr == y]) for y in (2023, 2024, 2025, 2026)}
        out["training_coins_test_period"] = group_stats(data["dev"][rule])
        res["results"][rule] = out
        log("B3", rule, "done")
    g = data["main"]["5min"]
    ot = pd.DatetimeIndex(g["open_time"])
    tod = ot.hour * 60 + ot.minute
    fmask = np.isin(tod, FUNDING_TOD)
    res["funding_split_5min"] = {
        "funding_times_utc": ["23:55", "00:00", "07:55", "08:00", "15:55", "16:00"],
        "funding_bars": group_stats(g[fmask], with_test=False),
        "other_bars": group_stats(g[~fmask], with_test=False),
    }
    verdict: dict[str, Any] = {}
    for rule in RULES2:
        R = res["results"][rule]
        cells = {f"{gn}:{t}": R[gn][t]["C-c"] for gn in GROUP_VARS for t in ("T1", "T2", "T3")}
        cells.update({f"year:{y}": R["year"][y]["C-c"] for y in R["year"]})
        fail = [k for k, v in cells.items() if not (v["pct_reduction"] > 0 and v["t_nw7"] < -2)]
        dv = R["training_coins_test_period"]["C-c"]
        verdict[rule] = {
            "groups_checked": len(cells),
            "failing_groups": fail,
            "holds_in_all_groups": not fail,
            "training_coins_row_holds": bool(dv["pct_reduction"] > 0 and dv["t_nw7"] < -2),
        }
    verdict["holds_in_all_groups_both_scales"] = all(
        verdict[r]["holds_in_all_groups"] for r in RULES2
    )
    res["verdict_C-c"] = verdict
    return res


B3_CHOICES = {
    "coin_characteristics": "computed on each test coin's evaluated days/bars (pred2 main, "
    "5-minute sample): median daily quote volume (minute files), mean daily realized volatility "
    "(level, as x2 before the log), median trades per 5-minute bar, mean of x4 over the days; "
    "descriptive, uses the whole test period (look-ahead), same coin groups for both scales.",
    "listing_age": "source volume_ranks.csv as the addendum's note fixes: listing date = first "
    "non-empty date of the coin's column minus 90 days, because that table ranks a coin only once "
    "its daily klines are >= 90 days old (experiments/broad_universe_data.volume_ranks, "
    "LISTING_AGE_DAYS = 90), so its first non-empty date is the first daily kline + 90 days. The "
    "shift is the same for every coin and does not change the tertiles. Age = days from that "
    "listing date to the coin's first evaluated test day. Coins whose daily klines start in the "
    "first archive month (2020-12-01) are left-censored (listing_censored_coins); their age is a "
    "lower bound.",
    "tertiles": "coins ranked (ties by order) and cut into three equal-count groups T1 (low) .. T3 "
    "(high).",
    "r2": "1 - MSE / Var(y), Var with ddof=0 over the group's bars (as report2.metric_row).",
    "test": "daily differential within the group (orderflow.evaluate.daily_differential over the "
    "group's bars), Newey-West t with 7 lags; one-sided p for mean < 0 also stored.",
    "verdict": "the pre-stated rule (C-c reduction > 0 and t < -2 in every group) is checked per "
    "scale over the 15 coin tertile groups and the 4 years; the training-coin row is reported "
    "separately.",
    "funding": "5-minute test bars whose open time is 23:55, 00:00, 07:55, 08:00, 15:55 or 16:00 "
    "UTC vs all other 5-minute test bars; R2 and reductions only, no test.",
}


# --------------------------------------------------------------------------------------------- main
def main(parts: list[str]) -> None:
    t_start = time.time()
    res = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    log("report5 start", parts)
    gt = gate()
    log("gate", json.dumps(gt))
    if not gt["passed"]:
        with GATE_FAIL.open("w") as fh:
            fh.write(
                "report5 sanity gate failed (pooled MAE or row count differs from report2.json)\n"
            )
            fh.write(json.dumps(gt, indent=1) + "\n")
        log("gate failed; wrote", GATE_FAIL)
        sys.exit(1)
    res["spec"] = SPEC
    res["gate"] = clean(gt)
    res.setdefault("choices", {}).update(CHOICES)
    res.setdefault("runtime_seconds", {})
    need = [r for r in ob.RULES if r in RULES2 or "B0" in parts]
    t0 = time.time()
    data = collect(need, with_dev="B3" in parts)
    res["collect_checks"] = clean(data["checks"])
    res["runtime_seconds"]["collect"] = time.time() - t0
    for part, fn, choices in (
        ("B0", b0, B0_CHOICES),
        ("B1", b1, B1_CHOICES),
        ("B2", b2, B2_CHOICES),
        ("B3", b3, B3_CHOICES),
    ):
        if part not in parts:
            continue
        t0 = time.time()
        res[part] = clean(fn(data))
        res["choices"][part] = choices
        res["runtime_seconds"][part] = time.time() - t0
        res["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with RESULT.open("w") as fh:
            json.dump(res, fh, indent=1, allow_nan=False)
        log(part, "written", f"{time.time() - t0:.0f}s")
    log("report5 done", parts, f"{time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1:] or ["B0", "B1", "B2", "B3"])
