"""The test-coin bars enriched from the one-minute klines, the coin-day table of moderators and the
panel econometrics shared by the descriptive statistics (Section 3), the mechanism (Section 7) and
the heterogeneity analyses (Section 8).

``collect`` makes one pass over the coins: for each test coin it reads the one-minute klines with
trade count and quote volume (data/minute_um/parquet), adds the number of trades, the quote volume
and close == open to every stored second-stage bar of the main sample (runs/orderflow/pred2_*), and
builds the coin-day table of ``daily_table``; with ``with_dev`` it also returns the training-coin
bars in the test period. ``check_predictions`` recomputes the pooled MAE of one-minute BVC and of
the training-median constant from the stored estimates and compares it with
runs/orderflow/accuracy.json (``metrics``); ``collect_checked`` runs it before ``collect`` and stops
if it fails.
"""

from __future__ import annotations

import glob
import json
import os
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
from orderflow.common import check_failed, clean, coin_lists, log, pred_path
from orderflow.run import OUT
from selectivity.stats import newey_west_t

NW_LAGS = 7  # the paper: Newey-West with seven lags
RULES2 = ("5min", "1h")
EST6 = ["M0b_median", "M4_bvc_t", "M5_bvc_cal", "M10_bvc1m", "M12_bvc1m_cal", "M15_gbm_bvc1m"]
COMPS = {
    "C-a": ("M4_bvc_t", "M0b_median"),
    "C-b": ("M10_bvc1m", "M0b_median"),
    "C-c": ("M12_bvc1m_cal", "M5_bvc_cal"),
    "C-d": ("M15_gbm_bvc1m", "M12_bvc1m_cal"),
}
B1_GROUPS, B1_MIN_CELL = 20, 30
EXT_COLS = ["open_time", "open", "close", "volume", "quote_volume", "taker_buy_volume", "count"]
LAST_MINUTE = ob.LAST_DAY + pd.Timedelta(hours=23, minutes=59)
PANEL_CHOICES = {
    "common": {
        "sample": 'test coins = rows of runs/orderflow/pred2_<scale>/ with set == "main" (predict2 '
        "already kept only universe days; the check also compares every main coin-day with "
        'selectivity.data.load_membership); training coins = set == "dev".',
        "nw_lags": "Newey-West / Driscoll-Kraay with 7 Bartlett lags everywhere "
        "(selectivity.stats.newey_west_t called with lags=7; its default floor(4 (T/100)^(2/9)) "
        "also gives 7 for the 1,339 full-sample days but fewer for one-year subsamples).",
        "p_values": "normal reference distribution for all t statistics (as "
        "selectivity.stats.newey_west_t).",
        "errors": "absolute errors computed in float64 from the stored float32 predictions.",
        "checks": "pooled MAE of M10_bvc1m and M0b_median over all pred2 main rows (the "
        "sample of accuracy.json metrics) at 5min and 1h must equal accuracy.json "
        'metrics[rule][m]["mae"] after formatting both with %.4g, and the row count must equal '
        "its n_rows; the share "
        "of main coin-days in load_membership is recorded only.",
        "bar_trades_volume": "n (trades per bar) and quote volume per bar = sums of the one-minute "
        "count and quote_volume over the minutes of the bar, aggregated exactly like "
        "orderflow.bars.aggregate (UTC bins); the bar volume and y recomputed this way are checked "
        "against pred2.",
    }
}


# ------------------------------------------------------------------------- panel estimators


def demean(a: npt.ArrayLike, codes: npt.NDArray[np.intp]) -> npt.NDArray[np.float64]:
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
        y, X = demean(y, codes), demean(X, codes)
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
    yd, Xd = demean(y, codes), demean(X, codes)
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
    """Slope gamma of log sd on the cell mean of log size with coin fixed effects,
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


# ------------------------------------------------------------------- one-minute klines, bars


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
    """Coin-day moderators from the one-minute klines of each UTC day (mechanism.moderation,
    heterogeneity.groups)."""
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


def check_predictions() -> dict[str, Any]:
    from selectivity.data import load_membership

    r2 = json.loads(Path(OUT, "accuracy.json").read_text())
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
            "n_rows_stored": int(r2["metrics"][rule]["n_rows"]),
            "share_coin_days_in_universe": float(np.asarray(inu, dtype=bool).mean()),
        }
        ok &= o["n_rows"] == o["n_rows_stored"]
        for m in ("M10_bvc1m", "M0b_median"):
            mae = float(np.abs(g[m].to_numpy(float) - g["y"].to_numpy(float)).mean())
            ref = float(r2["metrics"][rule][m]["mae"])
            match = f"{mae:.4g}" == f"{ref:.4g}"
            o[m] = {
                "mae_recomputed": mae,
                "mae_stored": ref,
                "rel_diff": abs(mae - ref) / abs(ref),
                "match_4sig": match,
            }
            ok &= match
        res[rule] = o
    res["passed"] = bool(ok)
    return res


def check_collected_mae(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Pooled MAE of M4_bvc_t and M10_bvc1m over the collected rows must equal accuracy.json
    metrics (formatted %.4g)."""
    R2 = json.loads(Path(OUT, "accuracy.json").read_text())["metrics"]
    out: dict[str, dict[str, Any]] = {}
    for rule in RULES2:
        g = data["main"][rule]
        for m in ("M4_bvc_t", "M10_bvc1m"):
            if m not in g.columns:
                continue
            v = float(np.abs(g[m].to_numpy(float) - g["y"].to_numpy(float)).mean())
            out[f"{rule}_{m}"] = {
                "mae": v,
                "stored": R2[rule][m]["mae"],
                "ok": f"{v:.4g}" == f"{R2[rule][m]['mae']:.4g}",
            }
        out[f"{rule}_n_rows"] = {
            "n": len(g),
            "stored": R2[rule]["n_rows"],
            "ok": len(g) == R2[rule]["n_rows"],
        }
    if not all(v["ok"] for v in out.values()):
        raise SystemExit(f"check failed: {out}")
    return out


def collect_checked(
    module: str, rules: list[str], with_dev: bool
) -> tuple[dict[str, Any], dict[str, Any]]:
    """``check_predictions``, then ``collect``; stops with runs/orderflow/<module>_check_failed.txt
    if the check fails."""
    gt = check_predictions()
    log("check_predictions", json.dumps(clean(gt)))
    if not gt["passed"]:
        check_failed(module, "check_predictions", gt)
    return collect(rules, with_dev=with_dev), gt


# ------------------------------------------------------------------------ coin-day panel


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


def coef_table(fit: dict[str, Any], names: list[str]) -> dict[str, dict[str, float]]:
    return {
        nm: {"beta": float(b), "se": float(s), "t": float(t), "p_two_sided": p_two_sided(float(t))}
        for nm, b, s, t in zip(names, fit["beta"], fit["se"], fit["t"], strict=True)
    }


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


def tertiles(v: pd.Series) -> pd.Series:
    r = v.rank(method="first")
    return pd.Series(np.floor((r - 1) * 3 / len(v)).astype(int) + 1, index=v.index).map(
        lambda k: f"T{k}"
    )
