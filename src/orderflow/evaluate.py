"""Metrics and the pre-registered tests (research plan sections 7-8)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from statsmodels.stats.multitest import multipletests

from selectivity.stats import newey_west_t


def metrics(pred: ArrayLike, y: ArrayLike) -> dict[str, Any]:
    pred = np.asarray(pred, dtype=float)
    y = np.asarray(y, dtype=float)
    side = y != 0.5
    corr = float(np.corrcoef(pred, y)[0, 1]) if np.std(pred) > 0 else float("nan")
    return {
        "mae": float(np.abs(pred - y).mean()),
        "corr": corr,
        "dir_acc": float(((pred[side] > 0.5) == (y[side] > 0.5)).mean()),
        "bias": float((pred - y).mean()),
        "n": len(y),
    }


def daily_differential(
    err_a: ArrayLike, err_b: ArrayLike, date: ArrayLike, symbol: ArrayLike
) -> pd.Series:
    """Mean of err_a - err_b within each symbol-day, then across symbols of each day."""
    d = pd.DataFrame(
        {
            "d": np.asarray(err_a) - np.asarray(err_b),
            "date": np.asarray(date),
            "symbol": np.asarray(symbol),
        }
    )
    return d.groupby(["date", "symbol"])["d"].mean().groupby(level="date").mean()


def one_sided_less(series: pd.Series) -> dict[str, Any]:
    """H: mean < 0. Newey-West t from selectivity.stats with its default lag."""
    t, p_two = newey_west_t(series)
    p = p_two / 2.0 if t < 0 else 1.0 - p_two / 2.0
    return {
        "mean": float(series.mean()),
        "t": float(t),
        "p_one_sided": float(p),
        "days": int(series.notna().sum()),
    }


def holm(pvals: dict[Any, float]) -> dict[Any, float]:
    keys = list(pvals)
    adj = multipletests([pvals[k] for k in keys], alpha=0.05, method="holm")[1]
    return dict(zip(keys, map(float, adj), strict=True))


def symbol_win_share(err_a: ArrayLike, err_b: ArrayLike, symbol: ArrayLike) -> float:
    d = (
        pd.DataFrame({"a": np.asarray(err_a), "b": np.asarray(err_b), "symbol": np.asarray(symbol)})
        .groupby("symbol")
        .mean()
    )
    return float((d["a"] < d["b"]).mean())


def weighted_mae(pred: ArrayLike, y: ArrayLike, w: ArrayLike) -> float:
    w = np.asarray(w, dtype=float)
    return float((w * np.abs(np.asarray(pred) - np.asarray(y))).sum() / w.sum())


def block_bootstrap_reduction(
    err_a: ArrayLike,
    err_b: ArrayLike,
    date: ArrayLike,
    block: int = 20,
    reps: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """95% interval of 1 - MAE_a / MAE_b, resampling blocks of consecutive days (revision R7)."""
    d = pd.DataFrame({"a": np.asarray(err_a), "b": np.asarray(err_b), "date": np.asarray(date)})
    g = d.groupby("date")[["a", "b"]].sum().sort_index()
    A, B = g["a"].to_numpy(), g["b"].to_numpy()
    n = len(A)
    starts = np.arange(0, n, block)
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for k in range(reps):
        pick = rng.choice(starts, size=len(starts), replace=True)
        idx = np.concatenate([np.arange(s, min(s + block, n)) for s in pick])
        out[k] = 1.0 - A[idx].sum() / B[idx].sum()
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(lo), float(hi)
