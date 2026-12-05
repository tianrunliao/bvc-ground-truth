"""Downstream measures built from bar-level buy shares (research plan section 9)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

VPIN_BUCKETS = 50


def daily_oi(share: ArrayLike, volume: ArrayLike, date: ArrayLike, symbol: ArrayLike) -> pd.Series:
    """Order imbalance 2 * buy volume / volume - 1 of each symbol-day."""
    d = pd.DataFrame(
        {
            "b": np.asarray(share) * np.asarray(volume),
            "v": np.asarray(volume),
            "date": np.asarray(date),
            "symbol": np.asarray(symbol),
        }
    )
    g = d.groupby(["date", "symbol"])[["b", "v"]].sum()
    return 2.0 * g["b"] / g["v"] - 1.0


def bucket_ids(volume: np.ndarray, bucket_size: np.ndarray) -> np.ndarray:
    """Volume buckets without splitting bars: a bar joins the open bucket, which closes once its
    volume reaches the bucket size fixed when it opened. The last id may be an incomplete bucket."""
    ids = np.empty(len(volume), dtype=np.int64)
    bid, cum, size = 0, 0.0, bucket_size[0] if len(bucket_size) else np.nan
    for i in range(len(volume)):
        ids[i] = bid
        cum += volume[i]
        if cum >= size:
            bid += 1
            cum = 0.0
            if i + 1 < len(volume):
                size = bucket_size[i + 1]
    return ids


def vpin(
    volume: np.ndarray, shares: dict, bucket_size: np.ndarray, n: int = VPIN_BUCKETS
) -> pd.DataFrame:
    """VPIN after each completed bucket for every share series (the buckets are the same for
    all)."""
    ids = bucket_ids(volume, bucket_size)
    complete = ids < ids.max() if len(ids) else ids.astype(bool)
    ids, volume = ids[complete], volume[complete]
    if len(ids) == 0:
        return pd.DataFrame()
    V = np.bincount(ids, weights=volume)
    out = {}
    for name, s in shares.items():
        B = np.bincount(ids, weights=np.asarray(s)[complete] * volume)
        imb = pd.Series(np.abs(2.0 * B - V))
        out[name] = (imb.rolling(n).sum() / pd.Series(V).rolling(n).sum()).to_numpy()
    return pd.DataFrame(out).dropna()


def vpin_detail(
    volume: np.ndarray, shares: dict, bucket_size: np.ndarray, n: int = VPIN_BUCKETS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Revision R5: VPIN per share series plus the volume-only concentration index (50-bucket mean
    of sqrt(sum v^2) / sum v per bucket) and bucket-level imbalance |B - S| / V for each series."""
    ids = bucket_ids(volume, bucket_size)
    if len(ids) == 0:
        return pd.DataFrame(), pd.DataFrame()
    complete = ids < ids.max()
    ids, volume = ids[complete], volume[complete]
    if len(ids) == 0:
        return pd.DataFrame(), pd.DataFrame()
    V = np.bincount(ids, weights=volume)
    vc = np.sqrt(np.bincount(ids, weights=volume**2)) / V
    roll, bucket = {}, {}
    for name, s in shares.items():
        B = np.bincount(ids, weights=np.asarray(s)[complete] * volume)
        imb = np.abs(2.0 * B - V)
        bucket[name] = imb / V
        roll[name] = (pd.Series(imb).rolling(n).sum() / pd.Series(V).rolling(n).sum()).to_numpy()
    roll["vc"] = pd.Series(vc).rolling(n).mean().to_numpy()
    return pd.DataFrame(roll).dropna(), pd.DataFrame(bucket)


def equal_buckets(volume: np.ndarray, bucket_size: np.ndarray, shares: dict) -> pd.DataFrame:
    """Referee revision of the draft (2026-12-02, F3): equal-volume buckets as in ELO (2012,
    App. A.1.2). Each bar's volume is expressed in units of its bucket size, bars are split across
    bucket boundaries in proportion to volume, and the trailing incomplete bucket is dropped.
    Returns the bucket-level imbalance |2B - 1| per share series and the concentration index
    sqrt(sum of squared piece sizes) per bucket."""
    u = np.asarray(volume, dtype=float) / np.asarray(bucket_size, dtype=float)
    if len(u) == 0:
        return pd.DataFrame()
    C = np.cumsum(u)
    K = int(np.floor(C[-1] + 1e-12))
    if K < 1:
        return pd.DataFrame()
    pts = np.unique(np.concatenate([[0.0], C, np.arange(1, K + 1, dtype=float)]))
    length = np.diff(pts)
    mid = 0.5 * (pts[:-1] + pts[1:])
    bar = np.minimum(np.searchsorted(C, mid, side="right"), len(u) - 1)
    bucket = np.floor(mid).astype(np.int64)
    keep = (bucket < K) & (length > 0)
    bar, bucket, length = bar[keep], bucket[keep], length[keep]
    L = np.bincount(bucket, weights=length, minlength=K)
    out = {}
    for name, s in shares.items():
        B = np.bincount(bucket, weights=np.asarray(s, dtype=float)[bar] * length, minlength=K)
        out[name] = np.abs(2.0 * B / L - 1.0)
    out["vc"] = np.sqrt(np.bincount(bucket, weights=length**2, minlength=K)) / L
    return pd.DataFrame(out)


def vpin_equal(
    volume: np.ndarray, shares: dict, bucket_size: np.ndarray, n: int = VPIN_BUCKETS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """VPIN as the mean bucket imbalance over the last n equal-volume buckets, the concentration
    index averaged over the same buckets, and the bucket-level table."""
    b = equal_buckets(volume, bucket_size, shares)
    if b.empty:
        return pd.DataFrame(), b
    return b.rolling(n).mean().dropna(), b
