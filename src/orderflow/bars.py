"""Bars aggregated from 1-minute klines and their causal shape features."""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

# Repository root. Kept as os.path: other modules import ROOT as a str, and abspath (unlike
# Path.resolve) leaves symlinks in the path unresolved.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # noqa: PTH100, PTH120
PQ_DIR = str(Path(ROOT) / "data" / "minute_um" / "parquet")
LAST_DAY = pd.Timestamp("2026-08-31")
RULES = ("5min", "15min", "1h", "1d")
WINDOW = {
    "5min": 288,
    "15min": 96,
    "1h": 24,
    "1d": 30,
}  # bars in the trailing sigma / volume window
FEATURES = ["z", "clv", "range_s", "olv", "lvol", "z_lag", "clv_lag"]
SEQ_FEATURES = ["z", "clv", "range_s", "olv", "lvol"]
SEQ_LEN = 32
CLIP = 5.0
MINUTE_COLS = ["open_time", "open", "high", "low", "close", "volume", "taker_buy_volume"]
MINUTE_WINDOW = (
    1440  # minutes in the trailing sigma / volume window of the 1-minute BVC (revision R1)
)
MINUTE_MIN_PERIODS = 720
INTRABAR_FEATURES = ["z", "clv", "range_s", "olv", "lvol", "bvc_t"]  # revision R4
INTRABAR_LEN = 60


def load_minutes(symbol: str, pq_dir: str = PQ_DIR) -> pd.DataFrame:
    # glob.glob kept: unlike Path.glob it skips dotfiles (e.g. macOS "._*.parquet" metadata files)
    files = sorted(glob.glob(os.path.join(pq_dir, symbol, "*.parquet")))  # noqa: PTH118, PTH207
    if not files:
        raise FileNotFoundError(f"no minute files for {symbol} in {pq_dir}")
    m = pd.concat([pd.read_parquet(f, columns=MINUTE_COLS) for f in files])
    m = m.drop_duplicates("open_time").set_index("open_time").sort_index()
    if cast(pd.DatetimeIndex, m.index).tz is not None:
        m.index = cast(pd.DatetimeIndex, m.index).tz_localize(None)
    return m.loc[: LAST_DAY + pd.Timedelta(hours=23, minutes=59)].astype(float)


def aggregate(minutes: pd.DataFrame, rule: str) -> pd.DataFrame:
    """UTC time bars; bars without volume are dropped (their buy share is undefined)."""
    b = minutes.resample(rule).agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            "taker_buy_volume": "sum",
        }
    )
    b = b.dropna(subset=["open", "close"])
    return b[b["volume"] > 0]


def minute_features(minutes: pd.DataFrame) -> pd.DataFrame:
    """Per-minute BVC inputs (Easley, Lopez de Prado and O'Hara 2012 compute BVC on 1-minute bars):
    z = log(close/open) / sigma, sigma from the previous MINUTE_WINDOW minutes only."""
    from scipy.stats import norm
    from scipy.stats import t as tdist

    from orderflow.estimators import T_DF

    r = cast(pd.Series, np.log(minutes["close"] / minutes["open"]))
    sig = r.rolling(MINUTE_WINDOW, min_periods=MINUTE_MIN_PERIODS).std().shift(1)
    rng = minutes["high"] - minutes["low"]
    m = pd.DataFrame(index=minutes.index)
    m["z"] = r / sig
    m["clv"] = ((minutes["close"] - minutes["low"]) / rng).where(rng > 0, 0.5)
    m["range_s"] = np.log(minutes["high"] / minutes["low"]) / sig
    m["olv"] = ((minutes["open"] - minutes["low"]) / rng).where(rng > 0, 0.5)
    vol = minutes["volume"]
    m["lvol"] = np.log(
        vol / vol.rolling(MINUTE_WINDOW, min_periods=MINUTE_MIN_PERIODS).mean().shift(1)
    )
    m["bvc_t"] = tdist.cdf(m["z"], T_DF)
    m["bvc_n"] = norm.cdf(m["z"])
    m.loc[m["z"].isna(), ["bvc_t", "bvc_n"]] = np.nan
    m["volume"] = vol
    return m.replace([np.inf, -np.inf], np.nan)


def minute_bvc(mf: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Volume-weighted mean of the 1-minute BVC shares inside each bar; NaN unless the minutes with
    a defined BVC carry at least 99.9% of the bar's volume."""
    v = mf["volume"]
    out = {}
    valid = mf["bvc_t"].notna()
    den_all = v.resample(rule).sum()
    den = v.where(valid, 0.0).resample(rule).sum()
    for col, name in (("bvc_t", "bvc1m_t"), ("bvc_n", "bvc1m_n")):
        num = (v * mf[col]).where(valid, 0.0).resample(rule).sum()
        out[name] = (num / den).where((den > 0) & (den >= 0.999 * den_all))
    return pd.DataFrame(out)


def intrabar_windows(
    mf: pd.DataFrame, bar_index: pd.DatetimeIndex
) -> tuple[np.ndarray, np.ndarray]:
    """(n_bars, 60, 6) minute features inside each 1-hour bar (zeros for missing minutes, clipped)
    and a flag for bars whose 60 minutes are all present with defined features."""
    X = np.zeros((len(bar_index), INTRABAR_LEN, len(INTRABAR_FEATURES)), dtype=np.float32)
    count = np.zeros(len(bar_index), dtype=np.int32)
    vals = mf[INTRABAR_FEATURES]
    ok = vals.notna().all(axis=1).to_numpy()
    hours = cast(pd.DatetimeIndex, mf.index).floor("h")
    pos = bar_index.get_indexer(hours)
    keep = (pos >= 0) & ok
    minute = np.asarray(cast(pd.DatetimeIndex, mf.index).minute)
    arr = np.nan_to_num(vals.to_numpy(dtype=np.float32), nan=0.0).clip(-CLIP, CLIP)
    X[pos[keep], minute[keep]] = arr[keep]
    np.add.at(count, pos[keep], 1)
    return X, count == INTRABAR_LEN


def features(bars: pd.DataFrame, rule: str, mbvc: pd.DataFrame | None = None) -> pd.DataFrame:
    """Shape features of each bar using only that bar and earlier bars, plus the target y.
    ``mbvc`` (revision R1): output of minute_bvc for the same rule, joined as bvc1m_t / bvc1m_n."""
    w = WINDOW[rule]
    r = cast(pd.Series, np.log(bars["close"] / bars["open"]))
    sig = r.rolling(w, min_periods=w // 2).std().shift(1)
    rng = bars["high"] - bars["low"]
    f = pd.DataFrame(index=bars.index)
    f["r"] = r
    f["z"] = r / sig
    f["clv"] = ((bars["close"] - bars["low"]) / rng).where(rng > 0, 0.5)
    f["range_s"] = np.log(bars["high"] / bars["low"]) / sig
    f["olv"] = ((bars["open"] - bars["low"]) / rng).where(rng > 0, 0.5)
    f["lvol"] = np.log(
        bars["volume"] / bars["volume"].rolling(w, min_periods=w // 2).mean().shift(1)
    )
    f["z_lag"] = f["z"].shift(1)
    f["clv_lag"] = f["clv"].shift(1)
    f["y"] = (bars["taker_buy_volume"] / bars["volume"]).clip(0.0, 1.0)
    f["volume"] = bars["volume"]
    f["date"] = cast(pd.DatetimeIndex, bars.index).floor("D")
    f = f.replace([np.inf, -np.inf], np.nan)
    f["pos"] = np.arange(len(f))
    # evaluation rows: all features defined and SEQ_LEN - 1 earlier bars available (same rows for
    # every method)
    f["usable"] = f[FEATURES].notna().all(axis=1) & (f["pos"] >= SEQ_LEN - 1)
    if mbvc is not None:
        f = f.join(mbvc.reindex(f.index))
        f["usable2"] = (
            f["usable"] & f["bvc1m_t"].notna()
        )  # revision R1: common rows incl. 1-minute BVC
    return f


def seq_matrix(f: pd.DataFrame) -> np.ndarray:
    """Per-bar sequence inputs, clipped, NaN -> 0 (only rows with complete histories are
    evaluated)."""
    return np.nan_to_num(f[SEQ_FEATURES].to_numpy(dtype=np.float32), nan=0.0).clip(-CLIP, CLIP)


def windows(mat: np.ndarray, pos: np.ndarray, length: int = SEQ_LEN) -> np.ndarray:
    """(len(pos), length, k) windows ending at each position (inclusive)."""
    if (pos < length - 1).any():
        raise ValueError("window would start before the first bar")
    idx = pos[:, None] + np.arange(-length + 1, 1)[None, :]
    return mat[idx]
