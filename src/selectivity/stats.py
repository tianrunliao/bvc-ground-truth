"""Newey-West HAC t-test of a mean (the only test of the related project this repository uses).

Panel tests average the per-symbol differential across symbols each day and apply this test to
the daily series, which equals the Driscoll-Kraay (1998) test of a constant in the panel regression
of the differential.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats as sps


def newey_west_t(d: pd.Series, lags: int | None = None) -> tuple[float, float]:
    """HAC t-statistic of the mean of d and its two-sided p-value."""
    x = np.asarray(d, dtype=float)
    x = x[np.isfinite(x)]
    T = len(x)
    if lags is None:
        # int() kept as written (math.floor already returns an int here)
        lags = int(math.floor(4 * (T / 100.0) ** (2.0 / 9.0)))  # noqa: RUF046
    e = x - x.mean()
    var = e @ e / T
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)
        var += 2.0 * w * (e[k:] @ e[:-k]) / T
    t = x.mean() / math.sqrt(var / T)
    return float(t), float(2.0 * sps.norm.sf(abs(t)))
