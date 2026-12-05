"""Classic bulk estimators of the buy share and the one-line calibration."""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import norm
from scipy.stats import t as tdist

T_DF = 0.25  # Student-t degrees of freedom of the BVC variant (research plan section 6)
DF_GRID = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, None)
DF_GRID_FINE = (
    0.001,
    0.002,
    0.005,
    0.01,
    0.02,
    0.05,
    0.075,
    0.1,
    0.25,
    0.5,
    1.0,
    2.0,
    5.0,
    None,
)  # revision R2   # None = normal (plan revision 2026-12-02 ~05:53Z, M4b)


def classic(f: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=f.index)
    out["M0_const"] = 0.5
    out["M1_tick"] = np.where(f["r"] > 0, 1.0, np.where(f["r"] < 0, 0.0, 0.5))
    out["M2_clv"] = f["clv"]
    out["M3_bvc_normal"] = norm.cdf(f["z"])
    out["M4_bvc_t"] = tdist.cdf(f["z"], T_DF)
    return out


def fit_calibration(bvc_t: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    A = np.column_stack([np.ones(len(bvc_t)), bvc_t])
    a, b = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(a), float(b)


def apply_calibration(bvc_t: ArrayLike, coef: tuple[float, float]) -> np.ndarray:
    return np.clip(coef[0] + coef[1] * np.asarray(bvc_t), 0.0, 1.0)


def bvc_df(z: ArrayLike, df: float | None) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    return norm.cdf(z) if df is None else tdist.cdf(z, df)


def select_df(
    z: ArrayLike, y: ArrayLike, grid: tuple[float | None, ...] = DF_GRID
) -> tuple[float | None, dict[str | float, float]]:
    """Degrees of freedom with the smallest training MAE (Panayides, Shohfi and Smith 2019 tune
    it)."""
    maes: dict[str | float, float] = {
        ("normal" if d is None else d): float(np.abs(bvc_df(z, d) - np.asarray(y)).mean())
        for d in grid
    }
    best = min(maes, key=maes.__getitem__)
    return cast("float | None", None if best == "normal" else best), maes


def fit_ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Linear regression with intercept (revision R3)."""
    A = np.column_stack([np.ones(len(X)), X])
    return np.linalg.lstsq(A, y, rcond=None)[0]


def predict_ols(X: np.ndarray, coef: np.ndarray) -> np.ndarray:
    return np.clip(coef[0] + np.asarray(X) @ coef[1:], 0.0, 1.0)
