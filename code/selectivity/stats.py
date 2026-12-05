"""Forecast evaluation: losses and tests.

The pre-registered primary loss is the squared error of log variance (mse_log,
confirmed by the user on 2026-11-30 before any ladder forecast was evaluated;
about twice the power of QLIKE here). Its optimal forecast is exp(E[log rv]).
QLIKE (Patton 2011), robust to noise in the realized-variance proxy and
optimized by E[rv], is the required secondary loss; log-space forecasts enter it
with the lognormal correction described in ``baselines``. Panel tests average the per-symbol loss differential across symbols
each day and apply a Newey-West HAC t-test to that daily series, which equals
the Driscoll-Kraay (1998) test of a constant in the panel regression of the
differential (robust to cross-sectional and serial dependence).

For nested pairs (adjacent ladder arms) the Clark-West (2007) adjusted
statistic is used on log-variance forecasts, because the plain DM statistic
is degenerate under the null of equal accuracy of nested models.
Families of models are compared with the Model Confidence Set (Hansen, Lunde
& Nason 2011) and with stepwise multiple testing against a benchmark
(Romano & Wolf 2005), both from the ``arch`` package.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats as sps


def qlike(rv, forecast):
    ratio = np.asarray(rv, dtype=float) / np.asarray(forecast, dtype=float)
    return ratio - np.log(ratio) - 1.0


def mse_log(rv, forecast):
    return (np.log(np.asarray(rv, dtype=float)) - np.log(np.asarray(forecast, dtype=float))) ** 2


def align(forecasts: dict[str, pd.Series], target: pd.Series) -> pd.DataFrame:
    """Common (date, symbol) rows where every model and the target are available."""
    df = pd.concat({**forecasts, '__rv': target}, axis=1).dropna()
    return df[(df > 0).all(axis=1)]


def daily_losses(aligned: pd.DataFrame, loss=qlike) -> pd.DataFrame:
    rv = aligned['__rv']
    per_row = pd.DataFrame({m: loss(rv, aligned[m]) for m in aligned.columns if m != '__rv'},
                           index=aligned.index)
    return per_row.groupby(level='date').mean()


def newey_west_t(d: pd.Series, lags: int | None = None) -> tuple[float, float]:
    """HAC t-statistic of the mean of d and its two-sided p-value."""
    x = np.asarray(d, dtype=float)
    x = x[np.isfinite(x)]
    T = len(x)
    if lags is None:
        lags = int(math.floor(4 * (T / 100.0) ** (2.0 / 9.0)))
    e = x - x.mean()
    var = e @ e / T
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)
        var += 2.0 * w * (e[k:] @ e[:-k]) / T
    t = x.mean() / math.sqrt(var / T)
    return float(t), float(2.0 * sps.norm.sf(abs(t)))


def dk_test(daily: pd.DataFrame, model: str, benchmark: str) -> dict:
    """Driscoll-Kraay test of equal mean loss; negative mean_diff = model better."""
    d = daily[model] - daily[benchmark]
    t, p = newey_west_t(d)
    return {'model': model, 'benchmark': benchmark, 'mean_diff': float(d.mean()),
            'rel_diff': float(d.mean() / daily[benchmark].mean()), 't': t, 'p': p, 'days': int(d.notna().sum())}


def clark_west(aligned: pd.DataFrame, small: str, big: str) -> dict:
    """Clark-West test that the larger (nesting) model forecasts log rv better.
    One-sided: H1 = big better. Per-row adjusted differentials are averaged by day."""
    y = np.log(aligned['__rv'])
    f1, f2 = np.log(aligned[small]), np.log(aligned[big])
    adj = (y - f1) ** 2 - ((y - f2) ** 2 - (f1 - f2) ** 2)
    daily = adj.groupby(level='date').mean()
    t, _ = newey_west_t(daily)
    return {'small': small, 'big': big, 'mean_adj': float(daily.mean()), 't': t,
            'p_one_sided': float(sps.norm.sf(t)), 'days': int(len(daily))}


def model_confidence_set(daily: pd.DataFrame, size: float = 0.10, reps: int = 2000,
                         block_size: int = 10, seed: int = 0) -> pd.DataFrame:
    """MCS p-value and membership of every column. A column whose daily losses are exactly
    those of an earlier column (L0 ignores the information set, so L0_rv and L0_full are the
    same forecasts) makes arch's MCS divide by a zero difference variance and fail; it is left
    out of the computation and reported with the p-value and membership of that earlier column."""
    from arch.bootstrap import MCS

    daily = daily.dropna()
    keep, twin = [], {}
    for c in daily.columns:
        first = next((k for k in keep if daily[c].equals(daily[k])), None)
        if first is None:
            keep.append(c)
        else:
            twin[c] = first
    mcs = MCS(daily[keep], size=size, reps=reps, block_size=block_size, method='R', seed=seed)
    mcs.compute()
    out = mcs.pvalues.rename(columns={'Pvalue': 'mcs_p'})
    out['in_set'] = out.index.isin(mcs.included)
    if twin:
        dup = out.loc[list(twin.values())].set_axis(pd.Index(list(twin), name=out.index.name))
        out = pd.concat([out, dup])
    return out.sort_values('mcs_p', ascending=False)


def romano_wolf(daily: pd.DataFrame, benchmark: str, size: float = 0.05, reps: int = 2000,
                block_size: int = 10, seed: int = 0) -> list[str]:
    """Models whose mean loss is significantly below the benchmark's, controlling the FWER."""
    from arch.bootstrap import StepM

    models = daily.drop(columns=[benchmark]).dropna()
    bench = daily.loc[models.index, benchmark]
    step = StepM(bench, models, size=size, reps=reps, block_size=block_size, seed=seed)
    step.compute()
    return list(step.superior_models)


def romano_wolf_pairs(daily: pd.DataFrame, pairs: list[tuple[str, str]], size: float = 0.05,
                      reps: int = 2000, block_size: int = 10, seed: int = 0) -> list[str]:
    """Romano-Wolf stepdown over a family of pairwise comparisons with different benchmarks
    (the non-primary ladder steps, research plan v2.1). Each (small, big) pair becomes the
    daily loss differential big - small; against a benchmark that is identically zero,
    StepM declares a pair superior when big has significantly lower mean loss, with the
    familywise error rate controlled at ``size`` over the whole family (joint bootstrap of days).
    Returns the labels 'small->big' of the significant steps."""
    diffs = pd.DataFrame({f'{a}->{b}': daily[b] - daily[a] for a, b in pairs})
    return romano_wolf_differentials(diffs, size=size, reps=reps, block_size=block_size, seed=seed)


def romano_wolf_differentials(diffs: pd.DataFrame, size: float = 0.05, reps: int = 2000,
                              block_size: int = 10, seed: int = 0) -> list[str]:
    """Romano-Wolf stepdown over a family of daily loss differentials (one column each): a
    column is declared significant when its mean is significantly below zero, with the
    familywise error rate controlled at ``size`` (joint bootstrap of days)."""
    diffs = diffs.dropna().copy()
    diffs.insert(0, '__zero', 0.0)
    return romano_wolf(diffs, '__zero', size=size, reps=reps, block_size=block_size, seed=seed)


def dk_series(d: pd.Series) -> dict:
    """Driscoll-Kraay test that the mean of a daily (cross-sectionally averaged) loss
    differential is zero; the same statistic as ``dk_test`` for a ready-made differential."""
    t, p = newey_west_t(d)
    return {'mean_diff': float(d.mean()), 't': t, 'p': p, 'days': int(d.notna().sum())}


def interaction_differential(daily: pd.DataFrame, arm: str, base: str = 'L1') -> pd.Series:
    """Daily double difference (arm_full - arm_rv) - (base_full - base_rv): negative when the
    richer information set helps the arm more than it helps the base (calendar-aware ladder v2,
    secondary family S2)."""
    return (daily[f'{arm}_full'] - daily[f'{arm}_rv']) - (daily[f'{base}_full'] - daily[f'{base}_rv'])
