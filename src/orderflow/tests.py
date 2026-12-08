"""Section 5.2 and Appendices B and C: one-sided tests of the daily MAE differentials.

one_sided   the twelve tests of Table tests on the first-stage estimates (runs/orderflow/pred_*):
            calibrated whole-bar BVC against whole-bar BVC and LightGBM on bar features against
            calibrated whole-bar BVC at every bar size, and the LSTM and the Mamba-style block
            against LightGBM for 5-minute and hourly bars, with Holm adjustment over the twelve.
fitted_df   calibrated whole-bar BVC and LightGBM against whole-bar BVC with degrees of freedom
            fitted on the training coins (first stage, not adjusted).
pairwise    the 41 comparisons of Table pairwise on the second-stage estimates
            (runs/orderflow/pred2_*), with block-bootstrap intervals, volume-weighted reductions,
            coin win shares and reductions by year.

    python -m orderflow.tests [one_sided fitted_df pairwise]   # writes runs/orderflow/tests.json
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import pandas as pd

from orderflow import bars as ob
from orderflow import evaluate as ev
from orderflow.common import MIN_DAYS, PartResult, load_all, load_first_stage, run_parts
from orderflow.run import NN_RULES

ONE_SIDED = (
    [(r, "M5_bvc_cal", "M4_bvc_t") for r in ob.RULES]
    + [(r, "M6_gbm", "M5_bvc_cal") for r in ob.RULES]
    + [(r, m, "M6_gbm") for r in NN_RULES for m in ("M8_lstm", "M9_mamba")]
)
FITTED_DF = [(r, a, "M4b_bvc_tfit") for r in ob.RULES for a in ("M5_bvc_cal", "M6_gbm")]
ALL = ob.RULES
PAIRWISE = [
    ("M12_bvc1m_cal", "M5_bvc_cal", ALL, False),
    ("M10_bvc1m", "M0b_median", ALL, False),
    ("M4_bvc_t", "M0b_median", ALL, False),
    ("M5_bvc_cal", "M4c_bvc_tfine", ALL, False),
    ("M15_gbm_bvc1m", "M12_bvc1m_cal", ALL, False),
    ("M14_ols_bvc1m", "M12_bvc1m_cal", ALL, False),
    ("M15_gbm_bvc1m", "M14_ols_bvc1m", ALL, False),
    ("M6_gbm", "M13_ols", ALL, False),
    ("M6_gbm", "M12_bvc1m_cal", ALL, False),
    ("M9_mamba", "M6_gbm", NN_RULES, False),
    ("M17_intra_mamba", "M12_bvc1m_cal", ("1h",), True),
    ("M17_intra_mamba", "M15_gbm_bvc1m", ("1h",), True),
    ("M16_intra_lstm", "M15_gbm_bvc1m", ("1h",), True),
]


def first_stage() -> dict[str, pd.DataFrame]:
    """First-stage estimates of every bar size, rows with an estimate of the constant."""
    preds: dict[str, pd.DataFrame] = {}
    for rule in ob.RULES:
        p = load_first_stage(rule)
        p = p[p["M0_const"].notna()]
        preds[rule] = p
    return preds


def one_sided() -> dict[str, Any]:
    preds = first_stage()
    res: dict[str, Any] = {}
    pvals: dict[str, float] = {}
    for rule, a, b in ONE_SIDED:
        g = preds[rule][preds[rule]["set"] == "main"]
        ea, eb = (g[a] - g["y"]).abs().to_numpy(), (g[b] - g["y"]).abs().to_numpy()
        d = ev.daily_differential(ea, eb, g["date"], g["symbol"])
        r = ev.one_sided_less(d)
        r["mae_a"], r["mae_b"] = float(ea.mean()), float(eb.mean())
        r["pct_reduction"] = float(1 - ea.mean() / eb.mean())
        r["symbol_win_share"] = ev.symbol_win_share(ea, eb, g["symbol"])
        key = f"{rule}_{a}_vs_{b}"
        res[key] = r
        pvals[key] = r["p_one_sided"]
    for k, p_adj in ev.holm(pvals).items():
        res[k]["p_holm"] = p_adj
        res[k]["reject_5pct"] = bool(p_adj < 0.05)
    return res


def fitted_df() -> dict[str, Any]:
    preds = first_stage()
    res: dict[str, Any] = {}
    for rule, a, b in FITTED_DF:
        g = preds[rule][preds[rule]["set"] == "main"]
        ea, eb = (g[a] - g["y"]).abs().to_numpy(), (g[b] - g["y"]).abs().to_numpy()
        r = ev.one_sided_less(ev.daily_differential(ea, eb, g["date"], g["symbol"]))
        r.update(
            {
                "mae_a": float(ea.mean()),
                "mae_b": float(eb.mean()),
                "pct_reduction": float(1 - ea.mean() / eb.mean()),
                "symbol_win_share": ev.symbol_win_share(ea, eb, g["symbol"]),
            }
        )
        res[f"{rule}_{a}_vs_{b}"] = r
    return res


def compare(g: pd.DataFrame, a: str, b: str, long_symbols: set[str]) -> dict[str, Any]:
    ea, eb = (g[a] - g["y"]).abs().to_numpy(), (g[b] - g["y"]).abs().to_numpy()
    r = ev.one_sided_less(ev.daily_differential(ea, eb, g["date"], g["symbol"]))
    lo, hi = ev.block_bootstrap_reduction(ea, eb, g["date"])
    keep = g["symbol"].isin(long_symbols).to_numpy()
    years = pd.DatetimeIndex(g["date"]).year
    r.update(
        {
            "mae_a": float(ea.mean()),
            "mae_b": float(eb.mean()),
            "pct_reduction": float(1 - ea.mean() / eb.mean()),
            "ci95": [lo, hi],
            "vw_reduction": float(
                1
                - ev.weighted_mae(g[a], g["y"], g["volume"])
                / ev.weighted_mae(g[b], g["y"], g["volume"])
            ),
            "symbol_win_share_30d": ev.symbol_win_share(
                ea[keep], eb[keep], g["symbol"].to_numpy()[keep]
            ),
            "by_year": {
                int(y): float(1 - ea[years == y].mean() / eb[years == y].mean())
                for y in sorted(set(years))
            },
        }
    )
    return r


def pairwise() -> dict[str, Any]:
    res: dict[str, Any] = {}
    for rule in ob.RULES:
        p = load_all(rule)
        main_ = p[p["set"] == "main"]
        days = main_.groupby("symbol")["date"].nunique()
        long_symbols = set(days[days >= MIN_DAYS].index)
        for a, b, rules, full60 in PAIRWISE:
            if rule in rules:
                g = main_[main_["full60"]] if full60 else main_
                res[f"{rule}_{a}_vs_{b}"] = compare(g, a, b, long_symbols)
    return res


PARTS: dict[str, Callable[[], PartResult]] = {
    "one_sided": one_sided,
    "fitted_df": fitted_df,
    "pairwise": pairwise,
}


def main(parts: list[str]) -> None:
    run_parts("tests", PARTS, parts, {})


if __name__ == "__main__":
    main(sys.argv[1:] or list(PARTS))
