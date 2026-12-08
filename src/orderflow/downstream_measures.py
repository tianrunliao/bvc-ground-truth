"""Section 11: downstream measures built from estimated shares.

daily_order_imbalance_5min   daily order imbalance 2 sum(s v) / sum(v) - 1 from 5-minute bars of the
                             first-stage estimates (runs/orderflow/pred_5min): pooled and mean
                             within-coin correlation with the true imbalance, MAE and bias.
daily_order_imbalance        the same from the second-stage estimates (the numbers of Section 11).
signed_volume                regression of the bar return on signed relative volume, true against
                             estimated shares.
flow_return                  slope, R2 and correlation of the standardized bar return on the
                             estimated order imbalance 2 s - 1 (5-minute and hourly bars).

    python -m orderflow.downstream_measures [part ...]   # writes downstream_measures.json
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from orderflow import bars as ob
from orderflow import downstream as ds
from orderflow.common import (
    MIN_DAYS,
    PartResult,
    _vbar,
    load_all,
    load_first_stage,
    load_key_rows,
    run_parts,
)
from orderflow.run import METHODS, NN_RULES

OI_SET = [
    "M4_bvc_t",
    "M5_bvc_cal",
    "M10_bvc1m",
    "M12_bvc1m_cal",
    "M6_gbm",
    "M15_gbm_bvc1m",
    "M9_mamba",
]
FLOW_SET = [
    "y",
    "M4_bvc_t",
    "M5_bvc_cal",
    "M10_bvc1m",
    "M12_bvc1m_cal",
    "M15_gbm_bvc1m",
    "M9_mamba",
]


def daily_oi_summary(g: pd.DataFrame) -> dict[str, Any]:
    days = g.groupby("symbol")["date"].nunique()
    g = g[g["symbol"].isin(days[days >= MIN_DAYS].index)]
    oi = {m: ds.daily_oi(g[m], g["volume"], g["date"], g["symbol"]) for m in ["y", *OI_SET]}
    d = pd.DataFrame(oi)
    out: dict[str, Any] = {}
    for m in OI_SET:
        # B023: apply calls the lambda within this iteration (a default-argument binding of m
        # defeats mypy's lambda inference against the pandas-stubs signature of apply)
        per = d.groupby(level="symbol").apply(lambda x: x["y"].corr(x[m]))  # noqa: B023
        out[m] = {
            "within_coin_corr_mean": float(per.mean()),
            "within_coin_corr_median": float(per.median()),
            "mae": float((d[m] - d["y"]).abs().mean()),
        }
    out["n_symbols"] = int(d.index.get_level_values("symbol").nunique())
    return out


def signed_volume_stats(preds: dict[str, pd.DataFrame]) -> dict[str, Any]:
    out = {}
    for rule in ("5min", "1h"):
        g = preds[rule]
        g = g[g["set"] == "main"].sort_values(["symbol", "open_time"])
        rel = (g["volume"] / _vbar(g, rule)).to_numpy(float)
        z = g["z"].to_numpy(float).clip(-5, 5)
        ok = np.isfinite(rel) & np.isfinite(z)
        fr: dict[str, Any] = {"n": int(ok.sum())}
        for m in FLOW_SET:
            x = ((2 * g[m].to_numpy(float) - 1) * rel)[ok]
            A = np.column_stack([np.ones(ok.sum()), x])
            coef, *_ = np.linalg.lstsq(A, z[ok], rcond=None)
            resid = z[ok] - A @ coef
            fr[m] = {"slope": float(coef[1]), "r2": float(1 - resid.var() / z[ok].var())}
        out[rule] = fr
    return out


def daily_order_imbalance_5min() -> dict[str, Any]:
    p = load_first_stage("5min")
    p = p[p["M0_const"].notna()]
    # daily order imbalance from 5-minute bars, main set
    g = p[p["set"] == "main"]
    true_oi = ds.daily_oi(g["y"], g["volume"], g["date"], g["symbol"])
    d1 = {}
    for m in [c for c in METHODS if c in g.columns and c != "M0_const"]:
        oi = ds.daily_oi(g[m], g["volume"], g["date"], g["symbol"])
        within = (
            pd.concat({"t": true_oi, "e": oi}, axis=1)
            .groupby(level="symbol")
            .apply(lambda x: x["t"].corr(x["e"]) if len(x) >= 30 else np.nan)
        )
        d1[m] = {
            "corr_pooled": float(true_oi.corr(oi)),
            "corr_within_symbol_mean": float(within.mean()),
            "mae": float((oi - true_oi).abs().mean()),
            "bias": float((oi - true_oi).mean()),
        }
    return d1


def daily_order_imbalance() -> dict[str, Any]:
    g = load_key_rows()["5min"]
    return daily_oi_summary(g[g["set"] == "main"])


def signed_volume() -> dict[str, Any]:
    return signed_volume_stats(load_key_rows())


def flow_return() -> dict[str, Any]:
    res: dict[str, Any] = {}
    for rule in ob.RULES:
        if rule in NN_RULES:
            p = load_all(rule)
            main_ = p[p["set"] == "main"]
            z = main_["z"].to_numpy(float)
            fr = {}
            for m in FLOW_SET:
                q = 2 * main_[m].to_numpy(float) - 1
                A = np.column_stack([np.ones(len(q)), q])
                coef, *_ = np.linalg.lstsq(A, z, rcond=None)
                resid = z - A @ coef
                fr[m] = {
                    "slope": float(coef[1]),
                    "r2": float(1 - resid.var() / z.var()),
                    "corr": float(np.corrcoef(q, z)[0, 1]),
                }
            res[rule] = fr
    return res


PARTS: dict[str, Callable[[], PartResult]] = {
    "daily_order_imbalance_5min": daily_order_imbalance_5min,
    "daily_order_imbalance": daily_order_imbalance,
    "signed_volume": signed_volume,
    "flow_return": flow_return,
}


def main(parts: list[str]) -> None:
    run_parts("downstream_measures", PARTS, parts, {})


if __name__ == "__main__":
    main(sys.argv[1:] or list(PARTS))
