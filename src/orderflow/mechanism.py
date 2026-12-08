"""Section 7 (mechanism) and Appendix C: why whole-bar BVC loses to a constant.

scale                  Table scale: standard deviation s of four estimators, their correlation rho
                       with the true share, 2 rho sd(y) and the implied slope rho sd(y) / s.
elasticity             Table elastic: within-coin slope of the log standard deviation of true and
                       estimated shares on the log number of trades per bar, with one-sided tests.
moderation             Tables moder and pooled: coin-day regressions of the loss differentials of
                       comparisons C-a to C-d on trades per bar and four other moderators (coin
                       fixed effects and pooled, Driscoll-Kraay standard errors), Holm over eight.
moderation_log_ratio   Table moderlog: C-c with the coin-day log ratio of MAEs as the dependent
                       variable.
volume_deciles         Table deciles: dispersion and MAE by decile of relative bar volume.

The three panel parts first check the stored estimates against runs/orderflow/accuracy.json
(panel.check_predictions) and share one pass of panel.collect.

    python -m orderflow.mechanism [part ...]   # writes / merges runs/orderflow/mechanism.json
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pandas as pd

from orderflow import bars as ob
from orderflow import evaluate as ev
from orderflow.common import PartResult, load_all, load_vpin_set, log, run_parts
from orderflow.panel import (
    COMPS,
    PANEL_CHOICES,
    RULES2,
    check_collected_mae,
    coef_table,
    coin_day_panel,
    collect_checked,
    driscoll_kraay,
    elasticity,
    fe_ols_cluster,
    p_one_sided,
)

B1_SERIES = ["y", "M4_bvc_t", "M10_bvc1m", "M12_bvc1m_cal", "M15_gbm_bvc1m"]
MIN_BARS_DAY = {"5min": 50, "1h": 12}
XVARS = ["x1", "x2", "x3", "x4", "x5"]
_DATA: dict[str, Any] = {}


def collected() -> dict[str, Any]:
    """The 5-minute and hourly test-coin bars of panel.collect, after panel.check_predictions (one
    pass per run)."""
    if not _DATA:
        _DATA.update(collect_checked("mechanism", list(RULES2), with_dev=False)[0])
    return _DATA


def scale() -> dict[str, Any]:
    res: dict[str, Any] = {}
    for rule in ob.RULES:
        p = load_all(rule)
        main_ = p[p["set"] == "main"]
        # worse than a constant iff sd(est) > 2 rho sd(y) under squared error
        y = main_["y"].to_numpy(float)
        sc = {}
        for m in ("M4_bvc_t", "M10_bvc1m", "M5_bvc_cal", "M12_bvc1m_cal"):
            e = main_[m].to_numpy(float)
            rho = float(np.corrcoef(e, y)[0, 1])
            sc[m] = {
                "sd_est": float(e.std()),
                "rho": rho,
                "two_rho_sd_y": 2 * rho * float(y.std()),
                "implied_slope": rho * float(y.std()) / float(e.std()),
            }
        res[rule] = sc
    return res


def elasticity_part() -> dict[str, Any]:
    return elasticity_results(collected())


def moderation() -> dict[str, Any]:
    return moderation_results(collected())


def moderation_log_ratio() -> tuple[dict[str, Any], dict[str, Any]]:
    data = collected()
    return log_ratio_results(data), check_collected_mae(data)


def volume_deciles() -> dict[str, Any]:
    return volume_decile_rows(load_vpin_set())


def elasticity_results(data: dict[str, Any]) -> dict[str, Any]:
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
            "elasticity",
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


def moderation_results(data: dict[str, Any]) -> dict[str, Any]:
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
                    "coef": coef_table(fe, XVARS),
                    "r2_within": fe["r2"],
                    "n_obs": fe["n"],
                    "n_days": fe["periods"],
                    "n_coins": s["n_coins"],
                },
                "pooled_dk": {
                    "coef": coef_table(po, ["const", *XVARS]),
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
                "moderation",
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


def log_ratio_results(data: dict[str, Any]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for rule in RULES2:
        g = data["main"][rule]
        p = coin_day_panel(g, data["daily"])
        y = g["y"].to_numpy(float)
        e = pd.DataFrame(
            {
                "symbol": g["symbol"].astype(str).to_numpy(),
                "date": g["date"].to_numpy(),
                "a": np.abs(g["M12_bvc1m_cal"].to_numpy(float) - y),
                "b": np.abs(g["M5_bvc_cal"].to_numpy(float) - y),
            }
        )
        m = e.groupby(["symbol", "date"]).agg(mae_a=("a", "mean"), mae_b=("b", "mean"))
        p = p.join(m)
        p["lr"] = 100.0 * np.log(p["mae_a"] / p["mae_b"])
        p = p.replace([np.inf, -np.inf], np.nan)
        p = p[p["n_bars"] >= MIN_BARS_DAY[rule]].dropna(subset=XVARS + list(COMPS) + ["lr"])
        raw = {x: {"mean": float(p[x].mean()), "sd": float(p[x].std(ddof=0))} for x in XVARS}
        Z = np.column_stack([(p[x] - raw[x]["mean"]) / raw[x]["sd"] for x in XVARS])
        ent = p.index.get_level_values("symbol").to_numpy()
        day = p.index.get_level_values("date").to_numpy()
        fe = driscoll_kraay(p["lr"].to_numpy(float), Z, day, entity=ent)
        res[rule] = {
            "n_coin_days": len(p),
            "n_coins": len(np.unique(ent)),
            "n_days": len(np.unique(day)),
            "mean_lr": float(p["lr"].mean()),
            "share_lr_negative": float((p["lr"] < 0).mean()),
            "fe_dk": {
                "coef": coef_table(fe, XVARS),
                "r2_within": fe["r2"],
                "n_obs": fe["n"],
            },
        }
    return res


def volume_decile_rows(preds: dict[str, pd.DataFrame]) -> dict[str, Any]:
    est = ["M4_bvc_t", "M5_bvc_cal", "M10_bvc1m", "M12_bvc1m_cal", "M15_gbm_bvc1m"]
    out = {}
    for rule in ("5min", "1h"):
        g = preds[rule]
        g = g[g["set"] == "main"]
        rv = g["volume"] / g.groupby("symbol")["volume"].transform("median")
        dec = pd.qcut(rv, 10, labels=False)
        rows = []
        for q, x in g.groupby(dec):
            r = {
                "decile": int(q) + 1,
                "n": len(x),
                "median_rel_volume": float(rv.loc[x.index].median()),
                "sd_y": float(x["y"].std()),
                "mean_abs_imb_y": float((2 * x["y"] - 1).abs().mean()),
            }
            for m in est:
                r[f"sd_{m}"] = float(x[m].std())
                r[f"mae_{m}"] = float((x[m] - x["y"]).abs().mean())
            rows.append(r)
        out[rule] = rows
    return out


CHOICES = {
    "common": PANEL_CHOICES["common"],
    "elasticity": {
        "groups": (
            "20 equal-frequency groups of the coin's test bars by n (rank with ties broken by time "
            "order; group = floor((rank-1)*20/N_coin)); cells with < 30 bars dropped; coins left "
            "with a single cell dropped from the regression (no within variation)."
        ),
        "regressor": (
            "cell mean of log n; dependent variable log of the cell standard deviation (ddof=1); "
            "cells with sd 0 would be dropped (counted in n_cells_sd_zero)."
        ),
        "se": "coin-clustered, factor G/(G-1); 95% interval gamma +- 1.96 se.",
        "test_gamma_M4_gt_gamma_y": (
            "slope of (log sd_M4 - log sd_y) on the cell mean of log n with coin fixed effects and "
            "coin-clustered SE (equals gamma_M4 - gamma_y with the covariance of the two "
            "estimates)."
        ),
        "holm": "over the four one-sided tests (gamma_y < 0 and gamma_M4 > gamma_y, 5min and 1h).",
        "robustness": (
            "relative volume = bar volume / median bar volume of the coin's test bars at the same "
            "scale (the decile definition of mechanism.volume_deciles); same cell rules; no tests."
        ),
    },
    "moderation": {
        "valid_bars": (
            "bars of the evaluation sample (pred2 main rows; no estimator is missing there); at "
            "least 50 per coin-day at 5 minutes, 12 at 1 hour."
        ),
        "d": "mean over the coin-day's bars of |A-y| - |B-y|, times 100 (percentage points).",
        "x1": (
            "log of the mean, over the coin-day's evaluated bars at the regression's own scale, of "
            "trades per bar (sum of the one-minute count)."
        ),
        "x2": (
            "log sqrt(sum of squared one-minute close-to-close log returns of the UTC day); the "
            "first minute of a day uses the last close before it; no return across gaps longer "
            "than one day (months missing from the archive)."
        ),
        "x3": "log(sum quote_volume / sum count) over all minutes of the UTC day.",
        "x4": (
            "share of the day's one-minute klines with volume > 0 whose close equals the open "
            "(minutes without volume excluded, their open/close carry no trade)."
        ),
        "x5": (
            "log(day quote volume / mean daily quote volume of the previous 30 calendar days), "
            "both from the one-minute files (sum of quote_volume per UTC day); days with zero or "
            "no minute data are empty; coin-days with fewer than 15 non-empty days among the "
            "previous 30 dropped. volume_ranks.csv was not usable: it holds the daily RANK (1 = "
            "largest) of trailing 30-day mean quote volume among coins listed >= 90 days "
            "(scripts/broad_universe_data.py volume_ranks), not quote volume, so the minute-data "
            "daily volume is used instead."
        ),
        "standardization": (
            "x1..x5 standardized (mean 0, sd ddof=0) on the final panel of each scale separately; "
            "x_raw reports the raw means and sds."
        ),
        "regression": (
            "joint regression of d on x1..x5; FE = within-coin demeaning, no constant; pooled = "
            "with constant; both with Driscoll-Kraay SE (driscoll_kraay(), 7 Bartlett lags, "
            "periods = sorted unique days in the panel, no small-sample factor)."
        ),
        "holm": (
            'a family of 8 coefficients ("comparison x scale"): beta1 of C-a, C-b, C-c, C-d at '
            "5min and 1h (FE specification). C-a (beta1 > 0) and C-c (beta1 < 0) are one-sided in "
            "the direction stated in Section 7; C-b and C-d have no stated direction, so their p "
            "is two-sided. Holm over these 8 is reported as p_holm; alt_p_holm_4_directional_only "
            "(Holm over the 4 directional tests only) is less conservative."
        ),
    },
}
PARTS: dict[str, Callable[[], PartResult]] = {
    "scale": scale,
    "elasticity": elasticity_part,
    "moderation": moderation,
    "moderation_log_ratio": moderation_log_ratio,
    "volume_deciles": volume_deciles,
}


def main(parts: list[str]) -> None:
    run_parts(
        "mechanism",
        PARTS,
        parts,
        CHOICES,
        cleaned=("elasticity", "moderation", "moderation_log_ratio"),
    )


if __name__ == "__main__":
    main(sys.argv[1:] or list(PARTS))
