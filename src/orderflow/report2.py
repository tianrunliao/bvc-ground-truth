"""Post-review evaluation (plan section "审稿后的修订计划", 2026-12-02 07:08Z). Descriptive and
comparative analyses R1-R7 on the predictions written by `python3 -m orderflow.run predict2`."""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from orderflow import bars as ob
from orderflow import downstream as ds
from orderflow import evaluate as ev
from orderflow.run import NN_RULES, OUT

METHODS2 = [
    "M0_const",
    "M0b_median",
    "M1_tick",
    "M1c_tick_cal",
    "M2_clv",
    "M2c_clv_cal",
    "M3_bvc_normal",
    "M3c_bvcn_cal",
    "M4_bvc_t",
    "M4b_bvc_tfit",
    "M4c_bvc_tfine",
    "M5_bvc_cal",
    "M10_bvc1m",
    "M11_bvc1m_normal",
    "M12_bvc1m_cal",
    "M13_ols",
    "M6_gbm",
    "M14_ols_bvc1m",
    "M15_gbm_bvc1m",
    "M7_mlp",
    "M8_lstm",
    "M9_mamba",
    "M16_intra_lstm",
    "M17_intra_mamba",
]
CONSTANT = {"M0_const", "M0b_median"}
ALL = ob.RULES
COMPARISONS = [
    ("C1", "M12_bvc1m_cal", "M5_bvc_cal", ALL, False),
    ("C2", "M10_bvc1m", "M0b_median", ALL, False),
    ("C3", "M4_bvc_t", "M0b_median", ALL, False),
    ("C3b", "M5_bvc_cal", "M4c_bvc_tfine", ALL, False),
    ("C4", "M15_gbm_bvc1m", "M12_bvc1m_cal", ALL, False),
    ("C5", "M14_ols_bvc1m", "M12_bvc1m_cal", ALL, False),
    ("C6", "M15_gbm_bvc1m", "M14_ols_bvc1m", ALL, False),
    ("C7", "M6_gbm", "M13_ols", ALL, False),
    ("C8", "M6_gbm", "M12_bvc1m_cal", ALL, False),
    ("C9", "M9_mamba", "M6_gbm", NN_RULES, False),
    ("C10", "M17_intra_mamba", "M12_bvc1m_cal", ("1h",), True),
    ("C11", "M17_intra_mamba", "M15_gbm_bvc1m", ("1h",), True),
    ("C12", "M16_intra_lstm", "M15_gbm_bvc1m", ("1h",), True),
]
VPIN_SET = [
    "y",
    "M4_bvc_t",
    "M5_bvc_cal",
    "M6_gbm",
    "M9_mamba",
    "M10_bvc1m",
    "M12_bvc1m_cal",
    "M15_gbm_bvc1m",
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
MIN_DAYS = 30


def load(rule: str) -> pd.DataFrame:
    # glob.glob kept: unlike Path.glob it skips dotfiles (e.g. macOS "._*.parquet" metadata files)
    pattern = os.path.join(OUT, f"pred2_{rule}", "*.parquet")  # noqa: PTH118
    return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(pattern))])  # noqa: PTH207


def metric_row(g: pd.DataFrame, m: str) -> dict[str, Any]:
    p, y = g[m].to_numpy(float), g["y"].to_numpy(float)
    mse = float(((p - y) ** 2).mean())
    row: dict[str, Any] = {
        "mae": float(np.abs(p - y).mean()),
        "mse": mse,
        "r2": 1 - mse / float(y.var()),
        "corr": float(np.corrcoef(p, y)[0, 1]) if p.std() > 0 else None,
        "vw_mae": ev.weighted_mae(p, y, g["volume"]),
        "bias": float((p - y).mean()),
        "sd": float(p.std()),
    }
    if m not in CONSTANT:
        side = y != 0.5
        row["dir_acc"] = float(((p[side] > 0.5) == (y[side] > 0.5)).mean())
    return row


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


def main() -> None:
    res: dict[str, Any] = {
        "metrics": {},
        "comparisons": {},
        "seeds": {},
        "scale": {},
        "flow_return": {},
        "vpin": {},
    }
    preds: dict[str, pd.DataFrame] = {}
    for rule in ob.RULES:
        p = load(rule)
        preds[rule] = p
        main_ = p[p["set"] == "main"]
        days = main_.groupby("symbol")["date"].nunique()
        long_symbols = set(days[days >= MIN_DAYS].index)
        cols = [m for m in METHODS2 if m in p.columns]
        res["metrics"][rule] = {
            "n_rows": len(main_),
            "n_symbols": int(main_["symbol"].nunique()),
            "n_symbols_30d": len(long_symbols),
            "base_rate_y_below_half": float((main_["y"] < 0.5).mean()),
            "sd_y": float(main_["y"].std()),
            **{
                m: metric_row(main_, m)
                for m in cols
                if m not in ("M16_intra_lstm", "M17_intra_mamba")
            },
        }
        if rule == "1h":
            sub = main_[main_["full60"]]
            res["metrics"]["1h_full60"] = {
                "n_rows": len(sub),
                **{m: metric_row(sub, m) for m in cols},
            }
        for name, a, b, rules, full60 in COMPARISONS:
            if rule in rules:
                g = main_[main_["full60"]] if full60 else main_
                res["comparisons"][f"{name}_{rule}_{a}_vs_{b}"] = compare(g, a, b, long_symbols)
        # per-seed MAE of the networks (revision R3)
        seeds: dict[str, Any] = {}
        for col in ("M7_mlp", "M8_lstm", "M9_mamba", "M16_intra_lstm", "M17_intra_mamba"):
            sc = [c for c in p.columns if c.startswith(col + "_s")]
            if sc:
                g = main_[main_["full60"]] if col.startswith("M1") and "intra" in col else main_
                maes = [float((g[c] - g["y"]).abs().mean()) for c in sc]
                seeds[col] = {
                    "per_seed": maes,
                    "mean": float(np.mean(maes)),
                    "sd": float(np.std(maes, ddof=1)),
                    "ensemble": float((g[col] - g["y"]).abs().mean()),
                }
        if seeds:
            seeds["M6_gbm_single"] = float((main_["M6_gbm"] - main_["y"]).abs().mean())
            seeds["M15_gbm_bvc1m_single"] = float(
                (main_["M15_gbm_bvc1m"] - main_["y"]).abs().mean()
            )
            res["seeds"][rule] = seeds
        # scale arithmetic (revision R2): worse than a constant iff sd(est) > 2 rho sd(y) under
        # squared error
        y = main_["y"].to_numpy(float)
        scale = {}
        for m in ("M4_bvc_t", "M10_bvc1m", "M5_bvc_cal", "M12_bvc1m_cal"):
            e = main_[m].to_numpy(float)
            rho = float(np.corrcoef(e, y)[0, 1])
            scale[m] = {
                "sd_est": float(e.std()),
                "rho": rho,
                "two_rho_sd_y": 2 * rho * float(y.std()),
                "implied_slope": rho * float(y.std()) / float(e.std()),
            }
        res["scale"][rule] = scale
        # flow-return circularity (revision R6)
        if rule in NN_RULES:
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
            res["flow_return"][rule] = fr
    res["vpin"] = vpin_analysis(preds["5min"][preds["5min"]["set"] == "main"])
    with (Path(OUT) / "report2.json").open("w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(dict(res["comparisons"].items()), indent=0)[:3000])


def vpin_analysis(g: pd.DataFrame) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    days = g.groupby("symbol")["date"].nunique()
    rows: list[dict[str, Any]] = []
    for s, x in g.groupby("symbol"):
        if days[s] < MIN_DAYS:
            continue
        x = x.sort_index()
        x = x[x["bucket"].notna() & (x["bucket"] > 0)]
        if len(x) < 2000:
            continue
        sh = {m: x[m].to_numpy() for m in VPIN_SET}
        sh["plc_y"] = rng.permutation(sh["y"])
        sh["plc_M9"] = rng.permutation(sh["M9_mamba"])
        sh["plc_M4"] = rng.permutation(sh["M4_bvc_t"])
        dates = x["date"].to_numpy()
        ud = np.unique(dates)
        perm = dict(zip(ud, rng.permutation(ud), strict=True))  # day blocks moved as a whole
        order = np.argsort(np.array([perm[d] for d in dates]), kind="stable")
        sh["plc_y_day"] = sh["y"][order]
        vol, bsize = x["volume"].to_numpy(), x["bucket"].to_numpy()
        roll, bucket = ds.vpin_detail(vol, sh, bsize)
        if len(roll) < 100:
            continue
        r: dict[str, Any] = {"symbol": s}
        t = roll["y"]
        resid_t = t - np.polyval(np.polyfit(roll["vc"], t, 1), roll["vc"])
        for m in sh:
            if m == "y":
                continue
            e = roll[m]
            r[f"corr_{m}"] = t.corr(e)
            r[f"corr_nonoverlap_{m}"] = t.iloc[::50].corr(e.iloc[::50])
            resid_e = e - np.polyval(np.polyfit(roll["vc"], e, 1), roll["vc"])
            r[f"pcorr_{m}"] = float(np.corrcoef(resid_t, resid_e)[0, 1])
            r[f"bias_{m}"] = float((e - t).mean())
            r[f"bucket_mae_{m}"] = float(np.abs(bucket[m] - bucket["y"]).mean())
            r[f"level_{m}"] = float(e.mean())
        r["corr_vc_true"] = t.corr(roll["vc"])
        r["level_y"] = float(t.mean())
        # reset buckets at universe gaps (robustness, revision R5)
        seg = np.r_[0, np.cumsum(np.diff(dates.astype("datetime64[D]").astype(np.int64)) > 1)]
        parts: list[pd.DataFrame] = []
        for k in np.unique(seg):
            mk = seg == k
            if mk.sum() < 500:
                continue
            rr, _ = ds.vpin_detail(vol[mk], {m: sh[m][mk] for m in VPIN_SET}, bsize[mk])
            parts.append(rr)
        if parts:
            pr = pd.concat(parts)
            if len(pr) >= 100:
                for m in VPIN_SET[1:]:
                    r[f"corr_reset_{m}"] = pr["y"].corr(pr[m])
        rows.append(r)
    d = pd.DataFrame(rows).set_index("symbol")
    out: dict[str, Any] = {
        "n_symbols": len(d),
        "true_level_mean": float(d["level_y"].mean()),
        "corr_vc_true_mean": float(d["corr_vc_true"].mean()),
    }
    for m in [*VPIN_SET[1:], "plc_y", "plc_M9", "plc_M4", "plc_y_day"]:
        o = {
            k: float(d[f"{k}_{m}"].mean())
            for k in ("corr", "corr_nonoverlap", "pcorr", "bias", "bucket_mae")
        }
        o["corr_median"] = float(d[f"corr_{m}"].median())
        o["cross_symbol_level_corr"] = float(d[f"level_{m}"].corr(d["level_y"]))
        if f"corr_reset_{m}" in d:
            o["corr_reset_mean"] = float(d[f"corr_reset_{m}"].mean())
        out[m] = o
    for a, b in (
        ("M9_mamba", "M10_bvc1m"),
        ("M9_mamba", "M12_bvc1m_cal"),
        ("M15_gbm_bvc1m", "M12_bvc1m_cal"),
        ("M12_bvc1m_cal", "M5_bvc_cal"),
        ("M9_mamba", "M6_gbm"),
        ("M6_gbm", "M5_bvc_cal"),
    ):
        for k in ("corr", "pcorr"):
            diff = d[f"{k}_{a}"] - d[f"{k}_{b}"]
            out[f"{k}_{a}_minus_{b}"] = {
                "share_positive": float((diff > 0).mean()),
                "median": float(diff.median()),
            }
    d.to_csv(Path(OUT) / "vpin2_by_symbol.csv")
    return out


if __name__ == "__main__":
    main()
