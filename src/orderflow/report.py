"""Pre-registered evaluation of the predictions written by orderflow.run predict (plan
sections 7-9)."""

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
from orderflow.run import METHODS, NN_RULES, OUT

HYPOTHESES = (
    [("H1", r, "M5_bvc_cal", "M4_bvc_t") for r in ob.RULES]
    + [("H2", r, "M6_gbm", "M5_bvc_cal") for r in ob.RULES]
    + [("H3", r, m, "M6_gbm") for r in NN_RULES for m in ("M8_lstm", "M9_mamba")]
)
VPIN_METHODS = ["y", "M4_bvc_t", "M5_bvc_cal", "M6_gbm", "M9_mamba"]
SECONDARY = [("S", r, a, "M4b_bvc_tfit") for r in ob.RULES for a in ("M5_bvc_cal", "M6_gbm")]


def load(rule: str) -> pd.DataFrame:
    # glob.glob kept: unlike Path.glob it skips dotfiles (e.g. macOS "._*.parquet" metadata files)
    files = sorted(glob.glob(os.path.join(OUT, f"pred_{rule}", "*.parquet")))  # noqa: PTH118, PTH207
    return pd.concat([pd.read_parquet(f) for f in files])


def main() -> None:
    res: dict[str, Any] = {"metrics": {}, "tests": {}, "downstream": {}}
    preds: dict[str, pd.DataFrame] = {}
    for rule in ob.RULES:
        p = load(rule)
        p = p[p["M0_const"].notna()]
        preds[rule] = p
        cols = [m for m in METHODS if m in p.columns]
        res["metrics"][rule] = {
            s: {m: ev.metrics(g[m], g["y"]) for m in cols}
            | {"n_symbols": int(g["symbol"].nunique())}
            for s, g in p.groupby("set")
        }
    pvals: dict[str, float] = {}
    for h, rule, a, b in HYPOTHESES:
        g = preds[rule][preds[rule]["set"] == "main"]
        ea, eb = (g[a] - g["y"]).abs().to_numpy(), (g[b] - g["y"]).abs().to_numpy()
        d = ev.daily_differential(ea, eb, g["date"], g["symbol"])
        r = ev.one_sided_less(d)
        r["mae_a"], r["mae_b"] = float(ea.mean()), float(eb.mean())
        r["pct_reduction"] = float(1 - ea.mean() / eb.mean())
        r["symbol_win_share"] = ev.symbol_win_share(ea, eb, g["symbol"])
        key = f"{h}_{rule}_{a}_vs_{b}"
        res["tests"][key] = r
        pvals[key] = r["p_one_sided"]
    for _h, rule, a, b in SECONDARY:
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
        res.setdefault("secondary", {})[f"{rule}_{a}_vs_{b}"] = r
    for k, p_adj in ev.holm(pvals).items():
        res["tests"][k]["p_holm"] = p_adj
        res["tests"][k]["reject_5pct"] = bool(p_adj < 0.05)
        res["tests"][k]["economically_small"] = bool(res["tests"][k]["pct_reduction"] < 0.02)
    # D1 daily order imbalance from 5-minute bars, main set
    g = preds["5min"][preds["5min"]["set"] == "main"]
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
    res["downstream"]["daily_oi_5min"] = d1
    # D2 VPIN on 5-minute bars, main set
    corr: dict[str, list[float]] = {m: [] for m in VPIN_METHODS[1:]}
    bias: dict[str, list[float]] = {m: [] for m in VPIN_METHODS[1:]}
    level_true: list[float] = []
    for _s, x in g.groupby("symbol"):
        x = x.sort_index()
        x = x[x["bucket"].notna() & (x["bucket"] > 0)]
        if len(x) < 2000 or not all(m in x for m in VPIN_METHODS[1:]):
            continue
        v = ds.vpin(
            x["volume"].to_numpy(),
            {m: x[m].to_numpy() for m in VPIN_METHODS},
            x["bucket"].to_numpy(),
        )
        if len(v) < 100:
            continue
        level_true.append(v["y"].mean())
        for m in VPIN_METHODS[1:]:
            corr[m].append(v["y"].corr(v[m]))
            bias[m].append((v[m] - v["y"]).mean())
    res["downstream"]["vpin_5min"] = {
        "n_symbols": len(level_true),
        "true_mean_level": float(np.mean(level_true)),
        **{
            m: {"corr_mean": float(np.nanmean(corr[m])), "bias_mean": float(np.mean(bias[m]))}
            for m in VPIN_METHODS[1:]
        },
    }
    with (Path(OUT) / "report.json").open("w") as fh:
        json.dump(res, fh, indent=1)
    lines = [
        "# orderflow report",
        "",
        "## Tests (main set, Holm over 12)",
        "",
        "| test | MAE a | MAE b | reduction | t | p Holm | symbol win share |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, r in res["tests"].items():
        lines.append(
            f"| {k} | {r['mae_a']:.4f} | {r['mae_b']:.4f} | {r['pct_reduction']:.1%} "
            f"| {r['t']:.2f} | {r['p_holm']:.2g} | {r['symbol_win_share']:.2f} |"
        )
    for rule in ob.RULES:
        for s, mm in res["metrics"][rule].items():
            lines += [
                "",
                f"## {rule}, {s} set ({mm['n_symbols']} symbols)",
                "",
                "| method | MAE | corr | direction | bias |",
                "|---|---|---|---|---|",
            ]
            for m in METHODS:
                if m in mm:
                    x = mm[m]
                    lines.append(
                        f"| {m} | {x['mae']:.4f} | {x['corr']:.3f} | {x['dir_acc']:.3f} "
                        f"| {x['bias']:+.4f} |"
                    )
    (Path(OUT) / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    main()
