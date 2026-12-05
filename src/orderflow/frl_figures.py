"""Figures for the Finance Research Letters draft on ideas/06 (first version 2026-12-02; revised
after the referee report of the draft, same day; restyled 2026-12-04 for the elsarticle layout).
Reads runs/orderflow/report2.json and report3.json; computes nothing new.
Figure 1: out-of-sample R^2 (1 - MSE/Var(y)) by bar size for whole-bar BVC t(0.25) and calibrated,
one-minute BVC aggregated without calibration (t(0.25) and normal), and LightGBM with the one-minute
BVC as a feature, against the training-median constant (R^2 = 0 reference line). Values below the
cutoff are drawn in a band at the lower edge and labelled.
Figure 2: VPIN with equal-volume buckets (report3 A1): within-coin correlation with true VPIN (open)
and partial correlation controlling for volume concentration (filled), against the ranges spanned
by the placebo estimators.
Style: sans-serif, three categorical hues by estimator family (dataviz default palette slots 1, 2
and 7, checked with validate_palette.js in light mode); uncalibrated or normal variants are dashed
with open markers, so the figures stay readable in greyscale. Width 5.4 in, the elsarticle preprint
text width (390 pt). Writes PDF and PNG to paper/frl_figures/; the paper's Figures 1 and 2 are
written by orderflow.jfm_figures (Figure 1 with fig1_r2 of this module).
Usage: python -m orderflow.frl_figures"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[2]
REPORT = REPO / "runs/orderflow/report2.json"
REPORT3 = REPO / "runs/orderflow/report3.json"
FIG = REPO / "paper" / "frl_figures"

BLUE, ORANGE, VIOLET = "#257de0", "#f47230", "#6a4ce2"  # one-minute BVC, whole-bar BVC, learned
TXT, TXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
WIDTH = 5.4
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.edgecolor": "#bdbdbd",
        "axes.linewidth": 0.6,
        "axes.labelcolor": TXT,
        "xtick.color": TXT2,
        "ytick.color": TXT2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)

RULES = ["5min", "15min", "1h", "1d"]
RULE_LABEL = ["5 min", "15 min", "1 hour", "1 day"]


def save(fig: Figure, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig1_r2(rep: dict[str, Any]) -> dict[str, dict[str, float]]:
    spec = [
        ("M10_bvc1m", "One-minute BVC, $t$(0.25)", BLUE, "-", "o"),
        ("M11_bvc1m_normal", "One-minute BVC, normal", BLUE, (0, (4, 2)), "o"),
        ("M4_bvc_t", "Whole-bar BVC, $t$(0.25)", ORANGE, "-", "s"),
        ("M5_bvc_cal", "Whole-bar BVC, calibrated", ORANGE, (0, (4, 2)), "s"),
        ("M15_gbm_bvc1m", "LightGBM + one-minute BVC", VIOLET, "-", "D"),
    ]
    lo, hi = -1.25, 0.55  # lo: cutoff; values below it are drawn in the band [bottom, lo]
    bottom, band_y = lo - 0.17, lo - 0.085
    x = np.arange(len(RULES))
    fig, ax = plt.subplots(figsize=(WIDTH, 2.75))
    ax.axhspan(bottom, lo, color="#f4f4f4", lw=0, zorder=0)
    ax.text(
        -0.2,
        band_y,
        f"below ${lo:.2f}$, value shown",
        color=TXT2,
        fontsize=6.5,
        va="center",
        ha="left",
    )
    ax.axhline(0, color=REF, lw=1, zorder=1)
    ax.text(
        3.35, 0.02, "training-median constant", color=TXT2, fontsize=6.5, va="bottom", ha="right"
    )
    used: dict[str, dict[str, float]] = {}
    for key, lab, col, ls, mk in spec:
        r2 = np.array([rep["metrics"][r][key]["r2"] for r in RULES])
        used[key] = dict(zip(RULES, r2.round(4).tolist(), strict=True))
        shown = np.where(r2 < lo, band_y, r2)
        solid = ls == "-"
        ax.plot(
            x,
            shown,
            color=col,
            ls=ls,
            lw=1.6,
            zorder=3,
            label=lab,
            marker=mk,
            ms=5,
            mfc=col if solid else "white",
            mec=col,
            mew=1.3,
        )
        for i, v in enumerate(r2):
            if v < lo:
                ax.annotate(
                    f"{v:.1f}",
                    (x[i], band_y),
                    xytext=(0, 5),
                    textcoords="offset points",
                    fontsize=6.5,
                    color=TXT,
                    va="bottom",
                    ha="center",
                )
    ax.set_xticks(x, RULE_LABEL)
    ax.set_xlim(-0.25, len(RULES) - 0.6)
    ax.set_ylim(bottom, hi)
    ax.set_yticks([-1, -0.5, 0, 0.5])
    ax.set_ylabel("Out-of-sample $R^2$ of taker-buy share")
    ax.set_xlabel("Bar size")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=3,
        fontsize=7,
        handlelength=2.6,
        columnspacing=1.4,
    )
    save(fig, "fig1_r2_by_bar_size")
    return used


def fig2_vpin(
    rep3: dict[str, Any],
    groups: list[tuple[str, list[tuple[str, str]]]] | None = None,
    v_extra: dict[str, Any] | None = None,
    height: float = 2.9,
) -> dict[str, Any]:
    """groups / v_extra / height: used by orderflow.jfm_figures (JFM version adds normal whole-bar
    BVC); the defaults reproduce the FRL figure."""
    v = dict(rep3["A1_vpin_equal"])
    v.update(v_extra or {})
    groups = groups or [
        ("Whole-bar", [("M4_bvc_t", "BVC $t$(0.25)"), ("M5_bvc_cal", "BVC, calibrated")]),
        ("One-minute", [("M10_bvc1m", "BVC $t$(0.25)"), ("M12_bvc1m_cal", "BVC, calibrated")]),
        (
            "Learned",
            [
                ("M6_gbm", "LightGBM, bar features"),
                ("M9_mamba", "Mamba-style block, 32 bars"),
                ("M15_gbm_bvc1m", "LightGBM + one-min. BVC"),
            ],
        ),
    ]
    plc = ["plc_y", "plc_M9", "plc_M4", "plc_y_day"]
    c_lo, c_hi = min(v[p]["corr"] for p in plc), max(v[p]["corr"] for p in plc)
    p_lo, p_hi = min(v[p]["pcorr"] for p in plc), max(v[p]["pcorr"] for p in plc)
    rows, yl, heads, seps, y = [], [], [], [], 0.0
    for g, items in groups:
        heads.append((g, y))
        for k, lab in items:
            rows.append((k, lab))
            yl.append(y)
            y += 1
        seps.append(y - 0.2)
        y += 0.6
    ys = np.array(yl)
    top = -0.95
    fig, ax = plt.subplots(figsize=(WIDTH, height))
    ax.axvspan(p_lo, p_hi, color=BLUE, alpha=0.10, lw=0)
    ax.axvspan(c_lo, c_hi, color="#000000", alpha=0.08, lw=0)
    ax.text(
        (p_lo + p_hi) / 2,
        top,
        "placebos\n(partial)",
        color=BLUE,
        fontsize=6.3,
        ha="center",
        va="bottom",
    )
    ax.text(
        (c_lo + c_hi) / 2,
        top,
        "placebos\n(raw)",
        color=TXT2,
        fontsize=6.3,
        ha="center",
        va="bottom",
    )
    for (k, _), yy in zip(rows, ys, strict=True):
        c, pc = v[k]["corr"], v[k]["pcorr"]
        ax.plot([c, pc], [yy, yy], color="#c8c8c8", lw=1.5, zorder=1)
        ax.scatter([c], [yy], s=30, facecolor="white", edgecolor=TXT2, linewidth=1.2, zorder=3)
        ax.scatter([pc], [yy], s=34, color=BLUE, edgecolor="white", linewidth=0.9, zorder=4)
    ax.set_yticks(ys, [lab for _, lab in rows])
    for g, y0 in heads:
        ax.text(
            -0.42,
            y0 - 0.6,
            g,
            transform=ax.get_yaxis_transform(),
            fontsize=7,
            fontweight="bold",
            color=TXT,
            ha="left",
            va="center",
        )
    for s in seps[:-1]:
        ax.axhline(s + 0.1, color=GRID, lw=0.6)
    ax.set_xlim(-0.04, 0.56)
    ax.set_ylim(ys.max() + 0.6, top - 0.05)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Correlation with VPIN from true taker-buy shares (mean over 154 coins)")
    handles = [
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            mfc="white",
            mec=TXT2,
            mew=1.2,
            ms=5.5,
            label="Within-coin correlation",
        ),
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            mfc=BLUE,
            mec="white",
            ms=6,
            label="Partial, controlling for volume concentration",
        ),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.35, -0.18), ncol=2, fontsize=7)
    save(fig, "fig2_vpin_partial")
    return {
        "rows": {
            k: {"corr": round(v[k]["corr"], 4), "pcorr": round(v[k]["pcorr"], 4)} for k, _ in rows
        },
        "placebo_corr_range": [round(c_lo, 4), round(c_hi, 4)],
        "placebo_pcorr_range": [round(p_lo, 4), round(p_hi, 4)],
    }


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    rep = json.loads(REPORT.read_text())
    rep3 = json.loads(REPORT3.read_text())
    out = {"fig1_r2": fig1_r2(rep), "fig2_vpin": fig2_vpin(rep3)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
