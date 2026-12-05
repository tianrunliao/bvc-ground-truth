"""Figure 2 of the Journal of Futures Markets version: as orderflow.frl_figures.fig2_vpin, plus
normal whole-bar BVC (the specification of Easley, Lopez de Prado and O'Hara 2012; values from
report4.json A20_normal_row), as planned in docs/plans/ANALYSIS_ADDENDUM.md supplement C2. Referee
round 4 (M1, S1), supplement E1: the placebo bands use the draw-averaged raw and linear partial
correlations of the placebos (report8.json E1_placebo_draws, draw_averaged mean over draws 1..100),
not the single draw of seed 0 in report3.json A1_vpin_equal.
Referee round 5 (S4): the bands span all five placebos, the four of Table vpin and the time-of-day
placebo of Table vpinrob (plc_y_tod), and each estimate's partial correlation carries its 95%
coin-bootstrap interval as a whisker (report3.json A1_vpin_equal[k].pcorr_ci95; report4.json
A20_normal_row.M3_bvc_normal.pcorr_ci95). Stored values only, no new computation. The plotting code
follows frl_figures.fig2_vpin, which is left unchanged for the FRL letter.
Figure 1 of the paper is frl_figures.fig1_r2 unchanged. Writes both figures to paper/figures_rerun/
(fig1_r2_by_bar_size and fig2_vpin_partial, PDF and PNG; the paper's copies are in paper/figures/).
Usage: python -m orderflow.jfm_figures"""

import json
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from orderflow import frl_figures as ff

FIG = Path(__file__).resolve().parents[2] / "paper" / "figures_rerun"
BASE = Path(__file__).resolve().parents[2] / "runs" / "orderflow"
GROUPS = [
    (
        "Whole-bar",
        [
            ("M3_bvc_normal", "BVC, normal"),
            ("M4_bvc_t", "BVC $t$(0.25)"),
            ("M5_bvc_cal", "BVC, calibrated"),
        ],
    ),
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
PLACEBOS = ("plc_y", "plc_M9", "plc_M4", "plc_y_day", "plc_y_tod")


def fig2_vpin(v: dict[str, Any], height: float = 3.3) -> dict[str, Any]:
    """v[k] has corr, pcorr and, for estimates, pcorr_ci95; v[p] for the five placebos has corr and
    pcorr."""
    c_lo, c_hi = min(v[p]["corr"] for p in PLACEBOS), max(v[p]["corr"] for p in PLACEBOS)
    p_lo, p_hi = min(v[p]["pcorr"] for p in PLACEBOS), max(v[p]["pcorr"] for p in PLACEBOS)
    rows, yl, heads, seps, y = [], [], [], [], 0.0
    for g, items in GROUPS:
        heads.append((g, y))
        for k, lab in items:
            rows.append((k, lab))
            yl.append(y)
            y += 1
        seps.append(y - 0.2)
        y += 0.6
    ys = np.array(yl)
    top = -0.95
    fig, ax = plt.subplots(figsize=(ff.WIDTH, height))
    ax.axvspan(p_lo, p_hi, color=ff.BLUE, alpha=0.10, lw=0)
    ax.axvspan(c_lo, c_hi, color="#000000", alpha=0.08, lw=0)
    ax.text(
        (p_lo + p_hi) / 2,
        top,
        "placebos\n(partial)",
        color=ff.BLUE,
        fontsize=6.3,
        ha="center",
        va="bottom",
    )
    ax.text(
        (c_lo + c_hi) / 2,
        top,
        "placebos\n(raw)",
        color=ff.TXT2,
        fontsize=6.3,
        ha="center",
        va="bottom",
    )
    for (k, _), yy in zip(rows, ys, strict=True):
        c, pc = v[k]["corr"], v[k]["pcorr"]
        lo, hi = v[k]["pcorr_ci95"]
        ax.plot([c, pc], [yy, yy], color="#c8c8c8", lw=1.5, zorder=1)
        ax.plot([lo, hi], [yy, yy], color=ff.BLUE, lw=0.9, zorder=2)
        ax.plot([lo, lo], [yy - 0.18, yy + 0.18], color=ff.BLUE, lw=0.9, zorder=2)
        ax.plot([hi, hi], [yy - 0.18, yy + 0.18], color=ff.BLUE, lw=0.9, zorder=2)
        ax.scatter([c], [yy], s=30, facecolor="white", edgecolor=ff.TXT2, linewidth=1.2, zorder=3)
        ax.scatter([pc], [yy], s=34, color=ff.BLUE, edgecolor="white", linewidth=0.9, zorder=4)
    ax.set_yticks(ys, [lab for _, lab in rows])
    for g, y0 in heads:
        ax.text(
            -0.42,
            y0 - 0.6,
            g,
            transform=ax.get_yaxis_transform(),
            fontsize=7,
            fontweight="bold",
            color=ff.TXT,
            ha="left",
            va="center",
        )
    for sp in seps[:-1]:
        ax.axhline(sp + 0.1, color=ff.GRID, lw=0.6)
    ax.set_xlim(-0.04, 0.56)
    ax.set_ylim(ys.max() + 0.6, top - 0.05)
    ax.grid(axis="x", color=ff.GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Correlation with VPIN from true taker-buy shares (mean over 154 coins)")
    handles = [
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            mfc="white",
            mec=ff.TXT2,
            mew=1.2,
            ms=5.5,
            label="Within-coin correlation",
        ),
        Line2D(
            [],
            [],
            ls="-",
            color=ff.BLUE,
            lw=0.9,
            marker="o",
            mfc=ff.BLUE,
            mec="white",
            ms=6,
            label="Partial, controlling for volume concentration (95% interval)",
        ),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.35, -0.18), ncol=2, fontsize=7)
    ff.save(fig, "fig2_vpin_partial")
    return {
        "rows": {
            k: {
                "corr": round(v[k]["corr"], 4),
                "pcorr": round(v[k]["pcorr"], 4),
                "pcorr_ci95": [round(x, 4) for x in v[k]["pcorr_ci95"]],
            }
            for k, _ in rows
        },
        "placebo_corr_range": [round(c_lo, 4), round(c_hi, 4)],
        "placebo_pcorr_range": [round(p_lo, 4), round(p_hi, 4)],
    }


def main() -> None:
    v = dict(json.loads((BASE / "report3.json").read_text())["A1_vpin_equal"])
    v["M3_bvc_normal"] = json.loads((BASE / "report4.json").read_text())["A20_normal_row"][
        "M3_bvc_normal"
    ]
    e1 = json.loads((BASE / "report8.json").read_text())["E1_placebo_draws"]["placebos"]
    for p in PLACEBOS:
        v[p] = {
            "corr": e1[p]["raw_corr"]["draw_averaged"]["mean"],
            "pcorr": e1[p]["linear_pcorr"]["draw_averaged"]["mean"],
        }
    ff.FIG = FIG
    FIG.mkdir(parents=True, exist_ok=True)
    fig1 = ff.fig1_r2(json.loads(ff.REPORT.read_text()))
    print(json.dumps({"fig1_r2": fig1, "fig2_vpin": fig2_vpin(v)}, indent=1))


if __name__ == "__main__":
    main()
