"""LaTeX tables for the revised FRL draft on ideas/06 (revisions after the referee reports of
2026-12-02; third round: Table 2 normal whole-bar row (A20), Table 3 ELO buckets on spot (A18),
Table A8 spot accuracy (A19), Table A9 the 41 later comparisons).
Reads runs/orderflow/report.json, report2.json, report3.json and report4.json only and writes the
table bodies to paper/frl_tables/. The letter \\input{}s these files, so every table cell comes
from a result file; the paper takes seven of them (scripts/verify_outputs.py compares those with
paper/tables/).
Usage: python -m orderflow.frl_tables          (writes)
       python -m orderflow.frl_tables --check  (exit 1 if the files on disk differ from a fresh
                                                render)"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
TAB = REPO / "paper" / "frl_tables"
R1: dict[str, Any] = json.loads((REPO / "runs/orderflow/report.json").read_text())
R2: dict[str, Any] = json.loads((REPO / "runs/orderflow/report2.json").read_text())
R3: dict[str, Any] = json.loads((REPO / "runs/orderflow/report3.json").read_text())
R4: dict[str, Any] = json.loads((REPO / "runs/orderflow/report4.json").read_text())

PRE = ""  # estimators are no longer marked by analysis-plan status (2026-12-06)
ROWS1 = [
    ("M0b_median", "Training-median constant", ""),
    ("M3_bvc_normal", "Whole-bar BVC, normal", PRE),
    ("M4_bvc_t", "Whole-bar BVC, $t_{0.25}$", PRE),
    ("M4c_bvc_tfine", "Whole-bar BVC, d.f.\\ fitted", ""),
    ("M5_bvc_cal", "Whole-bar BVC, calibrated", PRE),
    ("M11_bvc1m_normal", "One-minute BVC, normal", ""),
    ("M10_bvc1m", "One-minute BVC, $t_{0.25}$", ""),
    ("M12_bvc1m_cal", "One-minute BVC, calibrated", ""),
    ("M14_ols_bvc1m", "Linear, features + one-min.\\ BVC", ""),
    ("M15_gbm_bvc1m", "LightGBM, features + one-min.\\ BVC", ""),
    ("M6_gbm", "LightGBM, bar features", PRE),
    ("M9_mamba", "Mamba-style block, 32 bars", PRE),
    ("M16_intra_lstm", "LSTM, 60 minutes in the hour", ""),
]
INTRA = ["5min", "15min", "1h"]


def f4(x: float) -> str:
    return f"{x:.4f}"


def fr2(x: float) -> str:
    s = f"{x:.1f}" if abs(x) >= 10 else f"{x:.2f}"
    s = "0.00" if s in ("-0.00", "0.00") else s
    return f"${s}$" if s.startswith("-") else s


def bold(s: str) -> str:
    return f"\\textbf{{{s}}}"


def table1() -> str:
    cells, best = {}, {}
    for rule in INTRA:
        for key, _, _ in ROWS1:
            if key.startswith("M16") and rule != "1h":
                continue
            src = R2["metrics"]["1h_full60" if key.startswith("M16") else rule]
            if key not in src:
                continue
            m = src[key]
            cells[(key, rule)] = (m["mae"], m["vw_mae"], m["r2"])
        cand = [k for k, _, _ in ROWS1 if (k, rule) in cells and k != "M0b_median"]
        best[rule] = (
            min(cand, key=lambda k: cells[(k, rule)][0]),
            min(cand, key=lambda k: cells[(k, rule)][1]),
            max(cand, key=lambda k: cells[(k, rule)][2]),
        )
    lines = []
    for key, lab, mark in ROWS1:
        row = [lab + mark]
        for rule in INTRA:
            if (key, rule) not in cells:
                row += ["--"] * 3
                continue
            mae, vw, r2 = cells[(key, rule)]
            vals = [f4(mae), f4(vw), fr2(r2)]
            row += [bold(v) if best[rule][i] == key else v for i, v in enumerate(vals)]
        lines.append(" & ".join(row) + r" \\")
    return "\n".join(lines) + "\n"


ROWS2 = [
    ("M3_bvc_normal", "Whole-bar BVC, normal"),
    ("M4_bvc_t", "Whole-bar BVC, $t_{0.25}$"),
    ("M5_bvc_cal", "Whole-bar BVC, calibrated"),
    ("M10_bvc1m", "One-minute BVC, $t_{0.25}$"),
    ("M12_bvc1m_cal", "One-minute BVC, calibrated"),
    ("M6_gbm", "LightGBM, bar features"),
    ("M9_mamba", "Mamba-style block, 32 bars"),
    ("M15_gbm_bvc1m", "LightGBM, features + one-min.\\ BVC"),
    None,
    ("plc_M4", "Whole-bar BVC, shuffled in coin"),
    ("plc_M9", "Mamba-style est., shuffled in coin"),
    ("plc_y", "True shares, shuffled in coin$^{\\ddagger}$"),
    ("plc_y_day", "True shares, days shuffled$^{\\ddagger}$"),
]


def plain(x: float, d: int) -> str:
    s = f"{x:.{d}f}"
    s = "0." + "0" * d if s == "-0." + "0" * d else s
    return f"${s}$" if s.startswith("-") else s


def signed(x: float, d: int) -> str:
    s = f"{x:+.{d}f}"
    s = s.replace("+0." + "0" * d, "0." + "0" * d).replace("-0." + "0" * d, "0." + "0" * d)
    return f"${s}$" if s[0] in "+-" else s


def table2() -> str:
    A = R3["A1_vpin_equal"]
    lines = []
    for r in ROWS2:
        if r is None:
            lines.append(r"\midrule")
            continue
        k, lab = r
        v = (
            R4["A20_normal_row"][k] if k == "M3_bvc_normal" else A[k]
        )  # third round: normal whole-bar row (A20)
        lines.append(
            " & ".join(
                [
                    lab,
                    f"{v['corr']:.3f}",
                    plain(v["pcorr"], 3),
                    f"{v['corr_vc']:.2f}",
                    signed(v["bias"], 3),
                    signed(v["cross_symbol_level_corr"], 2),
                ]
            )
            + r" \\"
        )
    return "\n".join(lines) + "\n"


EASLEY = [
    ("BTCUSDT", "BTC"),
    ("ETHUSDT", "ETH"),
    ("SOLUSDT", "SOL"),
    ("XRPUSDT", "XRP"),
    ("ADAUSDT", "ADA"),
]


def table3() -> str:
    A, B, E = (
        R4["A9_easley2"],
        R4["A16_spot_taker"],
        R4["A18_spot_bucket_vpin"],
    )  # third round: ELO buckets (A18)
    lines = []
    for c, lab in EASLEY:
        sp, e = B[c]["spot_win_W50"], E[c]
        lines.append(
            " & ".join(
                [
                    lab,
                    f"{sp['level_true']:.3f}",
                    f"{sp['level_normal']:.3f}",
                    f"{A[c]['vpin_table1'][0]:.3f}",
                    f"{e['level_y']:.3f}",
                    f"{e['level_normal_prev1440']:.3f}",
                    f"{e['level_normal_full']:.3f}",
                    signed(sp["corr_nonoverlap_normal"], 2),
                    signed(sp["corr_daily_normal"], 2),
                    signed(sp["net_corr_nonoverlap_normal"], 2),
                ]
            )
            + r" \\"
        )
    return "\n".join(lines) + "\n"


ROWSD = [
    ("M0_const", "Constant 0.5"),
    ("M0b_median", "Training-median constant"),
    ("M4_bvc_t", "Whole-bar BVC, $t_{0.25}$"),
    ("M4c_bvc_tfine", "Whole-bar BVC, d.f.\\ fitted"),
    ("M5_bvc_cal", "Whole-bar BVC, calibrated"),
    ("M11_bvc1m_normal", "One-minute BVC, normal"),
    ("M10_bvc1m", "One-minute BVC, $t_{0.25}$"),
    ("M12_bvc1m_cal", "One-minute BVC, calibrated"),
    ("M14_ols_bvc1m", "Linear, features + one-min.\\ BVC"),
    ("M15_gbm_bvc1m", "LightGBM, features + one-min.\\ BVC"),
    ("M6_gbm", "LightGBM, bar features"),
]


def table_daily() -> str:
    T, D = R2["metrics"]["1d"], R3["A4_dev"]["1d"]
    lines = []
    for k, lab in ROWSD:
        t = T[k]
        dev = [f4(D[k]["mae"]), fr2(D[k]["r2"])] if k in D else ["--", "--"]
        lines.append(" & ".join([lab, f4(t["mae"]), f4(t["vw_mae"]), fr2(t["r2"]), *dev]) + r" \\")
    return "\n".join(lines) + "\n"


ROWSDEV = [
    ("M5_bvc_cal", "Whole-bar BVC, calibrated"),
    ("M10_bvc1m", "One-minute BVC, $t_{0.25}$"),
    ("M12_bvc1m_cal", "One-minute BVC, calibrated"),
    ("M14_ols_bvc1m", "Linear, features + one-min.\\ BVC"),
    ("M15_gbm_bvc1m", "LightGBM, features + one-min.\\ BVC"),
    ("M6_gbm", "LightGBM, bar features"),
]


def table_dev() -> str:
    D = R3["A4_dev"]
    lines = []
    for k, lab in ROWSDEV:
        lines.append(
            " & ".join([lab] + [fr2(D[r][k]["r2"]) for r in ("5min", "15min", "1h", "1d")]) + r" \\"
        )
    return "\n".join(lines) + "\n"


ROWSOTHER = [
    ("M0_const", "Constant 0.5"),
    ("M1_tick", "Bar-sign rule"),
    ("M2_clv", "Close location in range"),
    ("M7_mlp", "MLP, bar features"),
    ("M8_lstm", "LSTM, 32 bars"),
]


def table_other() -> str:
    M = R2["metrics"]
    lines = []
    for k, lab in ROWSOTHER:
        row = [lab]
        for r in ("5min", "15min", "1h", "1d"):
            row += [f4(M[r][k]["mae"]), fr2(M[r][k]["r2"])] if k in M[r] else ["--", "--"]
        lines.append(" & ".join(row) + r" \\")
    return "\n".join(lines) + "\n"


def table_deciles() -> str:
    lines = []
    for d in R4["A11_volume_deciles"]["5min"]:
        lines.append(
            " & ".join(
                [
                    str(d["decile"]),
                    f"{d['median_rel_volume']:.2f}",
                    f"{d['sd_y']:.3f}",
                    f"{d['sd_M4_bvc_t']:.3f}",
                    f"{d['sd_M12_bvc1m_cal']:.3f}",
                    f"{d['sd_M15_gbm_bvc1m']:.3f}",
                    f"{d['mae_M12_bvc1m_cal']:.3f}",
                    f"{d['mae_M15_gbm_bvc1m']:.3f}",
                ]
            )
            + r" \\"
        )
    return "\n".join(lines) + "\n"


ROWSROB = [
    ("M4_bvc_t", "Whole-bar BVC, $t_{0.25}$"),
    ("M5_bvc_cal", "Whole-bar BVC, calibrated"),
    ("M10_bvc1m", "One-minute BVC, $t_{0.25}$"),
    ("M12_bvc1m_cal", "One-minute BVC, calibrated"),
    ("M15_gbm_bvc1m", "LightGBM, features + one-min.\\ BVC"),
    ("plc_y", "True shares, shuffled in coin"),
    ("plc_M4", "Whole-bar BVC, shuffled in coin"),
]


def ci(v: dict[str, Any], key: str) -> str:
    lo, hi = v[key + "_ci95"]
    return f"{signed(v[key], 2)} [{signed(lo, 2)}, {signed(hi, 2)}]"


def table_vpin_robust() -> str:
    A1, A14, A15, A10 = (
        R3["A1_vpin_equal"],
        R4["A14_A15"]["A14_log_pcorr"],
        R4["A14_A15"]["A15_gap_reset"],
        R4["A10_nosplit_cross"],
    )
    lines = []
    for k, lab in ROWSROB:
        nos = ci(A10[k], "cross_symbol_level_corr") if k in A10 else "--"
        lines.append(
            " & ".join(
                [
                    lab,
                    plain(A1[k]["pcorr"], 3),
                    plain(A14[k]["mean"], 3),
                    plain(A15[k]["pcorr"], 3),
                    ci(A1[k], "cross_symbol_level_corr"),
                    nos,
                ]
            )
            + r" \\"
        )
    return "\n".join(lines) + "\n"


def table_vpin_1min() -> str:
    B = R4["A12_one_minute"]
    lines = [
        " & ".join(["True shares", "--", "--", f"{B['corr_vc_true_mean']:.2f}", "--"]) + r" \\"
    ]
    for k, lab in (("bvc_t", "One-minute BVC, $t_{0.25}$"), ("bvc_n", "One-minute BVC, normal")):
        v = B[k]
        lines.append(
            " & ".join(
                [
                    lab,
                    f"{v['corr']:.3f}",
                    plain(v["pcorr"], 3),
                    f"{v['corr_vc']:.2f}",
                    ci(v, "cross_symbol_level_corr"),
                ]
            )
            + r" \\"
        )
    return "\n".join(lines) + "\n"


ROWSSPOT = [
    ("M0b_median", "Training-median constant"),
    ("M4_bvc_t", "Whole-bar BVC, $t_{0.25}$"),
    ("M3_bvc_normal", "Whole-bar BVC, normal"),
    ("M5_bvc_cal", "Whole-bar BVC, calibrated"),
    ("M10_bvc1m", "One-minute BVC, $t_{0.25}$"),
    ("M11_bvc1m_normal", "One-minute BVC, normal"),
    ("M12_bvc1m_cal", "One-minute BVC, calibrated"),
]


def table_spot() -> str:
    """Third round (A19): out-of-sample R^2 on Binance spot, five coins, every estimator fitted on
    perpetuals."""
    S = R4["A19_spot_accuracy"]
    lines = []
    for k, lab in ROWSSPOT:
        lines.append(
            " & ".join(
                [lab] + [fr2(S[r]["pooled"][k]["r2"]) for r in ("5min", "15min", "1h", "1d")]
            )
            + r" \\"
        )
    lines.append(
        " & ".join(["Bars"] + [f"{S[r]['n_bars']:,}" for r in ("5min", "15min", "1h", "1d")])
        + r" \\"
    )
    return "\n".join(lines) + "\n"


POSTHOC = [
    ("C1", "M12_bvc1m_cal", "M5_bvc_cal", "One-minute calibrated vs whole-bar calibrated"),
    ("C2", "M10_bvc1m", "M0b_median", "One-minute $t_{0.25}$ vs training-median constant"),
    ("C3", "M4_bvc_t", "M0b_median", "Whole-bar $t_{0.25}$ vs training-median constant"),
    ("C3b", "M5_bvc_cal", "M4c_bvc_tfine", "Whole-bar calibrated vs whole-bar d.f.\\ fitted"),
    ("C4", "M15_gbm_bvc1m", "M12_bvc1m_cal", "LightGBM + one-min.\\ BVC vs one-minute calibrated"),
    ("C5", "M14_ols_bvc1m", "M12_bvc1m_cal", "Linear + one-min.\\ BVC vs one-minute calibrated"),
    (
        "C6",
        "M15_gbm_bvc1m",
        "M14_ols_bvc1m",
        "LightGBM + one-min.\\ BVC vs linear + one-min.\\ BVC",
    ),
    ("C7", "M6_gbm", "M13_ols", "LightGBM vs linear, bar features"),
    ("C8", "M6_gbm", "M12_bvc1m_cal", "LightGBM, bar features vs one-minute calibrated"),
    ("C9", "M9_mamba", "M6_gbm", "Mamba-style block vs LightGBM, bar features"),
    ("C10", "M17_intra_mamba", "M12_bvc1m_cal", "Intrabar Mamba-style vs one-minute calibrated"),
    (
        "C11",
        "M17_intra_mamba",
        "M15_gbm_bvc1m",
        "Intrabar Mamba-style vs LightGBM + one-min.\\ BVC",
    ),
    ("C12", "M16_intra_lstm", "M15_gbm_bvc1m", "Intrabar LSTM vs LightGBM + one-min.\\ BVC"),
]


def table_posthoc() -> str:
    """Third round (m3): all 41 comparisons added after the analysis plan, from report2.json."""
    C = R2["comparisons"]
    lines, n = [], 0
    for cid, a, b, lab in POSTHOC:
        row = [lab]
        for r in ("5min", "15min", "1h", "1d"):
            k = f"{cid}_{r}_{a}_vs_{b}"
            if k in C:
                n += 1
                row.append(f"{plain(100 * C[k]['pct_reduction'], 1)} ({plain(C[k]['t'], 1)})")
            else:
                row.append("--")
        lines.append(" & ".join(row) + r" \\")
    assert n == len(C) == 41, (n, len(C))
    return "\n".join(lines) + "\n"


def render() -> dict[str, str]:
    return {
        "tab1_main.tex": table1(),
        "tab2_vpin.tex": table2(),
        "tab3_easley.tex": table3(),
        "tabA2_daily.tex": table_daily(),
        "tabA3_dev.tex": table_dev(),
        "tabA4_other.tex": table_other(),
        "tabA5_deciles.tex": table_deciles(),
        "tabA6_vpin_robust.tex": table_vpin_robust(),
        "tabA7_vpin_1min.tex": table_vpin_1min(),
        "tabA8_spot.tex": table_spot(),
        "tabA9_posthoc.tex": table_posthoc(),
    }


def main() -> None:
    out = render()
    if "--check" in sys.argv:
        bad = [n for n, s in out.items() if (TAB / n).read_text() != s]
        print("tables differing from a fresh render:", bad or "none")
        sys.exit(1 if bad else 0)
    TAB.mkdir(parents=True, exist_ok=True)
    for n, s in out.items():
        (TAB / n).write_text(s)
        print("----", n)
        print(s)


if __name__ == "__main__":
    main()
