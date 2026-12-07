"""Tables added for the Journal of Futures Markets version (long paper). Every cell is read from a
result file (report2.json for the scale diagnostics, report5.json for the analyses of addendum B,
report6.json for supplement C3/C4/C5, report7.json for supplement D, report8.json for the
draw-averaged placebo rows of supplement E1, report9.json for supplements F2, F3 and G).
Tables main and vpin of the JFM version are the FRL tables (orderflow/frl_tables.py table1, table2)
split into the rows kept in the main text and the sequence-model rows moved to the appendix (referee
round 2, S5).
Writes .tex row files into paper/tables/.
Usage: python -m orderflow.jfm_tables [--check]   (--check renders to memory and compares)"""

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from orderflow import frl_tables as ft

BASE = Path(__file__).resolve().parents[2] / "runs" / "orderflow"
TAB = Path(__file__).resolve().parents[2] / "paper" / "tables"
SCALES = ["5min", "15min", "1h", "1d"]
OUT: dict[str, str] = {}
EST6 = ["M0b_median", "M4_bvc_t", "M5_bvc_cal", "M10_bvc1m", "M12_bvc1m_cal", "M15_gbm_bvc1m"]


def _w(name: str, rows: list[str]) -> None:
    OUT[name] = "\n".join(rows) + "\n"


def _r2(v: float) -> str:
    return f"${v:.2f}$" if v < 0 else f"{v:.2f}"


def _m(v: float, fmt: str = "{:.1f}") -> str:
    t = fmt.format(v)
    return f"${t}$" if t.startswith("-") else t


def tab_scale() -> None:
    S = json.loads((BASE / "report2.json").read_text())["scale"]
    sd_y = [S[k]["M4_bvc_t"]["two_rho_sd_y"] / (2 * S[k]["M4_bvc_t"]["rho"]) for k in SCALES]
    rows = ["True share & sd$(y)$ & " + " & ".join(f"{v:.3f}" for v in sd_y) + r" \\", r"\midrule"]
    for key, label in (
        ("M4_bvc_t", r"Whole-bar BVC, $t_{0.25}$"),
        ("M10_bvc1m", r"One-minute BVC, $t_{0.25}$"),
    ):
        for j, (stat, sym, fmt) in enumerate(
            (
                ("sd_est", "$s$", "{:.3f}"),
                ("rho", r"$\rho$", "{:.2f}"),
                ("two_rho_sd_y", r"$2\rho\,\text{sd}(y)$", "{:.3f}"),
                ("implied_slope", "Implied slope", "{:.2f}"),
            )
        ):
            lab = label if j == 0 else ""
            rows.append(
                f"{lab} & {sym} & "
                + " & ".join(fmt.format(S[k][key][stat]) for k in SCALES)
                + r" \\"
            )
        if key == "M4_bvc_t":
            rows.append(r"\midrule")
    _w("tab_scale.tex", rows)


def tab_b0(R: dict[str, Any]) -> None:
    B0 = R["B0"]
    rows = []
    for samp, lab in (
        ("training_coins_training_period", "Training coins, 2021--22"),
        ("test_coins_test_period", "Test coins, 2023--26"),
        ("spot_five_coins", "Spot, five coins"),
    ):
        for j, sc in enumerate(SCALES):
            d = B0[samp][sc]
            name = lab if j == 0 else ""
            scl = {"5min": "5 min", "15min": "15 min", "1h": "1 hour", "1d": "1 day"}[sc]
            rows.append(
                f"{name} & {scl} & {d['n_coins']} & {d['n_bars']:,} & "
                f"{d['y_mean']:.3f} & {d['y_sd']:.3f} & "
                f"{d['y_q05']:.3f} & {d['y_q95']:.3f} & {d['median_trades_per_bar']:,.0f} & "
                f"{d['median_quote_volume_per_bar_usdt'] / 1e6:.2f} & "
                f"{100 * d['share_close_eq_open']:.1f} & "
                f"{d['median_abs_z']:.2f}" + r" \\"
            )
        if samp != "spot_five_coins":
            rows.append(r"\midrule")
    _w("tabB0_desc.tex", rows)


def tab_b1(R: dict[str, Any]) -> None:
    B1 = R["B1"]
    rows = []
    for key, lab in (
        ("y", "True share $y$"),
        ("M4_bvc_t", r"Whole-bar BVC, $t_{0.25}$"),
        ("M10_bvc1m", r"One-minute BVC, $t_{0.25}$"),
        ("M15_gbm_bvc1m", "LightGBM, features + one-min.\\ BVC"),
    ):
        cells = []
        for sc in ("5min", "1h"):
            g = B1[sc]["by_trades"]["gamma"][key]
            cells.append(f"${g['gamma']:+.3f}$ & ({g['se']:.3f})")
        for sc in ("5min", "1h"):
            g = B1[sc]["robust_by_relative_volume"]["gamma"][key]
            cells.append(f"${g['gamma']:+.3f}$ & ({g['se']:.3f})")
        rows.append(lab + " & " + " & ".join(cells) + r" \\")
    rows.append(r"\midrule")
    d = [B1[sc]["by_trades"]["gamma_M4_minus_gamma_y"] for sc in ("5min", "1h")]
    rows.append(
        r"Whole-bar minus true & "
        + " & ".join(f"${x['diff']:+.3f}$ & ({x['se']:.3f})" for x in d)
        + r" & & & & \\"
    )
    rows.append(r"\midrule")
    rows.append(
        r"Cells (coins) & \multicolumn{2}{c}{" + f"{B1['5min']['by_trades']['n_cells']:,} "
        f"({B1['5min']['by_trades']['n_coins_with_cells']})"
        + r"} & \multicolumn{2}{c}{"
        + f"{B1['1h']['by_trades']['n_cells']:,} ({B1['1h']['by_trades']['n_coins_with_cells']})"
        + r"} & \multicolumn{2}{c}{"
        + f"{B1['5min']['robust_by_relative_volume']['n_cells']:,}"
        + r"} & \multicolumn{2}{c}{"
        + f"{B1['1h']['robust_by_relative_volume']['n_cells']:,}"
        + r"} \\"
    )
    _w("tabB1_elastic.tex", rows)


CMP = (
    ("C-a", "C-a: whole-bar $t_{0.25}$ vs constant"),
    ("C-b", "C-b: one-minute $t_{0.25}$ vs constant"),
    ("C-c", "C-c: one-min.\\ cal.\\ vs whole-bar cal."),
    ("C-d", "C-d: LightGBM vs one-min.\\ cal."),
)


def tab_b2(R: dict[str, Any], kind: str = "fe_dk", name: str = "tabB2_moder.tex") -> None:
    B2 = R["B2"]
    rows = []
    for sc, lab in (("5min", "5-minute bars"), ("1h", "Hourly bars")):
        rows.append(r"\multicolumn{8}{l}{\emph{" + lab + r"}} \\")
        for c, clab in CMP:
            e = B2[sc][c][kind]
            xs = (["const"] if kind == "pooled_dk" else []) + ["x1", "x2", "x3", "x4", "x5"]
            cells = [f"${e['coef'][x]['beta']:+.3f}$ ({_m(e['coef'][x]['t'])})" for x in xs]
            r2 = e["r2_within"] if kind == "fe_dk" else e["r2"]
            rows.append(
                f"{clab} & ${B2[sc][c]['mean_d_pp']:+.3f}$ & "
                + " & ".join(cells)
                + f" & {r2:.2f}"
                + r" \\"
                if kind == "fe_dk"
                else f"{clab} & " + " & ".join(cells) + f" & {r2:.2f}" + r" \\"
            )
        if sc == "5min":
            rows.append(r"\midrule")
    _w(name, rows)


def tab_b2_logratio() -> None:
    """Supplement C4 (report6.json C4_logratio): comparison C-c with 100 times the coin-day log
    ratio of MAEs as the dependent variable, coin fixed effects. Formerly the 'C-c, log MAE ratio'
    rows of tabB2_moder.tex; an appendix table since referee round 2 (S5)."""
    C4 = json.loads((BASE / "report6.json").read_text())["C4_logratio"]
    rows = []
    for sc, lab in (("5min", "5-minute bars"), ("1h", "Hourly bars")):
        L = C4[sc]
        e = L["fe_dk"]
        cells = [
            f"${e['coef'][x]['beta']:+.3f}$ ({_m(e['coef'][x]['t'])})"
            for x in ("x1", "x2", "x3", "x4", "x5")
        ]
        rows.append(
            f"{lab} & ${L['mean_lr']:+.2f}$ & "
            + " & ".join(cells)
            + f" & {e['r2_within']:.2f}"
            + r" \\"
        )
    _w("tabB2_moder_logratio.tex", rows)


SEQ1 = (
    "M9_mamba",
    "M16_intra_lstm",
)  # sequence-model rows of frl_tables.ROWS1 (Mamba-style block, intrabar LSTM)
SEQ2 = ("M9_mamba",)  # sequence-model row of frl_tables.ROWS2 (the shuffled-estimate placebo stays)


def tab_main_vpin() -> None:
    """Referee round 2 (S5): Tables main and vpin without the sequence-model rows, which go to
    appendix tables. The rows are the lines rendered by frl_tables.table1 and table2 (one line per
    entry of ROWS1 and ROWS2), so cells and formats are those of the FRL tables. Bold marks the best
    value per column in table1; no sequence-model cell is bold, so the bold cells of the main table
    are also the best among the rows it keeps."""
    t1 = ft.table1().splitlines()
    assert len(t1) == len(ft.ROWS1)
    seq = [line for line, r in zip(t1, ft.ROWS1, strict=True) if r[0] in SEQ1]
    assert len(seq) == len(SEQ1) and not any("\\textbf" in line for line in seq)
    _w("tab_main_jfm.tex", [line for line, r in zip(t1, ft.ROWS1, strict=True) if r[0] not in SEQ1])
    _w("tab_main_seq.tex", seq)
    t2 = ft.table2().splitlines()
    assert len(t2) == len(ft.ROWS2)
    seq = [line for line, r in zip(t2, ft.ROWS2, strict=True) if r is not None and r[0] in SEQ2]
    assert len(seq) == len(SEQ2)
    t2 = _vpin_placebo_draws(t2)
    _w(
        "tab_vpin_jfm.tex",
        [line for line, r in zip(t2, ft.ROWS2, strict=True) if r is None or r[0] not in SEQ2],
    )
    _w("tab_vpin_seq.tex", seq)


PLC2 = ("plc_M4", "plc_M9", "plc_y", "plc_y_day")


def _e1() -> dict[str, Any]:
    return json.loads((BASE / "report8.json").read_text())["E1_placebo_draws"]["placebos"]


def _vpin_placebo_draws(t2: list[str]) -> list[str]:
    """Referee round 4 (M1, S1), supplement E1 (report8.json E1_placebo_draws): the four placebo
    rows of Table vpin show the draw-averaged values (per coin the mean over draws 1..100, then the
    coin mean; cross-coin: correlation of the draw-averaged mean levels) of the raw within-coin
    correlation, the linear partial correlation and the split cross-coin correlation, in the formats
    of frl_tables.table2. Concentration correlation and level bias were not computed over draws
    (report8.json choices.E1.columns_not_computed), so those two cells keep the single draw of seed
    0 (report3.json A1_vpin_equal), as stated in the table note."""
    P, A = _e1(), ft.R3["A1_vpin_equal"]
    out = list(t2)
    for i, r in enumerate(ft.ROWS2):
        if r is None or r[0] not in PLC2:
            continue
        k, lab = r
        e, v = P[k], A[k]
        assert out[i].startswith(lab + " & ")
        out[i] = (
            " & ".join(
                [
                    lab,
                    f"{e['raw_corr']['draw_averaged']['mean']:.3f}",
                    ft.plain(e["linear_pcorr"]["draw_averaged"]["mean"], 3),
                    f"{v['corr_vc']:.2f}",
                    ft.signed(v["bias"], 3),
                    ft.signed(e["cross_coin_split"]["draw_averaged"]["corr"], 2),
                ]
            )
            + r" \\"
        )
    return out


GROUPS = (
    ("liquidity", "Liquidity"),
    ("volatility", "Volatility"),
    ("trades_per_bar", "Trades per 5-min bar"),
    ("price_discreteness", "Price discreteness"),
    ("listing_age", "Listing age"),
)


def _hrow(lab: str, e: dict[str, Any], full: bool = True) -> str:
    r2 = e["r2"]
    cells = [str(e["n_coins"])] + [
        _r2(r2[k]) for k in ("M4_bvc_t", "M5_bvc_cal", "M10_bvc1m", "M15_gbm_bvc1m")
    ]
    for c in ("C-c", "C-d"):
        x = e[c]
        cells.append(
            f"{100 * x['pct_reduction']:.2f}"
            + (f" ({_m(x['t_nw7'])})" if full and "t_nw7" in x else "")
        )
    return lab + " & " + " & ".join(cells) + r" \\"


def tab_b3(R: dict[str, Any], sc: str, name: str) -> None:
    res = R["B3"]["results"][sc]
    rows = [_hrow("All test coins", res["all_test"]), r"\midrule"]
    for g, glab in GROUPS:
        for t, tl in (("T1", "low"), ("T2", "middle"), ("T3", "high")):
            rows.append(_hrow(f"{glab}, {tl}" if t == "T1" else f"\\quad {tl}", res[g][t]))
    rows.append(r"\midrule")
    for y in ("2023", "2024", "2025", "2026"):
        rows.append(_hrow(y if y != "2026" else "2026 (January--August)", res["year"][y]))
    rows.append(r"\midrule")
    rows.append(_hrow("Training coins, 2023--26", res["training_coins_test_period"]))
    if sc == "5min":
        F = json.loads((BASE / "report6.json").read_text())[
            "C3_funding_actual"
        ]  # supplement C3: actual settlement times
        rows.append(r"\midrule")
        rows.append(_hrow("Bars at funding times (no test)", F["funding_bars"], full=False))
        rows.append(_hrow("Other bars (no test)", F["other_bars"], full=False))
    _w(name, rows)


ALLEST = [
    ("M0_const", "Constant 0.5", "plan"),
    ("M0b_median", "Training-median constant", "later"),
    ("M1_tick", "Bar-sign rule", "plan"),
    ("M1c_tick_cal", "Bar-sign rule, calibrated", "later"),
    ("M2_clv", "Close location in range", "plan"),
    ("M2c_clv_cal", "Close location, calibrated", "later"),
    ("M3_bvc_normal", "Whole-bar BVC, normal", "plan"),
    ("M3c_bvcn_cal", "Whole-bar BVC, normal, calibrated", "later"),
    ("M4_bvc_t", "Whole-bar BVC, $t_{0.25}$", "plan"),
    ("M4b_bvc_tfit", "Whole-bar BVC, d.f.\\ fitted, grid 0.05--5", "revision"),
    ("M4c_bvc_tfine", "Whole-bar BVC, d.f.\\ fitted, grid 0.001--5", "later"),
    ("M5_bvc_cal", "Whole-bar BVC, calibrated", "plan"),
    ("M11_bvc1m_normal", "One-minute BVC, normal", "later"),
    ("M10_bvc1m", "One-minute BVC, $t_{0.25}$", "later"),
    ("M12_bvc1m_cal", "One-minute BVC, calibrated", "later"),
    ("M13_ols", "Linear, bar features", "later"),
    ("M14_ols_bvc1m", "Linear, features + one-min.\\ BVC", "later"),
    ("M6_gbm", "LightGBM, bar features", "plan"),
    ("M15_gbm_bvc1m", "LightGBM, features + one-min.\\ BVC", "later"),
    ("M7_mlp", "MLP, bar features", "plan"),
    ("M8_lstm", "LSTM, 32 bars", "plan"),
    ("M9_mamba", "Mamba-style block, 32 bars", "plan"),
    ("M16_intra_lstm", "LSTM, 60 minutes in the hour", "later"),
    ("M17_intra_mamba", "Intrabar Mamba-style block", "later"),
]


def tab_allest() -> None:
    """Every estimator evaluated on the test coins (report2.json metrics; the intrabar models on
    metrics['1h_full60'], the hours with all 60 minutes). Status: plan, revision (M4b, dated plan
    revision before any test result, outside the test family; RESEARCH_PLAN.md 2026-12-02 ~05:53Z)
    or later; the status is no longer printed (2026-12-06). Columns: R2 and MAE at 5 min,
    15 min, 1 h, 1 d; '--' = not evaluated."""
    M = json.loads((BASE / "report2.json").read_text())["metrics"]
    rows = []
    for key, lab, _st in ALLEST:
        r2, mae = [], []
        for sc in SCALES:
            src = M["1h_full60"] if key.startswith(("M16", "M17")) and sc == "1h" else M[sc]
            e = src.get(key)
            r2.append(_r2(e["r2"]) if e else "--")
            mae.append(f"{e['mae']:.4f}" if e else "--")
        # the status column (plan / revision / later) was dropped from the paper on 2026-12-06
        rows.append(f"{lab} & " + " & ".join(r2) + " & " + " & ".join(mae) + r" \\")
    _w("tab_allest.tex", rows)


RCMP = (
    ("C1", "M12_bvc1m_cal", "M5_bvc_cal"),
    ("C2", "M10_bvc1m", "M0b_median"),
    ("C4", "M15_gbm_bvc1m", "M12_bvc1m_cal"),
)


def tab_robust() -> None:
    """Addendum B4: robustness of the main MAE reductions, collected from existing results, no new
    computation. Sources per row:
    report2.json comparisons[C*_<scale>_*].{pct_reduction, ci95, symbol_win_share_30d,
    vw_reduction};
    report3.json A8_negative_days[C*_<scale>].share_negative_days;
    report4.json A21_prev_day_universe[<scale>][C*].prev_day;
    report3.json A7_truth.sensitivity[<scale>][drop_top1pct_abs_z | drop_top1pct_rel_volume]
    [C1 | C4].pct_reduction;
    report3.json A4_dev[<scale>][model].mae (1 - mae_a / mae_b);
    report4.json A19_spot_accuracy[<scale>].{red_M12_vs_M5, red_M10_vs_M0b}."""
    R2 = json.loads((BASE / "report2.json").read_text())
    R3 = json.loads((BASE / "report3.json").read_text())
    R4 = json.loads((BASE / "report4.json").read_text())
    C = R2["comparisons"]

    def cmp(name: str, sc: str) -> dict[str, Any]:
        return next(v for k, v in C.items() if k.startswith(f"{name}_{sc}_"))

    def row(lab: str, f: Callable[[str, str, str, str], str]) -> str:
        cells = [f(sc, c, a, b) for sc in ("5min", "1h") for c, a, b in RCMP]
        return lab + " & " + " & ".join(cells) + r" \\"

    def pct(v: float, fmt: str = "{:.1f}") -> str:
        return _m(100 * v, fmt)

    sens = R3["A7_truth"]["sensitivity"]
    rows = [
        row("Main sample", lambda sc, c, a, b: pct(cmp(c, sc)["pct_reduction"])),
        row(
            r"\quad 95\% block-bootstrap interval",
            lambda sc, c, a, b: "--".join(_m(100 * x) for x in cmp(c, sc)["ci95"]),
        ),
        row(r"\quad volume-weighted MAE", lambda sc, c, a, b: pct(cmp(c, sc)["vw_reduction"])),
        row(
            r"\quad coins with a reduction (\%)",
            lambda sc, c, a, b: pct(cmp(c, sc)["symbol_win_share_30d"], "{:.0f}"),
        ),
        row(
            r"\quad days with a reduction (\%)",
            lambda sc, c, a, b: pct(R3["A8_negative_days"][f"{c}_{sc}"]["share_negative_days"]),
        ),
        r"\midrule",
        row(
            "Previous day's universe",
            lambda sc, c, a, b: pct(R4["A21_prev_day_universe"][sc][c]["prev_day"]),
        ),
        row(
            r"Without the top 1\% of $|z|$",
            lambda sc, c, a, b: (
                pct(sens[sc]["drop_top1pct_abs_z"][c]["pct_reduction"])
                if c in sens[sc]["drop_top1pct_abs_z"]
                else "--"
            ),
        ),
        row(
            r"Without the top 1\% of relative volume",
            lambda sc, c, a, b: (
                pct(sens[sc]["drop_top1pct_rel_volume"][c]["pct_reduction"])
                if c in sens[sc]["drop_top1pct_rel_volume"]
                else "--"
            ),
        ),
        r"\midrule",
        row(
            "Training coins, 2023--26",
            lambda sc, c, a, b: pct(1 - R3["A4_dev"][sc][a]["mae"] / R3["A4_dev"][sc][b]["mae"]),
        ),
        row(
            "Spot, five training coins, 2021--23",
            lambda sc, c, a, b: (
                pct(R4["A19_spot_accuracy"][sc][{"C1": "red_M12_vs_M5", "C2": "red_M10_vs_M0b"}[c]])
                if c != "C4"
                else "--"
            ),
        ),
    ]
    _w("tab_robust.tex", rows)


C5ROWS = [
    ("M0b_median", "Training-median constant"),
    ("M4_bvc_t", "Whole-bar BVC, $t_{0.25}$, main definition"),
    ("M4_cc", r"\quad close-to-close return"),
    ("M4_7d", r"\quad 7-day volatility window"),
    ("M3_bvc_normal", "Whole-bar BVC, normal, main definition"),
    ("M3_cc", r"\quad close-to-close return"),
    ("M3_7d", r"\quad 7-day volatility window"),
    ("M10_bvc1m", "One-minute BVC, $t_{0.25}$, main definition"),
    ("M10_cc", r"\quad close-to-close return"),
    ("M11_bvc1m_normal", "One-minute BVC, normal, main definition"),
    ("M11_cc", r"\quad close-to-close return"),
]


def tab_c5() -> None:
    """Supplement C5 (report6.json C5_returns): uncalibrated BVC under other return and sigma
    definitions."""
    R = json.loads((BASE / "report6.json").read_text())["C5_returns"]["results"]
    rows = []
    for k, lab in C5ROWS:
        cells = [_r2(R[sc][k]["r2"]) for sc in SCALES] + [f"{R[sc][k]['mae']:.4f}" for sc in SCALES]
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    _w("tab_c5_returns.tex", rows)


D1SIZES = ["1/288", "1/96", "1/24"]
D1EST = [
    ("M0b_median", "Training-median constant"),
    ("M4_bvc_t", r"Whole-bar BVC, $t_{0.25}$"),
    ("M3_bvc_normal", "Whole-bar BVC, normal"),
    ("M10_bvc1m", r"One-minute BVC, $t_{0.25}$"),
]


D1SCALE = [("M4_bvc_t", r"Whole-bar BVC, $t_{0.25}$"), ("M10_bvc1m", r"One-minute BVC, $t_{0.25}$")]


def tab_d1_volbars() -> None:
    """Supplement D1 (report7.json D1_volume_bars): approximate volume bars of 1/288, 1/96 and 1/24
    of the coin's 30-day average daily volume, closed at minute resolution within UTC days,
    main-sample coin-days of the test coins.
    Referee round 4 (S4) added the panel Scale: s, rho and the implied slope rho * sd(y) / s of the
    two t0.25 estimators, grouped by estimator as in tab_scale, from the stored metrics[key].sd,
    .corr and sd_y (formats as in tab_scale: s 3 decimals, rho and implied slope 2; no new
    computation). report7 stores sd of each estimate with ddof = 0 and sd_y with ddof = 1
    (report7.json choices.D1.metrics); tab_scale (report2) uses ddof = 0 for both. The stored values
    are used as they are; with at least 373,391 bars the difference changes no digit shown
    (checks/check_text.py)."""
    D = json.loads((BASE / "report7.json").read_text())["D1_volume_bars"]
    rows = [
        "Bars & " + " & ".join(f"{D[s]['n_bars']:,}" for s in D1SIZES) + r" \\",
        "Coins & " + " & ".join(str(D[s]["n_coins"]) for s in D1SIZES) + r" \\",
        "Median trades per bar & "
        + " & ".join(f"{D[s]['median_trades_per_bar']:,.0f}" for s in D1SIZES)
        + r" \\",
        "sd$(y)$ & " + " & ".join(f"{D[s]['sd_y']:.3f}" for s in D1SIZES) + r" \\",
        r"\midrule",
        r"\multicolumn{4}{l}{\textit{Out-of-sample $R^2$}} \\",
    ]
    for k, lab in D1EST:
        rows.append(
            f"{lab} & "
            + " & ".join(
                _r2(D[s]["metrics"][k]["r2"]) if abs(D[s]["metrics"][k]["r2"]) >= 0.005 else "0.00"
                for s in D1SIZES
            )
            + r" \\"
        )
    rows += [r"\midrule", r"\multicolumn{4}{l}{\textit{MAE}} \\"]
    for k, lab in D1EST:
        rows.append(
            f"{lab} & " + " & ".join(f"{D[s]['metrics'][k]['mae']:.4f}" for s in D1SIZES) + r" \\"
        )
    rows += [r"\midrule", r"\multicolumn{4}{l}{\textit{Scale}} \\"]
    for k, lab in D1SCALE:
        e = {s: D[s]["metrics"][k] for s in D1SIZES}
        cells = (
            (r"$s$", [f"{e[s]['sd']:.3f}" for s in D1SIZES]),
            (r"$\rho$", [f"{e[s]['corr']:.2f}" for s in D1SIZES]),
            ("implied slope", [f"{e[s]['corr'] * D[s]['sd_y'] / e[s]['sd']:.2f}" for s in D1SIZES]),
        )
        for j, (sym, vals) in enumerate(cells):
            lead = f"{lab}: " if j == 0 else r"\quad "
            rows.append(f"{lead}{sym} & " + " & ".join(vals) + r" \\")
    # Referee round 5 (m8): the minute quarters of supplement E3 (report8.json
    # E3_volume_bar_scale.minute_groups; no new computation): median minutes, implied slope and R2
    # of uncalibrated one-minute t0.25 BVC in each quarter, fewest to most.
    G = json.loads((BASE / "report8.json").read_text())["E3_volume_bar_scale"]["minute_groups"]
    assert all([g["group"] for g in G[s]] == [1, 2, 3, 4] for s in D1SIZES)
    rows += [
        r"\midrule",
        r"\multicolumn{4}{l}{\textit{One-minute BVC, $t_{0.25}$, by quarter of minutes per bar "
        r"(fewest to most)}} \\",
        "Median minutes per bar & "
        + " & ".join("/".join(f"{g['minutes_median']:.0f}" for g in G[s]) for s in D1SIZES)
        + r" \\",
        r"\quad implied slope & "
        + " & ".join(
            "/".join(f"{g['M10_bvc1m']['implied_slope']:.2f}" for g in G[s]) for s in D1SIZES
        )
        + r" \\",
        r"\quad $R^2$ & "
        + " & ".join("/".join(_r2(g["M10_bvc1m"]["r2"]) for g in G[s]) for s in D1SIZES)
        + r" \\",
    ]
    _w("tab_d1_volbars.tex", rows)


D2NU = [
    ("t0.1", r"$\nu=0.1$"),
    ("t0.25", r"$\nu=0.25$ (main)"),
    ("t0.5", r"$\nu=0.5$"),
    ("t1", r"$\nu=1$"),
    ("t5", r"$\nu=5$"),
    ("normal", "Normal"),
]


def _d2_slope(D: dict[str, Any], sc: str, k: str) -> float:
    """Implied slope rho * sd(y) / s of a D2 row from the stored corr, sd (ddof 0) and sd_y (ddof
    1), with sd_y converted to ddof 0 by sqrt((n - 1) / n) with the stored n_rows, the convention of
    report8.json choices.E4.test_coins (and of report2 scale)."""
    d, n = D[sc], D[sc]["n_rows"]
    return d[k]["corr"] * d["sd_y"] * ((n - 1) / n) ** 0.5 / d[k]["sd"]


def tab_d2_df() -> None:
    """Supplement D2 (report7.json D2_df_sensitivity): uncalibrated one-minute BVC with Student-t
    distribution functions of several degrees of freedom, on the main rows of Tables main and daily.
    Referee round 4 (S3), supplement E4: the implied slope of each row from the stored values
    (_d2_slope), 2 decimals as in tab_scale; checked against report8.json
    E4_df_training.test_coins_from_report7_D2 (no new computation)."""
    D = json.loads((BASE / "report7.json").read_text())["D2_df_sensitivity"]
    E4 = json.loads((BASE / "report8.json").read_text())["E4_df_training"][
        "test_coins_from_report7_D2"
    ]
    rows = [r"\multicolumn{13}{l}{\textit{Test coins, test period}} \\"]
    for k, lab in D2NU:
        sl = [_d2_slope(D, sc, k) for sc in SCALES]
        assert all(
            abs(x - E4[sc][k]["implied_slope"]) < 1e-12 for x, sc in zip(sl, SCALES, strict=True)
        )
        cells = (
            [_r2(D[sc][k]["r2"]) for sc in SCALES]
            + [f"{D[sc][k]['mae']:.4f}" for sc in SCALES]
            + [f"{x:.2f}" for x in sl]
        )
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    # Referee round 5 (m8): supplement E4 on the ten training coins in the training period
    # (report8.json E4_df_training.training_coins; stored r2, mae and implied_slope, no new
    # computation).
    T = json.loads((BASE / "report8.json").read_text())["E4_df_training"]["training_coins"]
    rows += [r"\midrule", r"\multicolumn{13}{l}{\textit{Training coins, training period}} \\"]
    for k, lab in D2NU:
        cells = (
            [_r2(T[sc][k]["r2"]) for sc in SCALES]
            + [f"{T[sc][k]['mae']:.4f}" for sc in SCALES]
            + [f"{T[sc][k]['implied_slope']:.2f}" for sc in SCALES]
        )
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    _w("tab_d2_df.tex", rows)


def tab_vpinrob() -> None:
    """Table vpinrob: the estimator rows of frl_tables.table_vpin_robust, then the placebo rows.
    Referee round 4 (M1, S1), supplement E1 (report8.json E1_placebo_draws): every placebo row shows
    the draw-averaged values over draws 1..100 (partial correlations: coin mean of the per-coin mean
    over draws; cross-coin: correlation of the draw-averaged mean levels with its coin-bootstrap
    interval), for the two bar-by-bar placebos of table_vpin_robust (relabelled) and the day and
    time-of-day placebos of supplement D3, whose single draws (report7.json D3_placebos) are given
    in the text."""
    P = _e1()
    rows = ft.table_vpin_robust().rstrip("\n").split("\n")
    assert len(rows) == len(ft.ROWSROB)

    def cr(e: dict[str, Any]) -> str:
        lo, hi = e["ci95"]
        return f"{ft.signed(e['corr'], 2)} [{ft.signed(lo, 2)}, {ft.signed(hi, 2)}]"

    def prow(k: str, lab: str) -> str:
        e = P[k]
        return (
            " & ".join(
                [lab]
                + [
                    ft.plain(e[c]["draw_averaged"]["mean"], 3)
                    for c in ("linear_pcorr", "loglinear_pcorr", "restarted_pcorr")
                ]
                + [
                    cr(e["cross_coin_split"]["draw_averaged"]),
                    cr(e["cross_coin_not_split"]["draw_averaged"]),
                ]
            )
            + r" \\"
        )

    out = []
    for r, (k, lab) in zip(rows, ft.ROWSROB, strict=True):
        assert r.startswith(lab + " & ")
        out.append(
            prow(k, lab.replace("shuffled in coin", "shuffled bar by bar")) if k in PLC2 else r
        )
    for k, lab in (
        ("plc_y_day", "True shares, shuffled by day"),
        ("plc_y_tod", "True shares, shuffled by time of day"),
    ):
        out.append(prow(k, lab))
    _w("tab_vpinrob_jfm.tex", out)


def tab_easley() -> None:
    """Table easley (referee round 2, m12): spot rows of frl_tables.table3 and a perpetual-futures
    panel, bar by bar (report4.json A9_easley2[coin].perp_win_W50); equal-volume buckets and the
    Easley et al. column are spot only."""
    A = ft.R4["A9_easley2"]
    rows = [r"\multicolumn{10}{l}{\textit{Spot}} \\", *ft.table3().rstrip("\n").split("\n")]
    rows += [r"\midrule", r"\multicolumn{10}{l}{\textit{Perpetual futures}} \\"]
    for c, lab in ft.EASLEY:
        p = A[c]["perp_win_W50"]
        rows.append(
            " & ".join(
                [
                    lab,
                    f"{p['level_true']:.3f}",
                    f"{p['level_normal']:.3f}",
                    "--",
                    "--",
                    "--",
                    "--",
                    ft.signed(p["corr_nonoverlap_normal"], 2),
                    ft.signed(p["corr_daily_normal"], 2),
                    ft.signed(p["net_corr_nonoverlap_normal"], 2),
                ]
            )
            + r" \\"
        )
    _w("tab_easley_jfm.tex", rows)


F2SIZES = [("5min", "5-minute bars"), ("15min", "15-minute bars"), ("1h", "Hourly bars")]
F2EST = [
    "M4_bvc_t",
    "M3_bvc_normal",
    "M5_bvc_cal",
    "M10_bvc1m",
    "M11_bvc1m_normal",
    "M12_bvc1m_cal",
    "M6_gbm",
    "M15_gbm_bvc1m",
]
F2R2 = ["M10_bvc1m", "M11_bvc1m_normal"]  # referee round 9, M1: normal columns and R2 added
F2TESTS = ["M10_vs_M0b", "M12_vs_M5"]


def tab_f2_bybit() -> None:
    """Supplement F2 (report9.json F2): a second exchange. Bybit public trades aggregated to
    minutes for 12 test coins, three nine-day windows per coin (seven evaluation days each), with
    the estimators fitted on the Binance training coins applied unchanged; the Binance rows are
    the same bars built from Binance klines. Per bar size and venue: MAE of the training-median
    constant, MAE reduction (%) relative to it of eight estimators (metrics.*.mae_reduction_vs_M0b;
    the normal whole-bar and one-minute columns were added after referee round 9, M1), R2 of
    one-minute t0.25 and normal BVC (metrics.*.r2), sd(y), the implied slopes of one-minute and
    whole-bar t0.25 BVC (metrics.*.implied_slope) and
    the Newey-West t of the two comparisons specified in addendum F (tests.*: M10 vs M0b and M12
    vs M5; one Holm adjustment over the six tests of each venue, reported in the notes)."""
    F = json.loads((BASE / "report9.json").read_text())["F2"]
    M, T = F["metrics"], F["tests"]
    rows: list[str] = []
    for j, (sc, lab) in enumerate(F2SIZES):
        if j:
            rows.append(r"\midrule")
        rows.append(r"\multicolumn{17}{l}{\textit{" + lab + r"}} \\")
        for venue, vlab in (("bybit", "Bybit"), ("binance", "Binance")):
            m = M[venue][sc]
            e = m["estimators"]
            t = T[venue]
            assert (
                abs(t[f"M10_vs_M0b_{sc}"]["pct_reduction"] - e["M10_bvc1m"]["mae_reduction_vs_M0b"])
                < 1e-12
            )
            cells = (
                [f"{e['M0b_median']['mae']:.4f}"]
                + [_m(100 * e[k]["mae_reduction_vs_M0b"]) for k in F2EST]
                + [_r2(e[k]["r2"]) for k in F2R2]
                + [f"{m['sd_y']:.3f}"]
                + [f"{e[k]['implied_slope']:.2f}" for k in ("M10_bvc1m", "M4_bvc_t")]
                + [_m(t[f"{c}_{sc}"]["t"]) for c in F2TESTS]
            )
            rows.append(f"{vlab} & " + " & ".join(cells) + r" \\")
    _w("tab_f2_bybit.tex", rows)


F3REGS = ["R1", "R2", "R3", "R4", "R5"]
F3MAIN = (
    ("vpin_M4", r"BVC-VPIN, whole-bar $t_{0.25}$", "{:+.4f}"),
    ("C", r"Concentration $\bar C$", "{:+.4f}"),
    ("vpin_y", "True VPIN", "{:+.4f}"),
    ("lrv_cur", "Log RV, current hour", "{:+.3f}"),
    ("lrv_24h", "Log RV, past 24 hours", "{:+.3f}"),
    ("lvol_ratio", "Log relative volume", "{:+.3f}"),
)
F3OTHER = (
    ("1h", "M10_bvc1m", "vpin_M10", r"1 hour, one-minute BVC, $t_{0.25}$"),
    ("1h", "M3_bvc_normal", "vpin_M3", "1 hour, whole-bar BVC, normal"),
    ("6h", "M4_bvc_t", "vpin_M4", r"6 hours, whole-bar BVC, $t_{0.25}$"),
    ("6h", "M10_bvc1m", "vpin_M10", r"6 hours, one-minute BVC, $t_{0.25}$"),
    ("6h", "M3_bvc_normal", "vpin_M3", "6 hours, whole-bar BVC, normal"),
)

F3OTHER_G = (
    ("1h", "M4_bvc_t", "vpin_M4", r"1 hour, whole-bar BVC, $t_{0.25}$"),
    ("1h", "M10_bvc1m", "vpin_M10", r"1 hour, one-minute BVC, $t_{0.25}$"),
    ("1h", "M3_bvc_normal", "vpin_M3", "1 hour, whole-bar BVC, normal"),
)


def _f3_cell(reg: dict[str, Any] | None, var: str, fmt: str = "{:+.4f}") -> str:
    """Coefficient and Driscoll-Kraay t (two decimals) of one regressor, '--' if not included."""
    if reg is None or var not in reg["params"]:
        return "--"
    p = reg["params"][var]
    return f"${fmt.format(p['coef'])}$ ({_m(p['t'], '{:.2f}')})"


def tab_f3_vpinpred() -> None:
    """Supplement F3 (report9.json F3) and addendum G1 (report9.json G): in-sample predictive
    regressions of the next hour's (and, secondary, the next six hours') log realized volatility
    on VPIN, 154 coins, hourly panel, coin and UTC hour-of-day fixed effects, VPIN and the
    concentration index standardized within coin, Driscoll-Kraay standard errors (24 hourly
    lags). Columns: R0 (controls only, G1_R0_controls_only; added after referee round 9, M2) and
    R1-R5. Upper panel: R1-R5 with the VPIN of uncalibrated whole-bar t0.25 BVC at the 1-hour
    horizon (R4 and R5 contain no BVC-VPIN and are stored under M4_bvc_t). Middle panel: the
    BVC-VPIN coefficient in R1-R3 for the other BVC versions and the 6-hour horizon, the true-VPIN
    coefficient in R3-R5 at 6 hours, and the 6-hour within R2 and observations. Lower panel
    (G1_without_controls, not specified in advance): the same regressions without the three
    volatility and volume controls."""
    J = json.loads((BASE / "report9.json").read_text())
    H = J["F3"]["horizons"]
    GH = J["G"]["horizons"]
    for hz in ("1h", "6h"):
        assert GH[hz]["sample"]["n_obs"] == H[hz]["regressions"]["M4_bvc_t"]["R1"]["n_obs"]
    A = H["1h"]["regressions"]["M4_bvc_t"]
    R0 = GH["1h"]["G1_R0_controls_only"]
    rows = [r"\multicolumn{7}{l}{\textit{Next hour; BVC-VPIN from whole-bar BVC, $t_{0.25}$}} \\"]
    for var, lab, fmt in F3MAIN:
        rows.append(
            f"{lab} & {_f3_cell(R0, var, fmt)} & "
            + " & ".join(_f3_cell(A[r], var, fmt) for r in F3REGS)
            + r" \\"
        )
    rows.append(
        r"Within $R^2$ & "
        + " & ".join(f"{x['r2_within']:.4f}" for x in [R0, *(A[r] for r in F3REGS)])
        + r" \\"
    )
    for key, lab in (("n_obs", "Coin-hours"), ("n_coins", "Coins")):
        vals = {A[r][key] for r in F3REGS} | {GH["1h"]["sample"][key]}
        assert len(vals) == 1
        rows.append(f"{lab} & " + r"\multicolumn{6}{c}{" + f"{vals.pop():,}" + r"} \\")
    rows += [
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Other BVC estimates and the next six hours}} \\",
    ]
    for hz, est, var, lab in F3OTHER:
        G = H[hz]["regressions"][est]
        rows.append(
            f"{lab} & -- & "
            + " & ".join(_f3_cell(G.get(r), var) for r in F3REGS[:3])
            + r" & -- & -- \\"
        )
    B = H["6h"]["regressions"]["M4_bvc_t"]
    R06 = GH["6h"]["G1_R0_controls_only"]
    rows.append(
        "6 hours, true VPIN & -- & " + " & ".join(_f3_cell(B[r], "vpin_y") for r in F3REGS) + r" \\"
    )
    rows.append(
        r"6 hours, within $R^2$ & "
        + " & ".join(f"{x['r2_within']:.4f}" for x in [R06, *(B[r] for r in F3REGS)])
        + r" \\"
    )
    n6 = {B[r]["n_obs"] for r in F3REGS} | {GH["6h"]["sample"]["n_obs"]}
    assert len(n6) == 1
    rows.append(r"6 hours, coin-hours & \multicolumn{6}{c}{" + f"{n6.pop():,}" + r"} \\")
    rows += [
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Without the volatility and volume controls}} \\",
    ]
    for hzn, hlab in (("1h", "1 hour"), ("6h", "6 hours")):
        W = GH[hzn]["G1_without_controls"]
        for _, est, var, lab in F3OTHER_G:
            rows.append(
                f"{hlab}{lab[len('1 hour') :]} & -- & "
                + " & ".join(_f3_cell(W[est].get(r), var) for r in F3REGS[:3])
                + r" & -- & -- \\"
            )
        M = W["M4_bvc_t"]
        if hzn == "1h":
            rows.append(
                r"1 hour, concentration $\bar C$ & -- & "
                + " & ".join(_f3_cell(M[r], "C") for r in F3REGS)
                + r" \\"
            )
        rows.append(
            f"{hlab}, true VPIN & -- & "
            + " & ".join(_f3_cell(M[r], "vpin_y") for r in F3REGS)
            + r" \\"
        )
        rows.append(
            f"{hlab}, within $R^2$ & -- & "
            + " & ".join(f"{M[r]['r2_within']:.4f}" for r in F3REGS)
            + r" \\"
        )
        assert all(
            M[r]["controls"] == [] and M[r]["n_obs"] == GH[hzn]["sample"]["n_obs"] for r in F3REGS
        )
    _w("tab_f3_vpinpred.tex", rows)


def main(check: bool = False) -> int:
    R = json.loads((BASE / "report5.json").read_text())
    tab_scale()
    tab_b0(R)
    tab_b1(R)
    tab_b2(R)
    tab_b2(R, "pooled_dk", "tabB2_pooled.tex")
    tab_b2_logratio()
    tab_main_vpin()
    tab_b3(R, "5min", "tabB3_hetero_5min.tex")
    tab_b3(R, "1h", "tabB3_hetero_1h.tex")
    tab_robust()
    tab_allest()
    tab_c5()
    tab_d1_volbars()
    tab_d2_df()
    tab_vpinrob()
    tab_easley()
    tab_f2_bybit()
    tab_f3_vpinpred()
    bad = []
    for name, txt in OUT.items():
        p = TAB / name
        if check:
            if not p.exists() or p.read_text() != txt:
                bad.append(name)
        else:
            p.write_text(txt)
    print(
        "jfm_tables:",
        "check" if check else "wrote",
        len(OUT),
        "files",
        ("differences: " + ", ".join(bad)) if bad else "no differences",
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv))
