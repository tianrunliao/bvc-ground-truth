"""The table rows of the paper, rendered from the result files in runs/orderflow/.

The paper \\input{}s the files in paper/tables/; tab_<label>.tex holds the rows of the paper's
Table <label> (tab_spot and tab_dev hold the two panels of Table spotdev), and every cell is read
from a result file of the section modules:

tab_desc                    descriptive.json descriptive_statistics
tab_main, tab_mainseq       accuracy.json metrics
tab_daily                   accuracy.json metrics (1d) and training_coins
tab_spot                    accuracy.json spot
tab_dev, tab_other          accuracy.json training_coins; metrics
tab_allest                  accuracy.json metrics
tab_bybit                   accuracy.json bybit
tab_pairwise                tests.json pairwise
tab_scale                   mechanism.json scale
tab_elastic                 mechanism.json elasticity
tab_moder, tab_pooled       mechanism.json moderation
tab_moderlog                mechanism.json moderation_log_ratio
tab_deciles                 mechanism.json volume_deciles
tab_hetero, tab_hetero1h    heterogeneity.json groups (and funding_times)
tab_vpin, tab_vpinseq       vpin.json equal_volume_buckets, normal_whole_bar and placebo_draws
tab_vpin1m                  vpin.json one_minute_bars
tab_vpinrob                 vpin.json equal_volume_buckets, log_and_restarted,
                            cross_coin_not_split and placebo_draws
tab_easley                  easley.json bar_by_bar, spot_taker and spot_equal_volume_buckets
tab_vpinpred                vpin_prediction.json regressions and controls
tab_robust                  tests.json pairwise, robustness.json negative_days and
                            previous_day_universe, descriptive.json ground_truth, accuracy.json
                            training_coins and spot
tab_returns                 robustness.json return_definitions
tab_volbars                 robustness.json volume_bars and volume_bar_scale
tab_dfsens                  robustness.json degrees_of_freedom and degrees_of_freedom_training

Usage: python -m orderflow.tables [--check]   (--check renders to memory and compares with the
                                                files in paper/tables/)
"""

import functools
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

BASE = Path(__file__).resolve().parents[2] / "runs" / "orderflow"
TAB = Path(__file__).resolve().parents[2] / "paper" / "tables"
SCALES = ["5min", "15min", "1h", "1d"]
OUT: dict[str, str] = {}


@functools.cache
def result(module: str) -> dict[str, Any]:
    """The result file runs/orderflow/<module>.json of a section module (read once)."""
    return json.loads((BASE / f"{module}.json").read_text())


def _w(name: str, rows: list[str]) -> None:
    OUT[name] = "\n".join(rows) + "\n"


def _r2(v: float) -> str:
    return f"${v:.2f}$" if v < 0 else f"{v:.2f}"


def _m(v: float, fmt: str = "{:.1f}") -> str:
    t = fmt.format(v)
    return f"${t}$" if t.startswith("-") else t


def f4(x: float) -> str:
    return f"{x:.4f}"


def fr2(x: float) -> str:
    s = f"{x:.1f}" if abs(x) >= 10 else f"{x:.2f}"
    s = "0.00" if s in ("-0.00", "0.00") else s
    return f"${s}$" if s.startswith("-") else s


def bold(s: str) -> str:
    return f"\\textbf{{{s}}}"


def plain(x: float, d: int) -> str:
    s = f"{x:.{d}f}"
    s = "0." + "0" * d if s == "-0." + "0" * d else s
    return f"${s}$" if s.startswith("-") else s


def signed(x: float, d: int) -> str:
    s = f"{x:+.{d}f}"
    s = s.replace("+0." + "0" * d, "0." + "0" * d).replace("-0." + "0" * d, "0." + "0" * d)
    return f"${s}$" if s[0] in "+-" else s


def ci(v: dict[str, Any], key: str) -> str:
    lo, hi = v[key + "_ci95"]
    return f"{signed(v[key], 2)} [{signed(lo, 2)}, {signed(hi, 2)}]"


# --------------------------------------------------------------------------- Section 3


def tab_desc() -> None:
    DS = result("descriptive")["descriptive_statistics"]
    rows = []
    for samp, lab in (
        ("training_coins_training_period", "Training coins, 2021--22"),
        ("test_coins_test_period", "Test coins, 2023--26"),
        ("spot_five_coins", "Spot, five coins"),
    ):
        for j, sc in enumerate(SCALES):
            d = DS[samp][sc]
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
    _w("tab_desc.tex", rows)


# --------------------------------------------------------------------------- Section 6
MAIN_ROWS = [
    ("M0b_median", "Training-median constant"),
    ("M3_bvc_normal", "Whole-bar BVC, normal"),
    ("M4_bvc_t", "Whole-bar BVC, $t_{0.25}$"),
    ("M4c_bvc_tfine", "Whole-bar BVC, d.f.\\ fitted"),
    ("M5_bvc_cal", "Whole-bar BVC, calibrated"),
    ("M11_bvc1m_normal", "One-minute BVC, normal"),
    ("M10_bvc1m", "One-minute BVC, $t_{0.25}$"),
    ("M12_bvc1m_cal", "One-minute BVC, calibrated"),
    ("M14_ols_bvc1m", "Linear, features + one-min.\\ BVC"),
    ("M15_gbm_bvc1m", "LightGBM, features + one-min.\\ BVC"),
    ("M6_gbm", "LightGBM, bar features"),
    ("M9_mamba", "Mamba-style block, 32 bars"),
    ("M16_intra_lstm", "LSTM, 60 minutes in the hour"),
]
INTRA = ["5min", "15min", "1h"]


def main_rows() -> str:
    cells, best = {}, {}
    for rule in INTRA:
        for key, _ in MAIN_ROWS:
            if key.startswith("M16") and rule != "1h":
                continue
            src = result("accuracy")["metrics"]["1h_full60" if key.startswith("M16") else rule]
            if key not in src:
                continue
            m = src[key]
            cells[(key, rule)] = (m["mae"], m["vw_mae"], m["r2"])
        cand = [k for k, _ in MAIN_ROWS if (k, rule) in cells and k != "M0b_median"]
        best[rule] = (
            min(cand, key=lambda k: cells[(k, rule)][0]),
            min(cand, key=lambda k: cells[(k, rule)][1]),
            max(cand, key=lambda k: cells[(k, rule)][2]),
        )
    lines = []
    for key, lab in MAIN_ROWS:
        row = [lab]
        for rule in INTRA:
            if (key, rule) not in cells:
                row += ["--"] * 3
                continue
            mae, vw, r2 = cells[(key, rule)]
            vals = [f4(mae), f4(vw), fr2(r2)]
            row += [bold(v) if best[rule][i] == key else v for i, v in enumerate(vals)]
        lines.append(" & ".join(row) + r" \\")
    return "\n".join(lines) + "\n"


SEQ1 = (
    "M9_mamba",
    "M16_intra_lstm",
)  # sequence-model rows of MAIN_ROWS (Mamba-style block, intrabar LSTM)
SEQ2 = ("M9_mamba",)  # sequence-model row of VPIN_ROWS (the shuffled-estimate placebo stays)


def tab_main_vpin() -> None:
    """Tables main and vpin without the sequence-model rows, which form Tables mainseq and
    vpinseq. The rows are the lines rendered by main_rows and vpin_rows (one line per
    entry of MAIN_ROWS and VPIN_ROWS). Bold marks the best value per column in main_rows;
    no sequence-model cell is bold, so the bold cells of Table main are also the best
    among the rows it keeps."""
    t1 = main_rows().splitlines()
    assert len(t1) == len(MAIN_ROWS)
    seq = [line for line, r in zip(t1, MAIN_ROWS, strict=True) if r[0] in SEQ1]
    assert len(seq) == len(SEQ1) and not any("\\textbf" in line for line in seq)
    _w("tab_main.tex", [line for line, r in zip(t1, MAIN_ROWS, strict=True) if r[0] not in SEQ1])
    _w("tab_mainseq.tex", seq)
    t2 = vpin_rows().splitlines()
    assert len(t2) == len(VPIN_ROWS)
    seq = [line for line, r in zip(t2, VPIN_ROWS, strict=True) if r is not None and r[0] in SEQ2]
    assert len(seq) == len(SEQ2)
    t2 = _vpin_placebo_draws(t2)
    _w(
        "tab_vpin.tex",
        [line for line, r in zip(t2, VPIN_ROWS, strict=True) if r is None or r[0] not in SEQ2],
    )
    _w("tab_vpinseq.tex", seq)


DAILY_ROWS = [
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


def tab_daily() -> None:
    T, D = result("accuracy")["metrics"]["1d"], result("accuracy")["training_coins"]["1d"]
    lines = []
    for k, lab in DAILY_ROWS:
        t = T[k]
        dev = [f4(D[k]["mae"]), fr2(D[k]["r2"])] if k in D else ["--", "--"]
        lines.append(" & ".join([lab, f4(t["mae"]), f4(t["vw_mae"]), fr2(t["r2"]), *dev]) + r" \\")
    _w("tab_daily.tex", lines)


SPOT_ROWS = [
    ("M0b_median", "Training-median constant"),
    ("M4_bvc_t", "Whole-bar BVC, $t_{0.25}$"),
    ("M3_bvc_normal", "Whole-bar BVC, normal"),
    ("M5_bvc_cal", "Whole-bar BVC, calibrated"),
    ("M10_bvc1m", "One-minute BVC, $t_{0.25}$"),
    ("M11_bvc1m_normal", "One-minute BVC, normal"),
    ("M12_bvc1m_cal", "One-minute BVC, calibrated"),
]


def tab_spot() -> None:
    """Out-of-sample R^2 on Binance spot (accuracy.json spot), five coins, every estimator
    fitted on perpetuals."""
    S = result("accuracy")["spot"]
    lines = []
    for k, lab in SPOT_ROWS:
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
    _w("tab_spot.tex", lines)


DEV_ROWS = [
    ("M5_bvc_cal", "Whole-bar BVC, calibrated"),
    ("M10_bvc1m", "One-minute BVC, $t_{0.25}$"),
    ("M12_bvc1m_cal", "One-minute BVC, calibrated"),
    ("M14_ols_bvc1m", "Linear, features + one-min.\\ BVC"),
    ("M15_gbm_bvc1m", "LightGBM, features + one-min.\\ BVC"),
    ("M6_gbm", "LightGBM, bar features"),
]


def tab_dev() -> None:
    D = result("accuracy")["training_coins"]
    lines = []
    for k, lab in DEV_ROWS:
        lines.append(
            " & ".join([lab] + [fr2(D[r][k]["r2"]) for r in ("5min", "15min", "1h", "1d")]) + r" \\"
        )
    _w("tab_dev.tex", lines)


# --------------------------------------------------------------------------- Section 7


def tab_scale() -> None:
    S = result("mechanism")["scale"]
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


def tab_elastic() -> None:
    EL = result("mechanism")["elasticity"]
    rows = []
    for key, lab in (
        ("y", "True share $y$"),
        ("M4_bvc_t", r"Whole-bar BVC, $t_{0.25}$"),
        ("M10_bvc1m", r"One-minute BVC, $t_{0.25}$"),
        ("M15_gbm_bvc1m", "LightGBM, features + one-min.\\ BVC"),
    ):
        cells = []
        for sc in ("5min", "1h"):
            g = EL[sc]["by_trades"]["gamma"][key]
            cells.append(f"${g['gamma']:+.3f}$ & ({g['se']:.3f})")
        for sc in ("5min", "1h"):
            g = EL[sc]["robust_by_relative_volume"]["gamma"][key]
            cells.append(f"${g['gamma']:+.3f}$ & ({g['se']:.3f})")
        rows.append(lab + " & " + " & ".join(cells) + r" \\")
    rows.append(r"\midrule")
    d = [EL[sc]["by_trades"]["gamma_M4_minus_gamma_y"] for sc in ("5min", "1h")]
    rows.append(
        r"Whole-bar minus true & "
        + " & ".join(f"${x['diff']:+.3f}$ & ({x['se']:.3f})" for x in d)
        + r" & & & & \\"
    )
    rows.append(r"\midrule")
    rows.append(
        r"Cells (coins) & \multicolumn{2}{c}{" + f"{EL['5min']['by_trades']['n_cells']:,} "
        f"({EL['5min']['by_trades']['n_coins_with_cells']})"
        + r"} & \multicolumn{2}{c}{"
        + f"{EL['1h']['by_trades']['n_cells']:,} ({EL['1h']['by_trades']['n_coins_with_cells']})"
        + r"} & \multicolumn{2}{c}{"
        + f"{EL['5min']['robust_by_relative_volume']['n_cells']:,}"
        + r"} & \multicolumn{2}{c}{"
        + f"{EL['1h']['robust_by_relative_volume']['n_cells']:,}"
        + r"} \\"
    )
    _w("tab_elastic.tex", rows)


CMP = (
    ("C-a", "C-a: whole-bar $t_{0.25}$ vs constant"),
    ("C-b", "C-b: one-minute $t_{0.25}$ vs constant"),
    ("C-c", "C-c: one-min.\\ cal.\\ vs whole-bar cal."),
    ("C-d", "C-d: LightGBM vs one-min.\\ cal."),
)


def tab_moder(kind: str = "fe_dk", name: str = "tab_moder.tex") -> None:
    MO = result("mechanism")["moderation"]
    rows = []
    for sc, lab in (("5min", "5-minute bars"), ("1h", "Hourly bars")):
        rows.append(r"\multicolumn{8}{l}{\emph{" + lab + r"}} \\")
        for c, clab in CMP:
            e = MO[sc][c][kind]
            xs = (["const"] if kind == "pooled_dk" else []) + ["x1", "x2", "x3", "x4", "x5"]
            cells = [f"${e['coef'][x]['beta']:+.3f}$ ({_m(e['coef'][x]['t'])})" for x in xs]
            r2 = e["r2_within"] if kind == "fe_dk" else e["r2"]
            rows.append(
                f"{clab} & ${MO[sc][c]['mean_d_pp']:+.3f}$ & "
                + " & ".join(cells)
                + f" & {r2:.2f}"
                + r" \\"
                if kind == "fe_dk"
                else f"{clab} & " + " & ".join(cells) + f" & {r2:.2f}" + r" \\"
            )
        if sc == "5min":
            rows.append(r"\midrule")
    _w(name, rows)


# --------------------------------------------------------------------------- Section 8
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


def tab_hetero(sc: str, name: str) -> None:
    res = result("heterogeneity")["groups"]["results"][sc]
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
        F = result("heterogeneity")["funding_times"]  # actual settlement times
        rows.append(r"\midrule")
        rows.append(_hrow("Bars at funding times (no test)", F["funding_bars"], full=False))
        rows.append(_hrow("Other bars (no test)", F["other_bars"], full=False))
    _w(name, rows)


# --------------------------------------------------------------------------- Section 9
VPIN_ROWS = [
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


def vpin_rows() -> str:
    A = result("vpin")["equal_volume_buckets"]
    lines = []
    for r in VPIN_ROWS:
        if r is None:
            lines.append(r"\midrule")
            continue
        k, lab = r
        v = result("vpin")["normal_whole_bar"][k] if k == "M3_bvc_normal" else A[k]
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


PLC2 = ("plc_M4", "plc_M9", "plc_y", "plc_y_day")


def _placebo_draws() -> dict[str, Any]:
    return result("vpin")["placebo_draws"]["placebos"]


def _vpin_placebo_draws(t2: list[str]) -> list[str]:
    """The four placebo rows of Table vpin show the draw-averaged values (vpin.json
    placebo_draws; per coin the mean over draws 1..100, then the coin mean; cross-coin:
    correlation of the draw-averaged mean levels) of the raw within-coin correlation, the
    linear partial correlation and the split cross-coin correlation, in the formats of
    vpin_rows. Concentration correlation and level bias were not computed over draws
    (vpin.json choices.placebo_draws.columns_not_computed), so those two cells keep the
    single draw of seed 0 (vpin.json equal_volume_buckets), as stated in the table note."""
    P, A = _placebo_draws(), result("vpin")["equal_volume_buckets"]
    out = list(t2)
    for i, r in enumerate(VPIN_ROWS):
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
                    plain(e["linear_pcorr"]["draw_averaged"]["mean"], 3),
                    f"{v['corr_vc']:.2f}",
                    signed(v["bias"], 3),
                    signed(e["cross_coin_split"]["draw_averaged"]["corr"], 2),
                ]
            )
            + r" \\"
        )
    return out


def tab_vpin1m() -> None:
    B = result("vpin")["one_minute_bars"]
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
    _w("tab_vpin1m.tex", lines)


VPINROB_ROWS = [
    ("M4_bvc_t", "Whole-bar BVC, $t_{0.25}$"),
    ("M5_bvc_cal", "Whole-bar BVC, calibrated"),
    ("M10_bvc1m", "One-minute BVC, $t_{0.25}$"),
    ("M12_bvc1m_cal", "One-minute BVC, calibrated"),
    ("M15_gbm_bvc1m", "LightGBM, features + one-min.\\ BVC"),
    ("plc_y", "True shares, shuffled in coin"),
    ("plc_M4", "Whole-bar BVC, shuffled in coin"),
]


def vpinrob_rows() -> str:
    EQ, LOGP, GAP, NS = (
        result("vpin")["equal_volume_buckets"],
        result("vpin")["log_and_restarted"]["log_pcorr"],
        result("vpin")["log_and_restarted"]["gap_reset"],
        result("vpin")["cross_coin_not_split"],
    )
    lines = []
    for k, lab in VPINROB_ROWS:
        nos = ci(NS[k], "cross_symbol_level_corr") if k in NS else "--"
        lines.append(
            " & ".join(
                [
                    lab,
                    plain(EQ[k]["pcorr"], 3),
                    plain(LOGP[k]["mean"], 3),
                    plain(GAP[k]["pcorr"], 3),
                    ci(EQ[k], "cross_symbol_level_corr"),
                    nos,
                ]
            )
            + r" \\"
        )
    return "\n".join(lines) + "\n"


def tab_vpinrob() -> None:
    """Table vpinrob: the estimator rows of vpinrob_rows, then the placebo rows. Every
    placebo row shows the draw-averaged values over draws 1..100 (vpin.json placebo_draws;
    partial correlations: coin mean of the per-coin mean over draws; cross-coin:
    correlation of the draw-averaged mean levels with its coin-bootstrap interval), for
    the two bar-by-bar placebos of vpinrob_rows (relabelled) and the day and time-of-day
    placebos, whose single draws (vpin.json placebos) are given in the text."""
    P = _placebo_draws()
    rows = vpinrob_rows().rstrip("\n").split("\n")
    assert len(rows) == len(VPINROB_ROWS)

    def cr(e: dict[str, Any]) -> str:
        lo, hi = e["ci95"]
        return f"{signed(e['corr'], 2)} [{signed(lo, 2)}, {signed(hi, 2)}]"

    def prow(k: str, lab: str) -> str:
        e = P[k]
        return (
            " & ".join(
                [lab]
                + [
                    plain(e[c]["draw_averaged"]["mean"], 3)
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
    for r, (k, lab) in zip(rows, VPINROB_ROWS, strict=True):
        assert r.startswith(lab + " & ")
        out.append(
            prow(k, lab.replace("shuffled in coin", "shuffled bar by bar")) if k in PLC2 else r
        )
    for k, lab in (
        ("plc_y_day", "True shares, shuffled by day"),
        ("plc_y_tod", "True shares, shuffled by time of day"),
    ):
        out.append(prow(k, lab))
    _w("tab_vpinrob.tex", out)


# --------------------------------------------------------------------------- Section 10
EASLEY = [
    ("BTCUSDT", "BTC"),
    ("ETHUSDT", "ETH"),
    ("SOLUSDT", "SOL"),
    ("XRPUSDT", "XRP"),
    ("ADAUSDT", "ADA"),
]


def easley_spot_rows() -> str:
    A, B, E = (
        result("easley")["bar_by_bar"],
        result("easley")["spot_taker"],
        result("easley")["spot_equal_volume_buckets"],
    )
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


def tab_easley() -> None:
    """Table easley: the spot rows of easley_spot_rows and a perpetual-futures panel, bar by
    bar (easley.json bar_by_bar[coin].perp_win_W50); equal-volume buckets and the Easley et
    al. column are spot only."""
    A = result("easley")["bar_by_bar"]
    rows = [r"\multicolumn{10}{l}{\textit{Spot}} \\", *easley_spot_rows().rstrip("\n").split("\n")]
    rows += [r"\midrule", r"\multicolumn{10}{l}{\textit{Perpetual futures}} \\"]
    for c, lab in EASLEY:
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
                    signed(p["corr_nonoverlap_normal"], 2),
                    signed(p["corr_daily_normal"], 2),
                    signed(p["net_corr_nonoverlap_normal"], 2),
                ]
            )
            + r" \\"
        )
    _w("tab_easley.tex", rows)


# --------------------------------------------------------------------------- Section 12
RCMP = (
    ("M12_bvc1m_cal_vs_M5_bvc_cal", "M12_bvc1m_cal", "M5_bvc_cal"),
    ("M10_bvc1m_vs_M0b_median", "M10_bvc1m", "M0b_median"),
    ("M15_gbm_bvc1m_vs_M12_bvc1m_cal", "M15_gbm_bvc1m", "M12_bvc1m_cal"),
)


def tab_robust() -> None:
    """Table robust: robustness of the main MAE reductions, collected from the stored
    results (no computation). Sources per row:
    tests.json pairwise[<scale>_<a>_vs_<b>].{pct_reduction, ci95, symbol_win_share_30d,
    vw_reduction};
    robustness.json negative_days[<scale>_<comparison>].share_negative_days;
    robustness.json previous_day_universe[<scale>][<comparison>].prev_day;
    descriptive.json ground_truth.sensitivity[<scale>][drop_top1pct_abs_z |
    drop_top1pct_rel_volume][<comparison>].pct_reduction;
    accuracy.json training_coins[<scale>][model].mae (1 - mae_a / mae_b);
    accuracy.json spot[<scale>].{red_M12_vs_M5, red_M10_vs_M0b}."""
    C = result("tests")["pairwise"]
    ROB = result("robustness")
    ACC = result("accuracy")

    def cmp(name: str, sc: str) -> dict[str, Any]:
        return C[f"{sc}_{name}"]

    def row(lab: str, f: Callable[[str, str, str, str], str]) -> str:
        cells = [f(sc, c, a, b) for sc in ("5min", "1h") for c, a, b in RCMP]
        return lab + " & " + " & ".join(cells) + r" \\"

    def pct(v: float, fmt: str = "{:.1f}") -> str:
        return _m(100 * v, fmt)

    sens = result("descriptive")["ground_truth"]["sensitivity"]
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
            lambda sc, c, a, b: pct(ROB["negative_days"][f"{sc}_{c}"]["share_negative_days"]),
        ),
        r"\midrule",
        row(
            "Previous day's universe",
            lambda sc, c, a, b: pct(ROB["previous_day_universe"][sc][c]["prev_day"]),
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
            lambda sc, c, a, b: pct(
                1 - ACC["training_coins"][sc][a]["mae"] / ACC["training_coins"][sc][b]["mae"]
            ),
        ),
        row(
            "Spot, five training coins, 2021--23",
            lambda sc, c, a, b: (
                pct(
                    ACC["spot"][sc][
                        {
                            "M12_bvc1m_cal_vs_M5_bvc_cal": "red_M12_vs_M5",
                            "M10_bvc1m_vs_M0b_median": "red_M10_vs_M0b",
                        }[c]
                    ]
                )
                if c != "M15_gbm_bvc1m_vs_M12_bvc1m_cal"
                else "--"
            ),
        ),
    ]
    _w("tab_robust.tex", rows)


RETURN_ROWS = [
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


def tab_returns() -> None:
    """Table returns (robustness.json return_definitions): uncalibrated BVC under other return
    and sigma definitions."""
    R = result("robustness")["return_definitions"]["results"]
    rows = []
    for k, lab in RETURN_ROWS:
        cells = [_r2(R[sc][k]["r2"]) for sc in SCALES] + [f"{R[sc][k]['mae']:.4f}" for sc in SCALES]
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    _w("tab_returns.tex", rows)


VOLBAR_SIZES = ["1/288", "1/96", "1/24"]
VOLBAR_ROWS = [
    ("M0b_median", "Training-median constant"),
    ("M4_bvc_t", r"Whole-bar BVC, $t_{0.25}$"),
    ("M3_bvc_normal", "Whole-bar BVC, normal"),
    ("M10_bvc1m", r"One-minute BVC, $t_{0.25}$"),
]
VOLBAR_SCALE = [
    ("M4_bvc_t", r"Whole-bar BVC, $t_{0.25}$"),
    ("M10_bvc1m", r"One-minute BVC, $t_{0.25}$"),
]


def tab_volbars() -> None:
    """Table volbars (robustness.json volume_bars): approximate volume bars of 1/288, 1/96 and
    1/24 of the coin's 30-day average daily volume, closed at minute resolution within UTC
    days, main-sample coin-days of the test coins.
    Panel Scale: s, rho and the implied slope rho * sd(y) / s of the two t0.25 estimators,
    grouped by estimator as in tab_scale, from the stored metrics[key].sd, .corr and sd_y
    (formats as in tab_scale: s 3 decimals, rho and implied slope 2). volume_bars stores sd
    of each estimate with ddof = 0 and sd_y with ddof = 1 (robustness.json
    choices.volume_bars.metrics); tab_scale (mechanism.json scale) uses ddof = 0 for both.
    The stored values are used as they are; with at least 373,391 bars the difference
    changes no digit shown (checks/check_text.py)."""
    D = result("robustness")["volume_bars"]
    rows = [
        "Bars & " + " & ".join(f"{D[s]['n_bars']:,}" for s in VOLBAR_SIZES) + r" \\",
        "Coins & " + " & ".join(str(D[s]["n_coins"]) for s in VOLBAR_SIZES) + r" \\",
        "Median trades per bar & "
        + " & ".join(f"{D[s]['median_trades_per_bar']:,.0f}" for s in VOLBAR_SIZES)
        + r" \\",
        "sd$(y)$ & " + " & ".join(f"{D[s]['sd_y']:.3f}" for s in VOLBAR_SIZES) + r" \\",
        r"\midrule",
        r"\multicolumn{4}{l}{\textit{Out-of-sample $R^2$}} \\",
    ]
    for k, lab in VOLBAR_ROWS:
        rows.append(
            f"{lab} & "
            + " & ".join(
                _r2(D[s]["metrics"][k]["r2"]) if abs(D[s]["metrics"][k]["r2"]) >= 0.005 else "0.00"
                for s in VOLBAR_SIZES
            )
            + r" \\"
        )
    rows += [r"\midrule", r"\multicolumn{4}{l}{\textit{MAE}} \\"]
    for k, lab in VOLBAR_ROWS:
        rows.append(
            f"{lab} & "
            + " & ".join(f"{D[s]['metrics'][k]['mae']:.4f}" for s in VOLBAR_SIZES)
            + r" \\"
        )
    rows += [r"\midrule", r"\multicolumn{4}{l}{\textit{Scale}} \\"]
    for k, lab in VOLBAR_SCALE:
        e = {s: D[s]["metrics"][k] for s in VOLBAR_SIZES}
        cells = (
            (r"$s$", [f"{e[s]['sd']:.3f}" for s in VOLBAR_SIZES]),
            (r"$\rho$", [f"{e[s]['corr']:.2f}" for s in VOLBAR_SIZES]),
            (
                "implied slope",
                [f"{e[s]['corr'] * D[s]['sd_y'] / e[s]['sd']:.2f}" for s in VOLBAR_SIZES],
            ),
        )
        for j, (sym, vals) in enumerate(cells):
            lead = f"{lab}: " if j == 0 else r"\quad "
            rows.append(f"{lead}{sym} & " + " & ".join(vals) + r" \\")
    # the minute quarters (robustness.json volume_bar_scale.minute_groups): median minutes,
    # implied slope and R2 of uncalibrated one-minute t0.25 BVC in each quarter, fewest to most.
    G = result("robustness")["volume_bar_scale"]["minute_groups"]
    assert all([g["group"] for g in G[s]] == [1, 2, 3, 4] for s in VOLBAR_SIZES)
    rows += [
        r"\midrule",
        r"\multicolumn{4}{l}{\textit{One-minute BVC, $t_{0.25}$, by quarter of minutes per bar "
        r"(fewest to most)}} \\",
        "Median minutes per bar & "
        + " & ".join("/".join(f"{g['minutes_median']:.0f}" for g in G[s]) for s in VOLBAR_SIZES)
        + r" \\",
        r"\quad implied slope & "
        + " & ".join(
            "/".join(f"{g['M10_bvc1m']['implied_slope']:.2f}" for g in G[s]) for s in VOLBAR_SIZES
        )
        + r" \\",
        r"\quad $R^2$ & "
        + " & ".join("/".join(_r2(g["M10_bvc1m"]["r2"]) for g in G[s]) for s in VOLBAR_SIZES)
        + r" \\",
    ]
    _w("tab_volbars.tex", rows)


DF_ROWS = [
    ("t0.1", r"$\nu=0.1$"),
    ("t0.25", r"$\nu=0.25$ (main)"),
    ("t0.5", r"$\nu=0.5$"),
    ("t1", r"$\nu=1$"),
    ("t5", r"$\nu=5$"),
    ("normal", "Normal"),
]


def _df_slope(D: dict[str, Any], sc: str, k: str) -> float:
    """Implied slope rho * sd(y) / s of a degrees_of_freedom row from the stored corr, sd
    (ddof 0) and sd_y (ddof 1), with sd_y converted to ddof 0 by sqrt((n - 1) / n) with the
    stored n_rows, the convention of robustness.json
    choices.degrees_of_freedom_training.test_coins (and of mechanism.json scale)."""
    d, n = D[sc], D[sc]["n_rows"]
    return d[k]["corr"] * d["sd_y"] * ((n - 1) / n) ** 0.5 / d[k]["sd"]


def tab_dfsens() -> None:
    """Table dfsens (robustness.json degrees_of_freedom): uncalibrated one-minute BVC with
    Student-t distribution functions of several degrees of freedom, on the main rows of
    Tables main and daily, with the implied slope of each row from the stored values
    (_df_slope), 2 decimals as in tab_scale, checked against robustness.json
    degrees_of_freedom_training.test_coins."""
    D = result("robustness")["degrees_of_freedom"]
    TC = result("robustness")["degrees_of_freedom_training"]["test_coins"]
    rows = [r"\multicolumn{13}{l}{\textit{Test coins, test period}} \\"]
    for k, lab in DF_ROWS:
        sl = [_df_slope(D, sc, k) for sc in SCALES]
        assert all(
            abs(x - TC[sc][k]["implied_slope"]) < 1e-12 for x, sc in zip(sl, SCALES, strict=True)
        )
        cells = (
            [_r2(D[sc][k]["r2"]) for sc in SCALES]
            + [f"{D[sc][k]['mae']:.4f}" for sc in SCALES]
            + [f"{x:.2f}" for x in sl]
        )
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    # the ten training coins in the training period (degrees_of_freedom_training
    # training_coins; stored r2, mae and implied_slope)
    T = result("robustness")["degrees_of_freedom_training"]["training_coins"]
    rows += [r"\midrule", r"\multicolumn{13}{l}{\textit{Training coins, training period}} \\"]
    for k, lab in DF_ROWS:
        cells = (
            [_r2(T[sc][k]["r2"]) for sc in SCALES]
            + [f"{T[sc][k]['mae']:.4f}" for sc in SCALES]
            + [f"{T[sc][k]['implied_slope']:.2f}" for sc in SCALES]
        )
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    _w("tab_dfsens.tex", rows)


# --------------------------------------------------------------------------- Appendices B and C
OTHER_ROWS = [
    ("M0_const", "Constant 0.5"),
    ("M1_tick", "Bar-sign rule"),
    ("M2_clv", "Close location in range"),
    ("M7_mlp", "MLP, bar features"),
    ("M8_lstm", "LSTM, 32 bars"),
]


def tab_other() -> None:
    M = result("accuracy")["metrics"]
    lines = []
    for k, lab in OTHER_ROWS:
        row = [lab]
        for r in ("5min", "15min", "1h", "1d"):
            row += [f4(M[r][k]["mae"]), fr2(M[r][k]["r2"])] if k in M[r] else ["--", "--"]
        lines.append(" & ".join(row) + r" \\")
    _w("tab_other.tex", lines)


PAIRWISE = [
    ("M12_bvc1m_cal", "M5_bvc_cal", "One-minute calibrated vs whole-bar calibrated"),
    ("M10_bvc1m", "M0b_median", "One-minute $t_{0.25}$ vs training-median constant"),
    ("M4_bvc_t", "M0b_median", "Whole-bar $t_{0.25}$ vs training-median constant"),
    ("M5_bvc_cal", "M4c_bvc_tfine", "Whole-bar calibrated vs whole-bar d.f.\\ fitted"),
    ("M15_gbm_bvc1m", "M12_bvc1m_cal", "LightGBM + one-min.\\ BVC vs one-minute calibrated"),
    ("M14_ols_bvc1m", "M12_bvc1m_cal", "Linear + one-min.\\ BVC vs one-minute calibrated"),
    (
        "M15_gbm_bvc1m",
        "M14_ols_bvc1m",
        "LightGBM + one-min.\\ BVC vs linear + one-min.\\ BVC",
    ),
    ("M6_gbm", "M13_ols", "LightGBM vs linear, bar features"),
    ("M6_gbm", "M12_bvc1m_cal", "LightGBM, bar features vs one-minute calibrated"),
    ("M9_mamba", "M6_gbm", "Mamba-style block vs LightGBM, bar features"),
    ("M17_intra_mamba", "M12_bvc1m_cal", "Intrabar Mamba-style vs one-minute calibrated"),
    (
        "M17_intra_mamba",
        "M15_gbm_bvc1m",
        "Intrabar Mamba-style vs LightGBM + one-min.\\ BVC",
    ),
    ("M16_intra_lstm", "M15_gbm_bvc1m", "Intrabar LSTM vs LightGBM + one-min.\\ BVC"),
]


def tab_pairwise() -> None:
    """The 41 comparisons of Table pairwise (tests.json pairwise)."""
    C = result("tests")["pairwise"]
    lines, n = [], 0
    for a, b, lab in PAIRWISE:
        row = [lab]
        for r in ("5min", "15min", "1h", "1d"):
            k = f"{r}_{a}_vs_{b}"
            if k in C:
                n += 1
                row.append(f"{plain(100 * C[k]['pct_reduction'], 1)} ({plain(C[k]['t'], 1)})")
            else:
                row.append("--")
        lines.append(" & ".join(row) + r" \\")
    assert n == len(C) == 41, (n, len(C))
    _w("tab_pairwise.tex", lines)


def tab_deciles() -> None:
    lines = []
    for d in result("mechanism")["volume_deciles"]["5min"]:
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
    _w("tab_deciles.tex", lines)


def tab_moderlog() -> None:
    """Table moderlog (mechanism.json moderation_log_ratio): comparison C-c with 100 times the
    coin-day log ratio of MAEs as the dependent variable, coin fixed effects."""
    LR = result("mechanism")["moderation_log_ratio"]
    rows = []
    for sc, lab in (("5min", "5-minute bars"), ("1h", "Hourly bars")):
        L = LR[sc]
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
    _w("tab_moderlog.tex", rows)


ALLEST = [
    ("M0_const", "Constant 0.5"),
    ("M0b_median", "Training-median constant"),
    ("M1_tick", "Bar-sign rule"),
    ("M1c_tick_cal", "Bar-sign rule, calibrated"),
    ("M2_clv", "Close location in range"),
    ("M2c_clv_cal", "Close location, calibrated"),
    ("M3_bvc_normal", "Whole-bar BVC, normal"),
    ("M3c_bvcn_cal", "Whole-bar BVC, normal, calibrated"),
    ("M4_bvc_t", "Whole-bar BVC, $t_{0.25}$"),
    ("M4b_bvc_tfit", "Whole-bar BVC, d.f.\\ fitted, grid 0.05--5"),
    ("M4c_bvc_tfine", "Whole-bar BVC, d.f.\\ fitted, grid 0.001--5"),
    ("M5_bvc_cal", "Whole-bar BVC, calibrated"),
    ("M11_bvc1m_normal", "One-minute BVC, normal"),
    ("M10_bvc1m", "One-minute BVC, $t_{0.25}$"),
    ("M12_bvc1m_cal", "One-minute BVC, calibrated"),
    ("M13_ols", "Linear, bar features"),
    ("M14_ols_bvc1m", "Linear, features + one-min.\\ BVC"),
    ("M6_gbm", "LightGBM, bar features"),
    ("M15_gbm_bvc1m", "LightGBM, features + one-min.\\ BVC"),
    ("M7_mlp", "MLP, bar features"),
    ("M8_lstm", "LSTM, 32 bars"),
    ("M9_mamba", "Mamba-style block, 32 bars"),
    ("M16_intra_lstm", "LSTM, 60 minutes in the hour"),
    ("M17_intra_mamba", "Intrabar Mamba-style block"),
]


def tab_allest() -> None:
    """Every estimator evaluated on the test coins (accuracy.json metrics; the intrabar models
    on metrics['1h_full60'], the hours with all 60 minutes). Columns: R2 and MAE at 5 min,
    15 min, 1 h, 1 d; '--' = not evaluated."""
    M = result("accuracy")["metrics"]
    rows = []
    for key, lab in ALLEST:
        r2, mae = [], []
        for sc in SCALES:
            src = M["1h_full60"] if key.startswith(("M16", "M17")) and sc == "1h" else M[sc]
            e = src.get(key)
            r2.append(_r2(e["r2"]) if e else "--")
            mae.append(f"{e['mae']:.4f}" if e else "--")
        rows.append(f"{lab} & " + " & ".join(r2) + " & " + " & ".join(mae) + r" \\")
    _w("tab_allest.tex", rows)


BYBIT_SIZES = [("5min", "5-minute bars"), ("15min", "15-minute bars"), ("1h", "Hourly bars")]
BYBIT_EST = [
    "M4_bvc_t",
    "M3_bvc_normal",
    "M5_bvc_cal",
    "M10_bvc1m",
    "M11_bvc1m_normal",
    "M12_bvc1m_cal",
    "M6_gbm",
    "M15_gbm_bvc1m",
]
BYBIT_R2 = ["M10_bvc1m", "M11_bvc1m_normal"]
BYBIT_TESTS = ["M10_vs_M0b", "M12_vs_M5"]


def tab_bybit() -> None:
    """Table bybit (accuracy.json bybit): a second exchange. Bybit public trades aggregated to
    minutes for 12 test coins, three nine-day windows per coin (seven evaluation days
    each), with the estimators fitted on the Binance training coins applied unchanged; the
    Binance rows are the same bars built from Binance klines. Per bar size and venue: MAE
    of the training-median constant, MAE reduction (%) relative to it of eight estimators
    (metrics.*.mae_reduction_vs_M0b), R2 of one-minute t0.25 and normal BVC
    (metrics.*.r2), sd(y), the implied slopes of one-minute and whole-bar t0.25 BVC
    (metrics.*.implied_slope) and the Newey-West t of the two comparisons (tests.*: M10 vs
    M0b and M12 vs M5; one Holm adjustment over the six tests of each venue, reported in
    the notes)."""
    F = result("accuracy")["bybit"]
    M, T = F["metrics"], F["tests"]
    rows: list[str] = []
    for j, (sc, lab) in enumerate(BYBIT_SIZES):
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
                + [_m(100 * e[k]["mae_reduction_vs_M0b"]) for k in BYBIT_EST]
                + [_r2(e[k]["r2"]) for k in BYBIT_R2]
                + [f"{m['sd_y']:.3f}"]
                + [f"{e[k]['implied_slope']:.2f}" for k in ("M10_bvc1m", "M4_bvc_t")]
                + [_m(t[f"{c}_{sc}"]["t"]) for c in BYBIT_TESTS]
            )
            rows.append(f"{vlab} & " + " & ".join(cells) + r" \\")
    _w("tab_bybit.tex", rows)


REGS = ["R1", "R2", "R3", "R4", "R5"]
PRED_MAIN = (
    ("vpin_M4", r"BVC-VPIN, whole-bar $t_{0.25}$", "{:+.4f}"),
    ("C", r"Concentration $\bar C$", "{:+.4f}"),
    ("vpin_y", "True VPIN", "{:+.4f}"),
    ("lrv_cur", "Log RV, current hour", "{:+.3f}"),
    ("lrv_24h", "Log RV, past 24 hours", "{:+.3f}"),
    ("lvol_ratio", "Log relative volume", "{:+.3f}"),
)
PRED_OTHER = (
    ("1h", "M10_bvc1m", "vpin_M10", r"1 hour, one-minute BVC, $t_{0.25}$"),
    ("1h", "M3_bvc_normal", "vpin_M3", "1 hour, whole-bar BVC, normal"),
    ("6h", "M4_bvc_t", "vpin_M4", r"6 hours, whole-bar BVC, $t_{0.25}$"),
    ("6h", "M10_bvc1m", "vpin_M10", r"6 hours, one-minute BVC, $t_{0.25}$"),
    ("6h", "M3_bvc_normal", "vpin_M3", "6 hours, whole-bar BVC, normal"),
)
PRED_NO_CONTROLS = (
    ("1h", "M4_bvc_t", "vpin_M4", r"1 hour, whole-bar BVC, $t_{0.25}$"),
    ("1h", "M10_bvc1m", "vpin_M10", r"1 hour, one-minute BVC, $t_{0.25}$"),
    ("1h", "M3_bvc_normal", "vpin_M3", "1 hour, whole-bar BVC, normal"),
)


def _reg_cell(reg: dict[str, Any] | None, var: str, fmt: str = "{:+.4f}") -> str:
    """Coefficient and Driscoll-Kraay t (two decimals) of one regressor, '--' if not included."""
    if reg is None or var not in reg["params"]:
        return "--"
    p = reg["params"][var]
    return f"${fmt.format(p['coef'])}$ ({_m(p['t'], '{:.2f}')})"


def tab_vpinpred() -> None:
    """Table vpinpred (vpin_prediction.json regressions and controls): in-sample predictive
    regressions of the next hour's (and the next six hours') log realized
    volatility on VPIN, 154 coins, hourly panel, coin and UTC hour-of-day fixed effects,
    VPIN and the concentration index standardized within coin, Driscoll-Kraay standard
    errors (24 hourly lags). Columns: R0 (controls only, controls.*.R0_controls_only) and
    R1-R5. Upper panel: R1-R5 with the VPIN of uncalibrated whole-bar t0.25 BVC at the
    1-hour horizon (R4 and R5 contain no BVC-VPIN and are stored under M4_bvc_t). Middle
    panel: the BVC-VPIN coefficient in R1-R3 for the other BVC versions and the 6-hour
    horizon, the true-VPIN coefficient in R3-R5 at 6 hours, and the 6-hour within R2 and
    observations. Lower panel (controls.*.without_controls): the same regressions without
    the three volatility and volume controls."""
    J = result("vpin_prediction")
    H = J["regressions"]["horizons"]
    GH = J["controls"]
    for hz in ("1h", "6h"):
        assert GH[hz]["sample"]["n_obs"] == H[hz]["regressions"]["M4_bvc_t"]["R1"]["n_obs"]
    A = H["1h"]["regressions"]["M4_bvc_t"]
    R0 = GH["1h"]["R0_controls_only"]
    rows = [r"\multicolumn{7}{l}{\textit{Next hour; BVC-VPIN from whole-bar BVC, $t_{0.25}$}} \\"]
    for var, lab, fmt in PRED_MAIN:
        rows.append(
            f"{lab} & {_reg_cell(R0, var, fmt)} & "
            + " & ".join(_reg_cell(A[r], var, fmt) for r in REGS)
            + r" \\"
        )
    rows.append(
        r"Within $R^2$ & "
        + " & ".join(f"{x['r2_within']:.4f}" for x in [R0, *(A[r] for r in REGS)])
        + r" \\"
    )
    for key, lab in (("n_obs", "Coin-hours"), ("n_coins", "Coins")):
        vals = {A[r][key] for r in REGS} | {GH["1h"]["sample"][key]}
        assert len(vals) == 1
        rows.append(f"{lab} & " + r"\multicolumn{6}{c}{" + f"{vals.pop():,}" + r"} \\")
    rows += [
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Other BVC estimates and the next six hours}} \\",
    ]
    for hz, est, var, lab in PRED_OTHER:
        G = H[hz]["regressions"][est]
        rows.append(
            f"{lab} & -- & "
            + " & ".join(_reg_cell(G.get(r), var) for r in REGS[:3])
            + r" & -- & -- \\"
        )
    B = H["6h"]["regressions"]["M4_bvc_t"]
    R06 = GH["6h"]["R0_controls_only"]
    rows.append(
        "6 hours, true VPIN & -- & " + " & ".join(_reg_cell(B[r], "vpin_y") for r in REGS) + r" \\"
    )
    rows.append(
        r"6 hours, within $R^2$ & "
        + " & ".join(f"{x['r2_within']:.4f}" for x in [R06, *(B[r] for r in REGS)])
        + r" \\"
    )
    n6 = {B[r]["n_obs"] for r in REGS} | {GH["6h"]["sample"]["n_obs"]}
    assert len(n6) == 1
    rows.append(r"6 hours, coin-hours & \multicolumn{6}{c}{" + f"{n6.pop():,}" + r"} \\")
    rows += [
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Without the volatility and volume controls}} \\",
    ]
    for hzn, hlab in (("1h", "1 hour"), ("6h", "6 hours")):
        W = GH[hzn]["without_controls"]
        for _, est, var, lab in PRED_NO_CONTROLS:
            rows.append(
                f"{hlab}{lab[len('1 hour') :]} & -- & "
                + " & ".join(_reg_cell(W[est].get(r), var) for r in REGS[:3])
                + r" & -- & -- \\"
            )
        M = W["M4_bvc_t"]
        if hzn == "1h":
            rows.append(
                r"1 hour, concentration $\bar C$ & -- & "
                + " & ".join(_reg_cell(M[r], "C") for r in REGS)
                + r" \\"
            )
        rows.append(
            f"{hlab}, true VPIN & -- & "
            + " & ".join(_reg_cell(M[r], "vpin_y") for r in REGS)
            + r" \\"
        )
        rows.append(
            f"{hlab}, within $R^2$ & -- & "
            + " & ".join(f"{M[r]['r2_within']:.4f}" for r in REGS)
            + r" \\"
        )
        assert all(
            M[r]["controls"] == [] and M[r]["n_obs"] == GH[hzn]["sample"]["n_obs"] for r in REGS
        )
    _w("tab_vpinpred.tex", rows)


def main(check: bool = False) -> int:
    # in the order of the paper
    tab_desc()
    tab_main_vpin()
    tab_daily()
    tab_spot()
    tab_dev()
    tab_scale()
    tab_elastic()
    tab_moder()
    tab_hetero("5min", "tab_hetero.tex")
    tab_vpin1m()
    tab_vpinrob()
    tab_easley()
    tab_robust()
    tab_other()
    tab_pairwise()
    tab_deciles()
    tab_moderlog()
    tab_moder("pooled_dk", "tab_pooled.tex")
    tab_hetero("1h", "tab_hetero1h.tex")
    tab_allest()
    tab_returns()
    tab_volbars()
    tab_dfsens()
    tab_bybit()
    tab_vpinpred()
    bad = []
    for name, txt in OUT.items():
        p = TAB / name
        if check:
            if not p.exists() or p.read_text() != txt:
                bad.append(name)
        else:
            p.write_text(txt)
    print(
        "tables:",
        "check" if check else "wrote",
        len(OUT),
        "files",
        ("differences: " + ", ".join(bad)) if bad else "no differences",
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv))
