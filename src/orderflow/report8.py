"""Analysis addendum E (JFM long version), written 2026-12-04T19:09:39Z before these computations:
docs/plans/ANALYSIS_ADDENDUM.md, section "补充 E".
Every result here is later than supplement D and descriptive only (no tests).

E1 100 further draws (np.random.default_rng(b), b = 1..100) of the five VPIN placebos (bar-shuffled
   true shares, bar-shuffled Mamba-style and whole-bar t0.25 estimates, day-shuffled and
   time-of-day-shuffled true shares) for every column of Tables vpin and vpinrob; the stored seed-0
   draw is draw 0.  Distribution over draws, draw-averaged placebos with coin-bootstrap intervals,
   paired differences of the estimators against the draw-averaged day and time-of-day placebos.
E2 report7 D4 without the windows that span a universe gap of more than one day, and the partial
   correlation of whole-bar t0.25 VPIN with minus the log window duration given the concentration
   index (with and without them).
E3 report7 D1 volume bars: s, rho and implied slope rho sd(y) / s of one-minute and whole-bar t0.25
   BVC from the stored values, and four equal-frequency groups of bars by their number of minutes.
E4 degrees-of-freedom sensitivity of the uncalibrated one-minute BVC on the training coins in the
   training period (train2 rows), and rho and implied slopes on the test coins from the stored
   report7 D2 values.

Reads the stored predictions (runs/orderflow/pred2_*), the result files of report2-report7 (gates),
train2_log.json and the local one-minute klines; trains nothing, downloads nothing, uses no data
after 2026-08-31.  Each part has a gate; if it fails the gate values are written to report8.json and
the run stops.  E1 runs on a multiprocessing pool (spawn) over coins; the random streams are per
draw, consumed in coin order as specified (see choices E1).

    python -m orderflow.report8 E1 E2 E3 E4     # writes / merges runs/orderflow/report8.json
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import norm
from scipy.stats import t as tdist

from orderflow import bars as ob
from orderflow import downstream as ds
from orderflow import estimators as est
from orderflow import report5 as r5
from orderflow import report7 as r7
from orderflow.report2 import VPIN_SET, metric_row
from orderflow.report3 import _boot_ci, load
from orderflow.report4 import _a1_rows, _stats
from orderflow.run import DEV, OUT, TRAIN

SPEC = r5.SPEC + ' -- section "补充 E" (written 2026-12-04T19:09:39Z, before these computations)'
RESULT = Path(OUT) / "report8.json"
LOG = Path(OUT) / "report8.log"

N_DRAWS = 100
PLACEBOS = [
    "plc_y",
    "plc_M9",
    "plc_M4",
    "plc_y_day",
    "plc_y_tod",
]  # order of random-number use within a coin
E1_EST = [
    "M3_bvc_normal",
    "M4_bvc_t",
    "M5_bvc_cal",
    "M10_bvc1m",
    "M12_bvc1m_cal",
    "M15_gbm_bvc1m",
    "M9_mamba",
]
EST_ALL = [*VPIN_SET[1:], "M3_bvc_normal"]  # estimators carried in draw 0 (gates)
STORED4 = ["plc_y", "plc_M9", "plc_M4", "plc_y_day"]  # placebos of report2/report3/report4
COLUMNS = [
    "raw_corr",
    "linear_pcorr",
    "loglinear_pcorr",
    "restarted_pcorr",
    "cross_coin_split",
    "cross_coin_not_split",
]
COL_STAT = {
    "raw_corr": "corr",
    "linear_pcorr": "pcorr",
    "loglinear_pcorr": "logpcorr",
    "restarted_pcorr": "reset_pcorr",
    "cross_coin_split": "level",
    "cross_coin_not_split": "ns_level",
}
PER_COIN = [
    "corr",
    "pcorr",
    "corr_vc",
    "level",
    "logpcorr",
    "reset_corr",
    "reset_pcorr",
    "ns_level",
]
CHUNK = 21  # draws per downstream.vpin_equal call (columns are computed independently)
N_WORKERS = max(1, min(8, (os.cpu_count() or 2) - 2))
TOL_E1 = 1e-12
TOL_E2 = 1e-12
TOL_E3 = 1e-9
TOL_E4 = 1e-12
GROUPS_E3 = 4


def log(*args: object) -> None:
    msg = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + " ".join(str(a) for a in args)
    print(msg, flush=True)
    with LOG.open("a") as fh:
        fh.write(msg + "\n")


def mean_ci(v: npt.ArrayLike) -> dict[str, Any]:
    """Coin mean and report3._boot_ci interval (1,000 coin resamples, seed 0), as
    report7.d3_placebos."""
    v = np.asarray(v, dtype=float)
    return {
        "mean": float(np.nanmean(v)),
        "ci95": _boot_ci(v, np.nanmean),
        "n_coins": int(np.isfinite(v).sum()),
    }


def cross_ci(lev: npt.ArrayLike, lev_y: npt.ArrayLike) -> dict[str, Any]:
    """Correlation across coins of mean VPIN levels with its coin-bootstrap interval (report3 A1,
    report7 D3)."""
    lev, lev_y = np.asarray(lev, dtype=float), np.asarray(lev_y, dtype=float)
    idx = np.arange(len(lev))
    return {
        "corr": float(np.corrcoef(lev, lev_y)[0, 1]),
        "ci95": _boot_ci(idx, lambda k: np.corrcoef(lev[k], lev_y[k])[0, 1]),
        "n_coins": len(lev),
    }


def pcorr_given(a: npt.ArrayLike, b: npt.ArrayLike, c: npt.ArrayLike) -> float:
    """Partial correlation of a and b given c: both residualized on c by np.polyfit of degree 1
    within coin, as the partial correlation of Table vpin (report4._stats)."""
    a, b, c = (np.asarray(v, dtype=float) for v in (a, b, c))
    ra = a - np.polyval(np.polyfit(c, a, 1), c)
    rb = b - np.polyval(np.polyfit(c, b, 1), c)
    return float(np.corrcoef(ra, rb)[0, 1])


# ================================================================================= E1 placebo draws
def _gen(state: Mapping[str, Any]) -> np.random.Generator:
    g = np.random.Generator(np.random.PCG64())
    g.bit_generator.state = state
    return g


def _e1_states(
    args: tuple[int, list[tuple[int, int, NDArray[np.intp]]]],
) -> tuple[int, list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Draw b: state of its generator(s) at the start of every coin (and after the last), found by
    consuming the same random numbers as the placebo construction (permutations of the same lengths,
    same order). Draw 0 is the stored construction: one default_rng(0) for plc_y, plc_M9, plc_M4 and
    the day permutation, a separate default_rng(0) for the time-of-day placebo
    (report7.d3_placebos). Draws b >= 1: one default_rng(b) for all five, in the order plc_y,
    plc_M9, plc_M4, day, time of day (slots 0..287)."""
    b, lens = args
    rng = np.random.default_rng(b)
    rng_tod = np.random.default_rng(b) if b == 0 else rng
    main: list[Mapping[str, Any]] = []
    tod: list[Mapping[str, Any]] = []
    for n, n_days, slot_counts in lens:
        main.append(rng.bit_generator.state)
        tod.append(rng_tod.bit_generator.state)
        rng.permutation(n)
        rng.permutation(n)
        rng.permutation(n)
        rng.permutation(n_days)
        for c in slot_counts:
            if c:
                rng_tod.permutation(int(c))
    main.append(rng.bit_generator.state)
    tod.append(rng_tod.bit_generator.state)
    return b, main, tod


def _tod_fast(
    y: NDArray[Any], slot_pos: list[NDArray[np.intp]], rng: np.random.Generator
) -> NDArray[Any]:
    """report7.tod_shuffle with the slot positions computed once per coin (slots 0..287 in order,
    one rng.permutation per non-empty slot); identical output, checked against report7.tod_shuffle
    for draw 0."""
    out = np.array(y, copy=True)
    for pos in slot_pos:
        if len(pos):
            out[pos] = y[pos[rng.permutation(len(pos))]]
    return out


def _draw(
    a: dict[str, NDArray[Any]],
    ud: NDArray[Any],
    codes: NDArray[np.intp],
    slot_pos: list[NDArray[np.intp]],
    st_main: Mapping[str, Any],
    st_tod: Mapping[str, Any] | None,
    b: int,
) -> tuple[dict[str, NDArray[Any]], np.random.Generator, np.random.Generator]:
    """The five placebos of one coin in draw b; returns (placebos, generator(s) after use)."""
    y = a["y"]
    rng = _gen(st_main)
    p = {
        "plc_y": rng.permutation(y),
        "plc_M9": rng.permutation(a["M9_mamba"]),
        "plc_M4": rng.permutation(a["M4_bvc_t"]),
    }
    p["plc_y_day"] = y[np.argsort(rng.permutation(ud)[codes], kind="stable")]
    rt = _gen(cast("Mapping[str, Any]", st_tod)) if b == 0 else rng  # st_tod is set for draw 0
    p["plc_y_tod"] = _tod_fast(y, slot_pos, rt)
    return p, rng, rt


def _reference_draw0(
    a: dict[str, NDArray[Any]], st_main: Mapping[str, Any], st_tod: Mapping[str, Any]
) -> dict[str, NDArray[Any]]:
    """Draw 0 by the literal code of report3.a1_vpin_equal (day permutation through a dict) and
    report7.tod_shuffle, for the check that the vectorised construction gives identical series."""
    rng = _gen(st_main)
    sh = {"y": a["y"], "M9_mamba": a["M9_mamba"], "M4_bvc_t": a["M4_bvc_t"]}
    ref = {
        "plc_y": rng.permutation(sh["y"]),
        "plc_M9": rng.permutation(sh["M9_mamba"]),
        "plc_M4": rng.permutation(sh["M4_bvc_t"]),
    }
    dates = a["date"]
    ud = np.unique(dates)
    perm = dict(zip(ud, rng.permutation(ud), strict=True))
    order = np.argsort(np.array([perm[d] for d in dates]), kind="stable")
    ref["plc_y_day"] = sh["y"][order]
    ref["plc_y_tod"] = r7.tod_shuffle(sh["y"], pd.DatetimeIndex(a["index"]), _gen(st_tod))
    return ref


def _e1_coin(
    task: tuple[
        str,
        dict[str, NDArray[Any]],
        int,
        list[Mapping[str, Any]],
        list[Mapping[str, Any]],
        Mapping[str, Any],
        Mapping[str, Any],
    ],
) -> dict[str, Any]:
    """All draws of one coin: per draw and placebo the raw and partial correlation (report4._stats),
    the log-linear partial correlation (A14), the restarted partial correlation (A15), the mean VPIN
    level with split bars (A1) and without (downstream.vpin_detail, A10); in draw 0 also the
    estimators (gates and E1(c))."""
    s, a, n_draws, st_main, st_main_next, st_tod0, st_tod0_next = task
    y, vol, bsz, dates = a["y"], a["volume"], a["bucket"], a["date"]
    ud = np.unique(dates)
    codes = np.searchsorted(ud, dates)
    slot_pos = [np.flatnonzero(a["slot"] == q) for q in range(r7.TOD_SLOTS)]
    dd = pd.to_datetime(pd.Series(dates)).diff().dt.days.fillna(0).to_numpy()  # restarted (A15, D3)
    seg = np.cumsum(dd > 1)
    seg_masks = [w for w in (seg == q for q in np.unique(seg)) if w.sum() >= 200]
    nd = n_draws + 1
    out = {k: np.full((nd, len(PLACEBOS)), np.nan) for k in PER_COIN}
    res: dict[str, Any] = {
        "symbol": s,
        "n_bars": len(y),
        "state_ok": True,
        "draw0_reference_identical": None,
        "log_rows": 0,
        "log_rows_nonpositive": 0,
        "nonpositive_values_estimators": 0,
        "nonpositive_values_by_placebo": dict.fromkeys(PLACEBOS, 0),
        "draws_with_nonpositive": [],
        "draw0_nonpositive": 0,
    }
    for c0 in range(0, nd, CHUNK):
        draws = list(range(c0, min(c0 + CHUNK, nd)))
        sh: dict[str, NDArray[Any]] = {"y": y}
        if c0 == 0:
            for m in EST_ALL:
                sh[m] = a[m]
        for b in draws:
            p, rng, rt = _draw(a, ud, codes, slot_pos, st_main[b], st_tod0 if b == 0 else None, b)
            ok = rng.bit_generator.state == st_main_next[b]
            if b == 0:
                ok = ok and rt.bit_generator.state == st_tod0_next
                ref = _reference_draw0(a, st_main[0], st_tod0)
                res["draw0_reference_identical"] = {
                    q: bool(np.array_equal(ref[q], p[q])) for q in PLACEBOS
                }
            res["state_ok"] = bool(res["state_ok"] and ok)
            for q in PLACEBOS:
                sh[f"{q}#{b}"] = p[q]
        keys = [q for q in sh if q != "y"]
        roll, _b = ds.vpin_equal(vol, sh, bsz)
        if len(roll) < 100:
            res["skipped"] = True
            res["n_windows"] = len(roll)
            return res
        st = _stats(roll, keys)  # linear (A1)
        for b in draws:
            for j, q in enumerate(PLACEBOS):
                for k in ("corr", "pcorr", "corr_vc", "level"):
                    out[k][b, j] = st[f"{k}_{q}#{b}"]
        for b in draws:  # log-linear (A14)
            kb = [f"{q}#{b}" for q in PLACEBOS]
            pos = (roll[["y", "vc", *kb]] > 0).all(axis=1)
            res["log_rows"] += len(pos)
            res["log_rows_nonpositive"] += int((~pos).sum())
            for q in PLACEBOS:
                res["nonpositive_values_by_placebo"][q] += int((roll[f"{q}#{b}"] <= 0).sum())
            if (~pos).any():
                res["draws_with_nonpositive"].append(b)
                if b == 0:
                    res["draw0_nonpositive"] = int((~pos).sum())
            lr = roll[pos]
            lt, lvc = np.log(lr["y"]), np.log(lr["vc"])
            res_t = lt - np.polyval(np.polyfit(lvc, lt, 1), lvc)
            for j, q in enumerate(kb):
                le = np.log(lr[q])
                res_e = le - np.polyval(np.polyfit(lvc, le, 1), lvc)
                out["logpcorr"][b, j] = float(np.corrcoef(res_t, res_e)[0, 1])
        parts: list[pd.DataFrame] = []  # restarted (A15)
        for w in seg_masks:
            rr, _bb = ds.vpin_equal(vol[w], {q: v[w] for q, v in sh.items()}, bsz[w])
            if len(rr):
                parts.append(rr)
        sr: dict[str, Any] | None = None
        if parts:
            rr = pd.concat(parts, ignore_index=True)
            if len(rr) >= 100:
                sr = _stats(rr, keys, prefix="reset_")
                for b in draws:
                    for j, q in enumerate(PLACEBOS):
                        out["reset_corr"][b, j] = sr[f"reset_corr_{q}#{b}"]
                        out["reset_pcorr"][b, j] = sr[f"reset_pcorr_{q}#{b}"]
        roll2, _b2 = ds.vpin_detail(vol, sh, bsz)  # bars not split (A10)
        if len(roll2) >= 100:
            for b in draws:
                for j, q in enumerate(PLACEBOS):
                    out["ns_level"][b, j] = float(roll2[f"{q}#{b}"].mean())
        if c0 == 0:
            res.update(
                {
                    "n_windows": len(roll),
                    "corr_vc_true": st["corr_vc_true"],
                    "level_y": st["level_y"],
                    "reset_level_y": sr["reset_level_y"] if sr else np.nan,
                    "reset_n_segments": len(parts),
                    "ns_level_y": float(roll2["y"].mean()) if len(roll2) >= 100 else np.nan,
                    "est": {
                        m: {
                            "corr": st[f"corr_{m}"],
                            "pcorr": st[f"pcorr_{m}"],
                            "corr_vc": st[f"corr_vc_{m}"],
                            "level": st[f"level_{m}"],
                            "ns_level": float(roll2[m].mean()) if len(roll2) >= 100 else np.nan,
                        }
                        for m in EST_ALL
                    },
                }
            )
            res["nonpositive_values_estimators"] = int((roll[EST_ALL] <= 0).to_numpy().sum())
    res["out"] = out
    return res


def _e1_collect() -> tuple[list[tuple[str, dict[str, NDArray[Any]]]], int]:
    # index: open_time
    g = load("5min", ["date", "symbol", "y", "volume", "set", "bucket", *EST_ALL])
    g = g[g["set"] == "main"]
    coins: list[tuple[str, dict[str, NDArray[Any]]]] = []
    slot_bad = 0
    for s, x in _a1_rows(g):
        xi = cast(pd.DatetimeIndex, x.index)
        a = {m: x[m].to_numpy() for m in ["y", *EST_ALL]}
        a.update(
            {
                "date": x["date"].to_numpy(),
                "volume": x["volume"].to_numpy(),
                "bucket": x["bucket"].to_numpy(),
                "slot": np.asarray(xi.hour * 12 + xi.minute // 5),
                # asi8 is missing from pandas-stubs
                "index": xi.asi8.copy(),  # type: ignore[attr-defined]
            }
        )
        slot_bad += int((np.asarray(xi.minute) % 5 != 0).sum() + (np.asarray(xi.second) != 0).sum())
        coins.append((s, a))
    return coins, slot_bad


def e1_placebo_draws(n_draws: int = N_DRAWS) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.time()
    coins, slot_bad = _e1_collect()
    lens = [
        (
            len(a["y"]),
            len(np.unique(a["date"])),
            np.bincount(a["slot"], minlength=r7.TOD_SLOTS),
        )
        for _s, a in coins
    ]
    log(
        "E1 coins yielded by report4._a1_rows",
        len(coins),
        "bars",
        sum(n for n, _, _ in lens),
        "draws",
        n_draws,
        "workers",
        N_WORKERS,
        f"{time.time() - t0:.0f}s",
    )
    ctx = mp.get_context("spawn")
    results: dict[str, dict[str, Any]] = {}
    with ctx.Pool(N_WORKERS) as pool:
        states: dict[int, tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]] = {}
        for b, main_, tod_ in pool.imap_unordered(
            _e1_states, [(b, lens) for b in range(n_draws + 1)]
        ):
            states[b] = (main_, tod_)
        log("E1 generator states recorded", f"{time.time() - t0:.0f}s")
        tasks = []
        for k, (s, a) in enumerate(coins):
            tasks.append(
                (
                    s,
                    a,
                    n_draws,
                    [states[b][0][k] for b in range(n_draws + 1)],
                    [states[b][0][k + 1] for b in range(n_draws + 1)],
                    states[0][1][k],
                    states[0][1][k + 1],
                )
            )
        tasks.sort(key=lambda t_: -len(t_[1]["y"]))  # largest coins first
        for r in pool.imap_unordered(_e1_coin, tasks):
            results[r["symbol"]] = r
            if len(results) % 20 == 0:
                log("E1 coins done", len(results), f"{time.time() - t0:.0f}s")
    del tasks
    order = [s for s, _a in coins]
    skipped = [s for s in order if results[s].get("skipped")]
    sym = [s for s in order if not results[s].get("skipped")]
    R = [results[s] for s in sym]
    A = {
        k: np.stack([r["out"][k] for r in R], axis=1) for k in PER_COIN
    }  # (draws, coins, placebos)
    level_y = np.array([r["level_y"] for r in R])
    ns_level_y = np.array([r["ns_level_y"] for r in R])
    reset_level_y = np.array([r["reset_level_y"] for r in R])
    dn, dr = np.isfinite(ns_level_y), np.isfinite(reset_level_y)
    E = {
        m: {
            k: np.array([r["est"][m][k] for r in R])
            for k in ("corr", "pcorr", "corr_vc", "level", "ns_level")
        }
        for m in EST_ALL
    }

    def per_draw(col: str, j: int) -> NDArray[np.float64]:
        """Coin-mean statistic (or cross-coin correlation) of placebo j in every draw 0..n_draws."""
        X = A[COL_STAT[col]][:, :, j]
        if col == "cross_coin_split":
            return np.array([np.corrcoef(X[b], level_y)[0, 1] for b in range(n_draws + 1)])
        if col == "cross_coin_not_split":
            return np.array(
                [np.corrcoef(X[b, dn], ns_level_y[dn])[0, 1] for b in range(n_draws + 1)]
            )
        if col == "restarted_pcorr":
            return np.nanmean(X[:, dr], axis=1)
        return np.nanmean(X, axis=1)

    def averaged(col: str, j: int) -> dict[str, Any]:
        """(b): per coin the mean over draws 1..n_draws, then the coin mean (or cross-coin
        correlation) with the coin bootstrap interval."""
        v = A[COL_STAT[col]][1:, :, j].mean(axis=0)
        if col == "cross_coin_split":
            return cross_ci(v, level_y)
        if col == "cross_coin_not_split":
            return cross_ci(v[dn], ns_level_y[dn])
        if col == "restarted_pcorr":
            return mean_ci(v[dr])
        return mean_ci(v)

    res: dict[str, Any] = {
        "n_draws": n_draws,
        "n_workers": N_WORKERS,
        "n_symbols": len(sym),
        "n_symbols_restarted": int(dr.sum()),
        "n_symbols_not_split": int(dn.sum()),
        "skipped_coins_fewer_than_100_windows": skipped,
        "loglinear_rows": int(sum(r["log_rows"] for r in R)),
        "loglinear_rows_dropped_nonpositive": int(sum(r["log_rows_nonpositive"] for r in R)),
        "loglinear_nonpositive_values_by_placebo": {
            q: int(sum(r["nonpositive_values_by_placebo"][q] for r in R)) for q in PLACEBOS
        },
        "loglinear_coin_draws_with_drops": {
            s_: r["draws_with_nonpositive"]
            for s_, r in zip(sym, R, strict=True)
            if r["draws_with_nonpositive"]
        },
        "loglinear_rows_dropped_draw0": int(sum(r["draw0_nonpositive"] for r in R)),
        "nonpositive_estimator_vpin_values_draw0": int(
            sum(r["nonpositive_values_estimators"] for r in R)
        ),
        "placebos": {},
        "per_draw_coin_mean": {},
    }
    for j, q in enumerate(PLACEBOS):
        res["placebos"][q], res["per_draw_coin_mean"][q] = {}, {}
        for col in COLUMNS:
            v = per_draw(col, j)
            dist = v[1:]
            x0 = v[0]
            below, equal = int((dist < x0).sum()), int((dist == x0).sum())
            res["placebos"][q][col] = {
                "draws_mean": float(dist.mean()),
                "draws_p2_5": float(np.percentile(dist, 2.5)),
                "draws_p97_5": float(np.percentile(dist, 97.5)),
                "draw0_stored_seed0": float(x0),
                "draw0_n_draws_below": below,
                "draw0_n_draws_above": int((dist > x0).sum()),
                "draw0_percentile_rank": float(100.0 * (below + 0.5 * equal) / len(dist)),
                "draw_averaged": averaged(col, j),
            }
            res["per_draw_coin_mean"][q][col] = [float(t_) for t_ in v]
    jd, jt = PLACEBOS.index("plc_y_day"), PLACEBOS.index("plc_y_tod")
    day_avg = A["pcorr"][1:, :, jd].mean(axis=0)
    tod_avg = A["pcorr"][1:, :, jt].mean(axis=0)
    pdiff: dict[str, Any] = {}
    for m in E1_EST:
        for lab, pl in (("day", day_avg), ("time_of_day", tod_avg)):
            d = E[m]["pcorr"] - pl
            pdiff[f"{m}_minus_{lab}"] = {
                **mean_ci(d),
                "estimator_pcorr_mean": float(np.mean(E[m]["pcorr"])),
                "placebo_draw_averaged_pcorr_mean": float(np.mean(pl)),
            }
    pdiff["time_of_day_minus_day"] = mean_ci(tod_avg - day_avg)
    res["paired_differences_linear_pcorr"] = pdiff
    gate = e1_gate(
        sym, A, E, level_y, ns_level_y, reset_level_y, dn, dr, R, slot_bad, n_draws, per_draw
    )
    log(
        "E1 gate",
        json.dumps(
            r5.clean(
                {
                    k: v
                    for k, v in gate.items()
                    if k not in ("per_coin_max_abs_diff", "coin_mean_pairs")
                }
            )
        ),
    )
    log(
        "E1",
        {
            q: {
                c: round(
                    res["placebos"][q][c]["draw_averaged"].get(
                        "mean", res["placebos"][q][c]["draw_averaged"].get("corr")
                    ),
                    4,
                )
                for c in COLUMNS
            }
            for q in PLACEBOS
        },
    )
    return res, gate


def e1_gate(
    sym: list[str],
    A: dict[str, NDArray[np.float64]],
    E: dict[str, dict[str, NDArray[np.float64]]],
    level_y: NDArray[np.float64],
    ns_level_y: NDArray[np.float64],
    reset_level_y: NDArray[np.float64],
    dn: NDArray[np.bool_],
    dr: NDArray[np.bool_],
    R: list[dict[str, Any]],
    slot_bad: int,
    n_draws: int,
    per_draw: Callable[[str, int], NDArray[np.float64]],
) -> dict[str, Any]:
    """Draw 0 must reproduce the stored placebos coin by coin (vpin3_by_symbol.csv: report3 A1,
    split bars; vpin2_by_symbol.csv: report2, bars not split) and the coin means / intervals of
    report3 A1, report4 A10, A14, A15, A20 and report7 D3 (time-of-day and day placebos, all five
    columns); tolerance 1e-12."""
    R3 = json.loads((Path(OUT) / "report3.json").read_text())["A1_vpin_equal"]
    R4 = json.loads((Path(OUT) / "report4.json").read_text())
    A10, A14, A15, A20 = (
        R4["A10_nosplit_cross"],
        R4["A14_A15"]["A14_log_pcorr"],
        R4["A14_A15"]["A15_gap_reset"],
        R4["A20_normal_row"],
    )
    D3 = json.loads(r7.RESULT.read_text())["D3_placebos"]
    v3 = pd.read_csv(Path(OUT) / "vpin3_by_symbol.csv").set_index("symbol")
    v2 = pd.read_csv(Path(OUT) / "vpin2_by_symbol.csv").set_index("symbol")
    gate: dict[str, Any] = {
        "n_symbols": [
            len(sym),
            R3["n_symbols"],
            len(v3),
            len(v2),
            D3["n_symbols"],
            A15["n_symbols"],
            int(dr.sum()),
            int(dn.sum()),
            D3["n_symbols_restarted"],
            D3["n_symbols_not_split"],
        ],
        "same_coins_as_vpin3_and_vpin2": bool(set(sym) == set(v3.index) == set(v2.index)),
        "slot_not_on_5min_grid": slot_bad,
        "generator_state_continuity_all_draws_coins": bool(all(r["state_ok"] for r in R)),
        "draw0_vectorised_equals_literal_code": bool(
            all(all(r["draw0_reference_identical"].values()) for r in R)
        ),
    }
    s3, s2 = v3.loc[sym], v2.loc[sym]
    pc: dict[str, float] = {}
    for j, q in enumerate(PLACEBOS[:4]):
        for k in ("corr", "pcorr", "corr_vc", "level"):
            pc[f"{k}_{q}_vs_vpin3"] = float(
                np.max(np.abs(A[k][0, :, j] - s3[f"{k}_{q}"].to_numpy()))
            )
        pc[f"ns_level_{q}_vs_vpin2"] = float(
            np.max(np.abs(A["ns_level"][0, :, j] - s2[f"level_{q}"].to_numpy()))
        )
    for m in VPIN_SET[1:]:
        for k in ("corr", "pcorr", "corr_vc", "level"):
            pc[f"{k}_{m}_vs_vpin3"] = float(np.max(np.abs(E[m][k] - s3[f"{k}_{m}"].to_numpy())))
        pc[f"ns_level_{m}_vs_vpin2"] = float(
            np.max(np.abs(E[m]["ns_level"] - s2[f"level_{m}"].to_numpy()))
        )
    pc["level_y_vs_vpin3"] = float(np.max(np.abs(level_y - s3["level_y"].to_numpy())))
    pc["ns_level_y_vs_vpin2"] = float(np.max(np.abs(ns_level_y - s2["level_y"].to_numpy())))
    pc["corr_vc_true_vs_vpin3"] = float(
        np.max(np.abs(np.array([r["corr_vc_true"] for r in R]) - s3["corr_vc_true"].to_numpy()))
    )
    gate["per_coin_max_abs_diff"] = pc

    j_of = {q: j for j, q in enumerate(PLACEBOS)}

    def d0(col: str, q: str) -> float:
        return float(per_draw(col, j_of[q])[0])

    def d0_ci(col: str, q: str) -> list[float]:
        X = A[COL_STAT[col]][0, :, j_of[q]]
        if col == "cross_coin_split":
            return cross_ci(X, level_y)["ci95"]
        if col == "cross_coin_not_split":
            return cross_ci(X[dn], ns_level_y[dn])["ci95"]
        if col == "restarted_pcorr":
            return mean_ci(X[dr])["ci95"]
        return mean_ci(X)["ci95"]

    pairs: dict[str, list[Any]] = {}
    for q in STORED4:  # report3 A1, report4 A10
        pairs[f"A1_{q}_corr"] = [d0("raw_corr", q), R3[q]["corr"]]
        pairs[f"A1_{q}_corr_ci95"] = [d0_ci("raw_corr", q), R3[q]["corr_ci95"]]
        pairs[f"A1_{q}_pcorr"] = [d0("linear_pcorr", q), R3[q]["pcorr"]]
        pairs[f"A1_{q}_pcorr_ci95"] = [d0_ci("linear_pcorr", q), R3[q]["pcorr_ci95"]]
        pairs[f"A1_{q}_cross"] = [d0("cross_coin_split", q), R3[q]["cross_symbol_level_corr"]]
        pairs[f"A1_{q}_cross_ci95"] = [
            d0_ci("cross_coin_split", q),
            R3[q]["cross_symbol_level_corr_ci95"],
        ]
        pairs[f"A10_{q}_cross"] = [d0("cross_coin_not_split", q), A10[q]["cross_symbol_level_corr"]]
        pairs[f"A10_{q}_cross_ci95"] = [
            d0_ci("cross_coin_not_split", q),
            A10[q]["cross_symbol_level_corr_ci95"],
        ]
    for q in ("plc_y", "plc_M4"):  # report4 A14, A15
        pairs[f"A14_{q}"] = [d0("loglinear_pcorr", q), A14[q]["mean"]]
        pairs[f"A14_{q}_ci95"] = [d0_ci("loglinear_pcorr", q), A14[q]["ci95"]]
        pairs[f"A15_{q}_pcorr"] = [d0("restarted_pcorr", q), A15[q]["pcorr"]]
        pairs[f"A15_{q}_pcorr_ci95"] = [d0_ci("restarted_pcorr", q), A15[q]["pcorr_ci95"]]
        pairs[f"A15_{q}_corr"] = [
            float(np.nanmean(A["reset_corr"][0, dr, j_of[q]])),
            A15[q]["corr"],
        ]
    d3cols = {
        "linear_pcorr": "linear_pcorr",
        "loglinear_pcorr": "loglinear_pcorr",
        "restarted_pcorr": "restarted_pcorr",
        "cross_coin_split": "cross_coin_split",
        "cross_coin_not_split": "cross_coin_not_split",
    }
    for q, key in (("plc_y_tod", "time_of_day"), ("plc_y_day", "day")):  # report7 D3
        for col, dk in d3cols.items():
            st = D3[key][dk]
            pairs[f"D3_{key}_{col}"] = [d0(col, q), st["mean"] if "mean" in st else st["corr"]]
            pairs[f"D3_{key}_{col}_ci95"] = [d0_ci(col, q), st["ci95"]]
    m3 = "M3_bvc_normal"  # report4 A20 (normal whole-bar row)
    pairs["A20_M3_pcorr"] = [float(np.mean(E[m3]["pcorr"])), A20[m3]["pcorr"]]
    pairs["A20_M3_pcorr_ci95"] = [_boot_ci(E[m3]["pcorr"], np.nanmean), A20[m3]["pcorr_ci95"]]
    pairs["A20_M3_corr"] = [float(np.mean(E[m3]["corr"])), A20[m3]["corr"]]
    pairs["A20_M3_cross"] = [
        cross_ci(E[m3]["level"], level_y)["corr"],
        A20[m3]["cross_symbol_level_corr"],
    ]
    for m in VPIN_SET[1:]:
        pairs[f"A1_{m}_pcorr"] = [float(np.mean(E[m]["pcorr"])), R3[m]["pcorr"]]
    absdiff = {
        k: float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))
        for k, (a, b) in pairs.items()
    }
    gate["coin_mean_pairs"] = pairs
    gate["coin_mean_max_abs_diff"] = absdiff
    gate["max_abs_diff_per_coin"] = float(max(pc.values()))
    gate["max_abs_diff_coin_means"] = float(max(absdiff.values()))
    gate["passed"] = bool(
        len(set(gate["n_symbols"])) == 1
        and gate["same_coins_as_vpin3_and_vpin2"]
        and slot_bad == 0
        and gate["generator_state_continuity_all_draws_coins"]
        and gate["draw0_vectorised_equals_literal_code"]
        and gate["max_abs_diff_per_coin"] <= TOL_E1
        and gate["max_abs_diff_coin_means"] <= TOL_E1
    )
    return gate


# ============================================================================== E2 gap windows (D4)
def e2_gap_windows() -> tuple[dict[str, Any], dict[str, Any]]:
    g = r7._vpin_rows()
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for k_, (s, x) in enumerate(_a1_rows(g)):
        sh = {m: x[m].to_numpy() for m in ("y", "M4_bvc_t")}
        vol, bsz = x["volume"].to_numpy(), x["bucket"].to_numpy()
        roll, _b = ds.vpin_equal(vol, sh, bsz)
        if len(roll) < 100:
            continue
        dur, span = r7.window_duration_days(
            cast(pd.DatetimeIndex, x.index), vol, bsz, roll.index.to_numpy()
        )
        lrv = -np.log(dur)
        keep = ~span
        r: dict[str, Any] = {
            "symbol": s,
            "n_windows": len(roll),
            "median_duration_days": float(np.median(dur)),
            "share_windows_spanning_gap": float(span.mean()),
            "n_windows_no_gap": int(keep.sum()),
        }
        r.update(_stats(roll, ["M4_bvc_t"]))
        for name, col in (("C", "vc"), ("vpin_true", "y"), ("vpin_M4_bvc_t", "M4_bvc_t")):
            r[f"corr_{name}_lrv"] = float(np.corrcoef(roll[col].to_numpy(), lrv)[0, 1])
        vc, m4 = roll["vc"].to_numpy(), roll["M4_bvc_t"].to_numpy()
        r["pcorr_vpin_M4_bvc_t_lrv_given_C"] = pcorr_given(m4, lrv, vc)
        if keep.sum() >= 100:
            for name, col in (("C", "vc"), ("vpin_true", "y"), ("vpin_M4_bvc_t", "M4_bvc_t")):
                r[f"nogap_corr_{name}_lrv"] = float(
                    np.corrcoef(roll[col].to_numpy()[keep], lrv[keep])[0, 1]
                )
            r["nogap_pcorr_vpin_M4_bvc_t_lrv_given_C"] = pcorr_given(m4[keep], lrv[keep], vc[keep])
        rows.append(r)
        if k_ % 40 == 0:
            log("E2", k_, s, f"{time.time() - t0:.0f}s")
    d = pd.DataFrame(rows).set_index("symbol")
    # ---- report7 D4, recomputed (gate)
    d4: dict[str, Any] = {
        "n_symbols": len(d),
        "median_windows_per_coin": float(d["n_windows"].median()),
        "median_of_coin_median_duration_days": float(d["median_duration_days"].median()),
        "share_windows_spanning_gap_pooled": float(
            (d["share_windows_spanning_gap"] * d["n_windows"]).sum() / d["n_windows"].sum()
        ),
        "coins_with_gap_windows": int((d["share_windows_spanning_gap"] > 0).sum()),
    }
    for name in ("C", "vpin_true", "vpin_M4_bvc_t"):
        v = d[f"corr_{name}_lrv"].to_numpy()
        d4[f"within_coin_corr_{name}_vs_minus_log_duration"] = {
            "mean": float(np.nanmean(v)),
            "ci95": _boot_ci(v, np.nanmean),
        }
    D4 = json.loads(r7.RESULT.read_text())["D4_concentration_volume"]
    G4 = json.loads(r7.RESULT.read_text())["gates"]["D4"]
    pairs = {
        k: [d4[k], D4[k]]
        for k in (
            "n_symbols",
            "median_windows_per_coin",
            "median_of_coin_median_duration_days",
            "share_windows_spanning_gap_pooled",
            "coins_with_gap_windows",
        )
    }
    for name in ("C", "vpin_true", "vpin_M4_bvc_t"):
        k = f"within_coin_corr_{name}_vs_minus_log_duration"
        pairs[k] = [d4[k]["mean"], D4[k]["mean"]]
        pairs[k + "_ci95"] = [d4[k]["ci95"], D4[k]["ci95"]]
    pairs["corr_vc_true_mean"] = [float(d["corr_vc_true"].mean()), G4["corr_vc_true_mean"][1]]
    pairs["corr_vc_M4_bvc_t_mean"] = [
        float(d["corr_vc_M4_bvc_t"].mean()),
        G4["corr_vc_M4_bvc_t_mean"][1],
    ]
    pairs["true_level_mean"] = [float(d["level_y"].mean()), G4["true_level_mean"][1]]
    pairs["min_coin_median_duration_days"] = [
        float(np.nanmin(d["median_duration_days"])),
        G4["min_coin_median_duration_days"],
    ]
    absdiff = {
        k: float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))
        for k, (a, b) in pairs.items()
    }
    gate: dict[str, Any] = {
        "d4_pairs": pairs,
        "d4_abs_diff": absdiff,
        "max_abs_diff": float(max(absdiff.values())),
        "bitwise_identical": bool(
            all(
                np.array_equal(np.asarray(a, float), np.asarray(b, float))
                for a, b in pairs.values()
            )
        ),
    }
    gate["passed"] = bool(gate["max_abs_diff"] <= TOL_E2)
    log("E2 gate", json.dumps(r5.clean({k: v for k, v in gate.items() if k != "d4_pairs"})))
    # ---- results
    dk = d.dropna(subset=["nogap_corr_C_lrv"])
    res: dict[str, Any] = {
        "n_symbols": len(d),
        "n_symbols_no_gap": len(dk),
        "coins_dropped_fewer_than_100_windows_without_gap": sorted(set(d.index) - set(dk.index)),
        "windows_total": int(d["n_windows"].sum()),
        "windows_no_gap": int(d["n_windows_no_gap"].sum()),
        "with_gap_windows": {},
        "without_gap_windows": {},
    }
    for name in ("C", "vpin_true", "vpin_M4_bvc_t"):
        res["with_gap_windows"][f"within_coin_corr_{name}_vs_minus_log_duration"] = mean_ci(
            d[f"corr_{name}_lrv"]
        )
        res["without_gap_windows"][f"within_coin_corr_{name}_vs_minus_log_duration"] = mean_ci(
            dk[f"nogap_corr_{name}_lrv"]
        )
    res["with_gap_windows"]["pcorr_vpin_M4_bvc_t_vs_minus_log_duration_given_C"] = mean_ci(
        d["pcorr_vpin_M4_bvc_t_lrv_given_C"]
    )
    res["without_gap_windows"]["pcorr_vpin_M4_bvc_t_vs_minus_log_duration_given_C"] = mean_ci(
        dk["nogap_pcorr_vpin_M4_bvc_t_lrv_given_C"]
    )
    log(
        "E2",
        {
            w: {k: round(v["mean"], 4) for k, v in res[w].items()}
            for w in ("with_gap_windows", "without_gap_windows")
        },
    )
    return res, gate


# ============================================================================== E3 volume-bar scale
_R7_BAR_FRAME = r7.bar_frame


def _bar_frame_minutes(
    m: pd.DataFrame,
    bvc_t: NDArray[np.float64],
    count: NDArray[np.float64],
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
) -> pd.DataFrame:
    """report7.bar_frame plus the number of one-minute rows in each bar (ends - starts + 1) and its
    clock span in minutes (diagnostic for missing minutes)."""
    bf = _R7_BAR_FRAME(m, bvc_t, count, starts, ends)
    bf["n_minutes"] = (np.asarray(ends) - np.asarray(starts) + 1).astype(np.int64)
    span = (
        # asi8 is missing from pandas-stubs
        (m.index[ends].asi8 - m.index[starts].asi8) // (60 * 10**9) + 1  # type: ignore[attr-defined]
        if len(ends)
        else np.zeros(0, np.int64)
    )
    bf["clock_minutes"] = np.asarray(span, dtype=np.int64)
    return bf


def _slope_from_stored(rho: float, s: float, sd_y_ddof1: float, n: int) -> float:
    """Implied slope rho sd(y) / s as report2.scale (sd(y) and s both ddof = 0); the stored sd_y has
    ddof = 1 and is converted with the stored number of rows."""
    return rho * sd_y_ddof1 * np.sqrt((n - 1.0) / n) / s


def e3_volume_bar_scale() -> tuple[dict[str, Any], dict[str, Any]]:
    D1 = json.loads(r7.RESULT.read_text())["D1_volume_bars"]
    stored: dict[str, dict[str, Any]] = {}
    for size in r7.VB_SIZES:
        n, sd_y = D1[size]["n_bars"], D1[size]["sd_y"]
        row: dict[str, Any] = {"n_bars": n, "sd_y": sd_y}
        for m_ in ("M10_bvc1m", "M4_bvc_t"):
            M = D1[size]["metrics"][m_]
            row[m_] = {
                "s": M["sd"],
                "rho": M["corr"],
                "implied_slope": _slope_from_stored(M["corr"], M["sd"], sd_y, n),
                "implied_slope_if_sd_y_ddof1": M["corr"] * sd_y / M["sd"],
            }
        stored[size] = row
    log(
        "E3 stored",
        {
            s: {m: round(float(v[m]["implied_slope"]), 4) for m in ("M10_bvc1m", "M4_bvc_t")}
            for s, v in stored.items()
        },
    )
    main_coins, _ = r5.coin_lists()
    parts: dict[str, list[pd.DataFrame]] = {size: [] for size in r7.VB_SIZES}
    t0 = time.time()
    r7.bar_frame = _bar_frame_minutes  # runtime wrapper only; report7.py is not changed
    try:
        for k, c in enumerate(main_coins):
            m, mf, count = r7._load_coin(c, first_month="2022-12")
            pred = pd.read_parquet(
                r5.pred_path("5min", c), columns=["date", "y", "set", "M10_bvc1m"]
            )
            pred = pred[pred["set"] == "main"]
            ev_days = pd.DatetimeIndex(pd.unique(pred["date"]))
            bars, _chk = r7.coin_volume_bars(m, mf, count, ev_days)
            for size, bf in bars.items():
                b = bf[bf["complete_all"]]
                parts[size].append(
                    pd.DataFrame(
                        {
                            "symbol": c,
                            "y": b["y"].to_numpy(),
                            "volume": b["volume"].to_numpy(),
                            "M10_bvc1m": b["M10_bvc1m"].to_numpy(),
                            "n_minutes": b["n_minutes"].to_numpy(),
                            "clock_minutes": b["clock_minutes"].to_numpy(),
                        }
                    )
                )
            if k % 40 == 0:
                log("E3 test", k, c, f"{time.time() - t0:.0f}s")
    finally:
        r7.bar_frame = _R7_BAR_FRAME
    gate: dict[str, Any] = {}
    res: dict[str, Any] = {"stored_values": stored, "minute_groups": {}}
    for size in r7.VB_SIZES:
        g = pd.concat(parts[size], ignore_index=True)
        g["M0b_median"] = D1[size]["training_constant"]["value"]
        m10, m0 = metric_row(g, "M10_bvc1m"), metric_row(g, "M0b_median")
        S = D1[size]["metrics"]
        gp: dict[str, Any] = {
            "n_bars": [len(g), D1[size]["n_bars"]],
            "n_coins": [int(g["symbol"].nunique()), D1[size]["n_coins"]],
            "M10_r2": [m10["r2"], S["M10_bvc1m"]["r2"]],
            "M10_mae": [m10["mae"], S["M10_bvc1m"]["mae"]],
            "M10_sd": [m10["sd"], S["M10_bvc1m"]["sd"]],
            "M10_corr": [m10["corr"], S["M10_bvc1m"]["corr"]],
            "M0b_mae": [m0["mae"], S["M0b_median"]["mae"]],
            "sd_y": [float(g["y"].std()), D1[size]["sd_y"]],
        }
        gp = {k: [*v, abs(v[0] - v[1])] for k, v in gp.items()}
        gp["bars_rows_differ_from_clock_minutes"] = int(
            (g["n_minutes"] != g["clock_minutes"]).sum()
        )
        gp["ok"] = bool(all(v[2] <= TOL_E3 for k, v in gp.items() if isinstance(v, list)))
        gate[size] = gp
        rank = g["n_minutes"].rank(method="first").to_numpy()
        grp = np.floor((rank - 1.0) * GROUPS_E3 / len(g)).astype(np.int64)
        rows: list[dict[str, Any]] = []
        for q in range(GROUPS_E3):
            x = g[grp == q]
            y = x["y"].to_numpy(float)
            mr, mc = metric_row(x, "M10_bvc1m"), metric_row(x, "M0b_median")
            rows.append(
                {
                    "group": q + 1,
                    "n_bars": len(x),
                    "minutes_median": float(x["n_minutes"].median()),
                    "minutes_min": int(x["n_minutes"].min()),
                    "minutes_max": int(x["n_minutes"].max()),
                    "sd_y": float(x["y"].std()),
                    "M10_bvc1m": {
                        "s": mr["sd"],
                        "rho": mr["corr"],
                        "implied_slope": mr["corr"] * float(y.std()) / mr["sd"],
                        "r2": mr["r2"],
                        "mae": mr["mae"],
                    },
                    "M0b_median_mae": mc["mae"],
                }
            )
        res["minute_groups"][size] = rows
        log(
            "E3",
            size,
            [
                (
                    r["minutes_median"],
                    round(r["M10_bvc1m"]["implied_slope"], 3),
                    round(r["M10_bvc1m"]["r2"], 3),
                )
                for r in rows
            ],
        )
    gate["passed"] = bool(all(gate[s]["ok"] for s in r7.VB_SIZES))
    log("E3 gate", json.dumps(r5.clean(gate)))
    return res, gate


# ========================================================================== E4 d.f., training coins
def _nu_shares(mf: pd.DataFrame) -> list[pd.DataFrame]:
    """Minute shares T_nu(z_k) and Phi(z_k) of report7.d2_df_sensitivity (minutes with sigma 0 and a
    nonzero return keep share 1 or 0, as the stored construction)."""
    valid = mf["bvc_t"].notna().to_numpy()
    z = mf["z"].to_numpy(float).copy()
    bt = mf["bvc_t"].to_numpy(float)
    inf_m = np.isnan(z) & valid
    z[inf_m] = np.where(bt[inf_m] > 0.5, np.inf, -np.inf)
    sh: dict[str, NDArray[np.float64]] = {}
    for key, nu in r7.D2_DF.items():
        p_ = norm.cdf(z) if nu is None else tdist.cdf(z, nu)
        sh[key] = np.where(valid, p_, np.nan)
    return [
        pd.DataFrame(
            {"bvc_t": sh[a], "bvc_n": sh[b], "volume": mf["volume"].to_numpy()}, index=mf.index
        )
        for a, b in r7.D2_PAIRS
    ]


def e4_df_training() -> tuple[dict[str, Any], dict[str, Any]]:
    T2 = json.loads((Path(OUT) / "train2_log.json").read_text())
    R2 = json.loads((Path(OUT) / "report2.json").read_text())
    store: dict[str, dict[str, list[NDArray[np.float64]]]] = {
        rule: {k: [] for k in ["y", "volume", "bvc1m_t", *r7.D2_DF]} for rule in ob.RULES
    }
    diff: dict[str, dict[str, Any]] = {
        rule: {
            "max_abs_t0.25_vs_bvc1m_t": 0.0,
            "max_abs_normal_vs_bvc1m_n": 0.0,
            "nan_recomputed": 0,
        }
        for rule in ob.RULES
    }
    t0 = time.time()
    for c in DEV:  # train2 order
        minutes = ob.load_minutes(c)
        mf = ob.minute_features(minutes)
        mfi = mf.loc[TRAIN[0] : TRAIN[1] + " 23:59"]
        frs = _nu_shares(mfi)
        for rule in ob.RULES:
            f = ob.features(
                ob.aggregate(minutes, rule), rule, ob.minute_bvc(mf, rule)
            )  # = run.frames2
            sel = (
                f["usable2"] & (f["date"] >= TRAIN[0]) & (f["date"] <= TRAIN[1])
            )  # = run.train2 rows
            g = f[sel]
            e: dict[str, NDArray[np.float64]] = {}
            for (a, b), fr in zip(r7.D2_PAIRS, frs, strict=True):
                mb = ob.minute_bvc(fr, rule).reindex(g.index)
                e[a], e[b] = mb["bvc1m_t"].to_numpy(), mb["bvc1m_n"].to_numpy()
            d = diff[rule]
            d["max_abs_t0.25_vs_bvc1m_t"] = max(
                d["max_abs_t0.25_vs_bvc1m_t"],
                float(np.max(np.abs(e["t0.25"] - g["bvc1m_t"].to_numpy(float)))),
            )
            d["max_abs_normal_vs_bvc1m_n"] = max(
                d["max_abs_normal_vs_bvc1m_n"],
                float(np.max(np.abs(e["normal"] - g["bvc1m_n"].to_numpy(float)))),
            )
            d["nan_recomputed"] += int(sum(np.isnan(v).sum() for v in e.values()))
            st = store[rule]
            st["y"].append(g["y"].to_numpy(float))
            st["volume"].append(g["volume"].to_numpy(float))
            st["bvc1m_t"].append(g["bvc1m_t"].to_numpy(float))
            for key in r7.D2_DF:
                st[key].append(e[key])
        log(
            "E4 train",
            c,
            {r: int(sum(len(v) for v in store[r]["y"])) for r in ob.RULES},
            f"{time.time() - t0:.0f}s",
        )
    res: dict[str, Any] = {"training_coins": {}, "test_coins_from_report7_D2": {}}
    gate: dict[str, Any] = {}
    for rule in ob.RULES:
        g = pd.DataFrame({k: np.concatenate(v) for k, v in store[rule].items()})
        y = g["y"].to_numpy(float)
        row: dict[str, Any] = {"n_rows": len(g), "sd_y": float(g["y"].std())}
        for key in r7.D2_DF:
            mr = metric_row(g, key)
            row[key] = {
                "r2": mr["r2"],
                "mae": mr["mae"],
                "rho": mr["corr"],
                "s": mr["sd"],
                "implied_slope": mr["corr"] * float(y.std()) / mr["sd"],
            }
        res["training_coins"][rule] = row
        L = T2[rule]
        cal = est.fit_calibration(g["t0.25"].to_numpy(), y)
        gr: dict[str, Any] = {
            "n_rows": [len(g), L["n_train"]],
            "median_y": [float(np.median(y)), L["median"]],
            "cal_M12_on_t0.25": [list(cal), L["cal"]["M12_bvc1m_cal"]],
            **diff[rule],
        }
        gr["abs_diff_median"] = abs(gr["median_y"][0] - gr["median_y"][1])
        gr["abs_diff_cal"] = float(
            np.max(np.abs(np.asarray(cal) - np.asarray(L["cal"]["M12_bvc1m_cal"])))
        )
        gr["ok"] = bool(
            gr["n_rows"][0] == gr["n_rows"][1]
            and gr["abs_diff_median"] <= TOL_E4
            and gr["abs_diff_cal"] <= TOL_E4
            and gr["max_abs_t0.25_vs_bvc1m_t"] <= TOL_E4
            and gr["max_abs_normal_vs_bvc1m_n"] <= TOL_E4
            and gr["nan_recomputed"] == 0
        )
        # test coins, stored report7 D2 values (not recomputed)
        D = json.loads(r7.RESULT.read_text())["D2_df_sensitivity"][rule]
        tr: dict[str, Any] = {"n_rows": D["n_rows"], "sd_y": D["sd_y"]}
        for key in r7.D2_DF:
            tr[key] = {
                "rho": D[key]["corr"],
                "s": D[key]["sd"],
                "implied_slope": _slope_from_stored(
                    D[key]["corr"], D[key]["sd"], D["sd_y"], D["n_rows"]
                ),
            }
        res["test_coins_from_report7_D2"][rule] = tr
        sc = R2["scale"][rule]["M10_bvc1m"]
        gr["test_t0.25_implied_slope_vs_report2_scale_M10"] = [
            tr["t0.25"]["implied_slope"],
            sc["implied_slope"],
            abs(tr["t0.25"]["implied_slope"] - sc["implied_slope"]),
        ]
        gr["ok"] = bool(gr["ok"] and gr["test_t0.25_implied_slope_vs_report2_scale_M10"][2] <= 1e-6)
        gate[rule] = gr
        log(
            "E4",
            rule,
            {k: (round(row[k]["r2"], 4), round(row[k]["implied_slope"], 3)) for k in r7.D2_DF},
        )
    gate["passed"] = bool(all(gate[r]["ok"] for r in ob.RULES))
    gate["note"] = (
        "train2_log.json stores, for the training rows, n_train, the median of y and the M12 "
        "calibration fitted on the one-minute t0.25 BVC; nothing stored covers the one-minute "
        "normal BVC or the other nu on the training rows, so those are checked against the stored "
        "construction (orderflow.bars.minute_bvc bvc1m_n of the same rows) only."
    )
    log("E4 gate", json.dumps(r5.clean(gate)))
    return res, gate


# ==================================================================================== choices, main
CHOICES = {
    "common": {
        "label": "all E results are later than supplement D (补充 E, written 2026-12-04T19:09:39Z "
        "before computing); descriptive only, no tests.",
        "data": "stored predictions runs/orderflow/pred2_*, the local USD-M one-minute klines, the "
        "result files of report2-report7 and train2_log.json; nothing after 2026-08-31; nothing "
        "downloaded or trained.",
        "gates": "each part stops if its gate fails; tolerances: 1e-12 for E1, E2 and E4 "
        "(identical code on identical inputs), 1e-9 for E3 (as required for the rebuilt volume "
        "bars); E4 also checks its derivation of the test-coin implied slope against report2.json "
        "scale (1e-6, stored float32 predictions there).",
    },
    "E1": {
        "construction": "report7.d3_placebos / report3.a1_vpin_equal: pred2_5min main rows, "
        "report4._a1_rows (>= 30 days, >= 2,000 bars with a positive bucket size), stored bucket "
        "column, split equal-volume buckets (downstream.vpin_equal), 50-bucket windows, coins with "
        ">= 100 windows (154). Columns: raw within-coin correlation and linear partial correlation "
        "(report4._stats, Table vpin), log-linear partial correlation (A14), restarted partial "
        "correlation (A15: segments at date gaps > 1 day, segments < 200 bars dropped, >= 100 "
        "windows), cross-coin correlation of mean VPIN levels with split bars (A1) and with bars "
        "not split (downstream.vpin_detail, A10).",
        "columns_not_computed": "Table vpin also prints corr_vc and bias; the addendum lists the "
        "columns to compute (raw, linear, log-linear, restarted, cross-coin split / not split), so "
        "corr_vc and bias are not reported for the draws (corr_vc of draw 0 is used in the gate "
        "only).",
        "random_numbers": "draw b = 1..100: one np.random.default_rng(b), consumed in coin order "
        "(sorted symbols, as groupby), within a coin plc_y, plc_M9, plc_M4 (rng.permutation of the "
        "series), the day permutation (rng.permutation of the sorted unique dates), then the "
        "time-of-day placebo (slots 0..287, one rng.permutation per non-empty slot). Coins yielded "
        "by _a1_rows consume numbers even if they had < 100 windows (none had). Draw 0 = the "
        "stored construction: default_rng(0) for the first four placebos and a separate "
        "default_rng(0) for the time-of-day placebo (report7 D3).",
        "parallelism": "multiprocessing (spawn) pool over coins. A first pass per draw (also on "
        "the pool, over draws) consumes the same random numbers (permutations of the same lengths "
        "in the same order) and records each generator state at the start of every coin; each coin "
        "task restores the state, builds the placebos and checks that its generator ends at the "
        "recorded state of the next coin (gate: generator_state_continuity_all_draws_coins). "
        "Within a coin, 21 draws (105 placebo series) go into one downstream.vpin_equal / "
        "vpin_detail call; every series is computed independently in those functions.",
        "vectorisation": "the day permutation uses np.searchsorted codes instead of the dict of "
        "report3, and the time-of-day shuffle precomputes the slot positions; for draw 0 both are "
        "checked to give arrays identical to the literal report3 / report7.tod_shuffle code for "
        "every coin.",
        "loglinear_filter": "as A14 / D3, windows with a non-positive value in any series computed "
        "together are dropped; here the series of one draw (y, the concentration index and the "
        "five placebos of that draw; the draw-0 estimators have no non-positive values). "
        "Non-positive values occur only for the bar-shuffled whole-bar t0.25 placebo (plc_M4): a "
        "50-bucket VPIN of exactly 0 when the 50 buckets are filled by one or a few very large "
        "bars (a single bar spans up to 102 buckets) that received a shuffled share of exactly 0.5 "
        "(zero-return bars). Counts: 1,502 of 128,525,227 window-draw rows, in 68 coin-draws of 7 "
        "coins, none in draw 0 (so A14 and D3 are reproduced exactly); in those draws the windows "
        "are dropped for all five placebos of the draw (see loglinear_* counts in the results).",
        "distribution_over_draws": "(a) per draw the coin mean (np.nanmean over coins; restarted "
        "over the coins with a restarted value) or the cross-coin correlation; mean and "
        "np.percentile 2.5 / 97.5 (linear interpolation) over draws 1..100; draw 0 is not among "
        "the 100; the 101 per-draw values are stored (per_draw_coin_mean, draw 0 first). "
        "Percentile rank of draw 0 = 100 x (draws below + 0.5 x draws equal) / 100; the numbers of "
        "draws below and above are also given.",
        "draw_averaged": "(b) per coin the mean over draws 1..100 of the per-coin statistic (for "
        "the cross-coin columns: of the mean VPIN level), then coin mean and report3._boot_ci "
        "(1,000 coin resamples, seed 0), or cross-coin correlation with the true mean level and "
        "its coin bootstrap interval.",
        "paired_differences": "(c) per coin: linear partial correlation of the estimator "
        "(draw-independent, the A1 / A20 per-coin values) minus the draw-averaged (1..100) day or "
        "time-of-day placebo; and time-of-day minus day (both draw-averaged); coin mean and "
        "report3._boot_ci.",
    },
    "E2": {
        "construction": "report7.d4_concentration_volume unchanged (report7.window_duration_days); "
        "gap windows = the windows flagged there (a gap of more than one day between consecutive "
        "bars inside the window, the share_windows_spanning_gap rule).",
        "without_gap": "within-coin Pearson correlations over the windows that do not span a gap; "
        "coins kept if at least 100 such windows remain (the >= 100-window rule of Table vpin); "
        "coin mean and report3._boot_ci (1,000, seed 0).",
        "partial": "whole-bar t0.25 VPIN and -log(duration) each residualized on the concentration "
        "index within coin (np.polyfit degree 1, as the partial correlation of Table vpin), "
        "Pearson correlation of the residuals; with all windows and without the gap windows.",
    },
    "E3": {
        "stored": "s = stored sd (ddof 0) and rho = stored corr of report7 D1 metrics; implied "
        "slope = rho sd(y) / s with sd(y) and s both ddof 0 as report2.scale, sd(y) obtained from "
        "the stored sd_y (ddof 1) times sqrt((n-1)/n) with the stored n_bars; the slope with the "
        "ddof-1 sd_y as stored is also listed (they differ by a factor below 1 + 1e-6).",
        "rebuild": "test coins, main coin-days, bars rebuilt with report7.coin_volume_bars / "
        "volume_bar_bounds / bar_frame and report7._load_coin (report7.bar_frame wrapped at "
        "runtime to add the number of minutes of each bar; report7.py is not changed); rows = bars "
        "where whole-bar t0.25, whole-bar normal and one-minute t0.25 BVC are all defined (report7 "
        "D1 rows); constant = stored D1 training constant. Gate: pooled n, R2, MAE, sd and corr of "
        "one-minute BVC and the constant MAE equal report7 D1 (1e-9).",
        "minutes": "number of minutes of a bar = number of one-minute klines in it (last position "
        "- first position + 1 in the loaded minute frame, zero-volume minutes included); bars "
        "whose clock span differs from it (missing minutes) are counted in the gate.",
        "groups": "four equal-frequency groups per size over all coins pooled (coins in sorted "
        "order, bars in time order), by rank of the number of minutes with ties broken by row "
        "order (as report5.elasticity_cells and tertiles), group = floor((rank-1) x 4 / N); bars "
        "with the same number of minutes can fall in two adjacent groups (min and max reported).",
        "group_metrics": "report2.metric_row within the group: R2 = 1 - MSE / Var(y) with the "
        "group variance (ddof 0), MAE, s = sd (ddof 0), rho; implied slope = rho sd(y) / s with "
        "ddof 0 (report2.scale); sd(y) reported with ddof 1 (as report7 D1 sd_y); constant MAE of "
        "the stored training constant.",
    },
    "E4": {
        "rows": "ten training coins (run.DEV, train2 order), training period "
        "2021-03-01..2022-12-31, rows of run.train2: usable2 bars of "
        "ob.features(ob.aggregate(minutes, rule), rule, ob.minute_bvc(mf, rule)) (= run.frames2 "
        "without the intrabar windows), no universe filter, pooled over coins.",
        "shares": "as report7 D2: minute shares T_nu(z_k) and Phi(z_k) of "
        "orderflow.bars.minute_features z (sigma-0 minutes with a nonzero return keep share 1 or "
        "0), aggregated with orderflow.bars.minute_bvc (99.9% rule); minute features computed on "
        "the full history, then restricted to the training period (bins aligned at UTC midnight).",
        "metrics": "report2.metric_row: R2 (Var ddof 0), MAE, rho = corr, s = sd (ddof 0); implied "
        "slope rho sd(y) / s with ddof 0 (report2.scale); sd_y ddof 1 (as report2 / report7 D2).",
        "test_coins": "report7 D2 stored corr and sd (not recomputed); implied slope with the "
        "stored sd_y (ddof 1) converted to ddof 0 with the stored n_rows, as in E3.",
        "gate": "n rows = train2_log n_train; median of y = train2_log median; the M12 calibration "
        "(orderflow.estimators.fit_calibration) refitted on the recomputed t0.25 shares = "
        "train2_log cal M12_bvc1m_cal; t0.25 and normal shares equal the stored construction "
        "bvc1m_t / bvc1m_n of the same rows (all 1e-12).",
    },
}

PARTS = {
    "E1": (e1_placebo_draws, "E1_placebo_draws"),
    "E2": (e2_gap_windows, "E2_gap_windows"),
    "E3": (e3_volume_bar_scale, "E3_volume_bar_scale"),
    "E4": (e4_df_training, "E4_df_training"),
}


def main(parts: list[str]) -> None:
    t_start = time.time()
    res: dict[str, Any] = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    res["spec"] = SPEC
    res.setdefault("choices", {})["common"] = CHOICES["common"]
    res.setdefault("gates", {})
    res.setdefault("runtime_seconds", {})
    log("report8 start", parts)
    for part in ("E1", "E2", "E3", "E4"):
        if part not in parts:
            continue
        fn, key = PARTS[part]
        t0 = time.time()
        out, gate = fn()
        res["gates"][part] = r5.clean(gate)
        res["choices"][part] = CHOICES[part]
        res["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if not gate["passed"]:
            res.pop(key, None)
            with RESULT.open("w") as fh:
                json.dump(res, fh, indent=1, allow_nan=False)
            log(part, "GATE FAILED; results not written; stopping")
            sys.exit(1)
        res[key] = r5.clean(out)
        res["runtime_seconds"][part] = time.time() - t0
        with RESULT.open("w") as fh:
            json.dump(res, fh, indent=1, allow_nan=False)
        log(part, "written", f"{time.time() - t0:.0f}s")
    log("report8 done", parts, f"{time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1:] or ["E1", "E2", "E3", "E4"])
