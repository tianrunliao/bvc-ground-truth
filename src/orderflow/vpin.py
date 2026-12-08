"""Sections 9.1-9.3 (VPIN) and Appendix B: the results behind Tables vpin, vpin1m, vpinrob and
vpinseq and Figure vpin.

time_buckets             VPIN with buckets that a bar joins whole (downstream.vpin_detail): within-
                         coin and partial correlations with true VPIN given the concentration index,
                         bias, bucket MAE and levels of every estimator and four placebos; per-coin
                         values in vpin_time_buckets_by_coin.csv.
equal_volume_buckets     the same with bars split across equal-volume buckets
                         (downstream.vpin_equal) and coin-bootstrap intervals; per-coin values in
                         vpin_equal_buckets_by_coin.csv.
normal_whole_bar         the row of uncalibrated whole-bar normal BVC.
one_minute_bars          Table vpin1m: VPIN from one-minute bars and one-minute BVC shares; per-coin
                         values in vpin_one_minute_by_coin.csv.
cross_coin_not_split     cross-coin correlation of mean VPIN levels with bars not split, from the
                         time-bucket file.
log_and_restarted        log-linear partial correlations and partial correlations with the buckets
                         restarted at universe gaps.
placebos                 time-of-day and day placebos for every column of Table vpinrob.
placebo_draws            100 further draws of the five placebos (multiprocessing pool): distribution
                         over draws, draw-averaged placebos, paired differences.
placebo_differences      partial correlation of each estimator minus that of the day placebo.
concentration_duration   within-coin correlation of the window concentration index and of true and
                         whole-bar t0.25 VPIN with minus the log window duration.
gap_windows              concentration_duration without the windows that span a universe gap,
                         and the partial correlation of whole-bar t0.25 VPIN with minus the log
                         duration given the concentration index.

Reads the stored 5-minute predictions (runs/orderflow/pred2_5min) and, for one_minute_bars, the
local one-minute klines; the later parts check their recomputations against the earlier results in
vpin.json and the per-coin files, so the parts run in this order. Trains nothing, downloads
nothing, uses no data after 2026-08-31.

    python -m orderflow.vpin [part ...]   # writes / merges runs/orderflow/vpin.json
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from numpy.typing import NDArray

from orderflow import bars as ob
from orderflow import downstream as ds
from orderflow.common import (
    MECH_SET,
    MIN_DAYS,
    TOL,
    VPIN_SET,
    PartResult,
    _boot_ci,
    clean,
    load,
    load_all,
    load_key_rows,
    load_vpin_set,
    log,
    run_parts,
    vpin_rows,
    vpin_stats,
)
from orderflow.run import OUT

RESULT = Path(OUT) / "vpin.json"
DAY_PLACEBO_KEYS = ["plc_y_tod", "plc_y_day"]
CHECK_KEYS = [
    *MECH_SET[1:],
    "plc_y",
    "plc_M4",
]  # the log_and_restarted series, recomputed for the checks
TOD_SLOTS = 288
BAR_NS = 5 * 60 * 10**9
DAY_NS = 86400 * 10**9
N_DRAWS = 100
PLACEBOS = [
    "plc_y",
    "plc_M9",
    "plc_M4",
    "plc_y_day",
    "plc_y_tod",
]  # order of random-number use within a coin
DRAW_EST = [
    "M3_bvc_normal",
    "M4_bvc_t",
    "M5_bvc_cal",
    "M10_bvc1m",
    "M12_bvc1m_cal",
    "M15_gbm_bvc1m",
    "M9_mamba",
]
EST_ALL = [*VPIN_SET[1:], "M3_bvc_normal"]  # estimators carried in draw 0 (checks)
STORED4 = [
    "plc_y",
    "plc_M9",
    "plc_M4",
    "plc_y_day",
]  # placebos of time_buckets, equal_volume_buckets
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
TOL_DRAWS = 1e-12
TOL_GAP = 1e-12
DIFF_EST = [
    "M3_bvc_normal",
    "M4_bvc_t",
    "M5_bvc_cal",
    "M10_bvc1m",
    "M12_bvc1m_cal",
    "M6_gbm",
    "M9_mamba",
    "M15_gbm_bvc1m",
]
PLACEBO = "plc_y_day"


# -------------------------------------------------------------------- time and equal-volume buckets


def time_bucket_vpin(g: pd.DataFrame) -> dict[str, Any]:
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
        # reset buckets at universe gaps (robustness)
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
    d.to_csv(Path(OUT) / "vpin_time_buckets_by_coin.csv")
    return out


def equal_bucket_vpin(g: pd.DataFrame) -> dict[str, Any]:
    """Same coins, rows and placebos as time_bucket_vpin, with equal-volume buckets."""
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
        perm = dict(zip(ud, rng.permutation(ud), strict=True))
        order = np.argsort(np.array([perm[d] for d in dates]), kind="stable")
        sh["plc_y_day"] = sh["y"][order]
        roll, bucket = ds.vpin_equal(x["volume"].to_numpy(), sh, x["bucket"].to_numpy())
        if len(roll) < 100:
            continue
        r: dict[str, Any] = {"symbol": s, "n_buckets": len(bucket)}
        t, vc = roll["y"], roll["vc"]
        resid_t = t - np.polyval(np.polyfit(vc, t, 1), vc)
        for m in sh:
            if m == "y":
                continue
            e = roll[m]
            r[f"corr_{m}"] = t.corr(e)
            resid_e = e - np.polyval(np.polyfit(vc, e, 1), vc)
            r[f"pcorr_{m}"] = float(np.corrcoef(resid_t, resid_e)[0, 1])
            r[f"corr_vc_{m}"] = e.corr(vc)
            r[f"bias_{m}"] = float((e - t).mean())
            r[f"bucket_mae_{m}"] = float(np.abs(bucket[m] - bucket["y"]).mean())
            r[f"level_{m}"] = float(e.mean())
        r["corr_vc_true"] = t.corr(vc)
        r["level_y"] = float(t.mean())
        rows.append(r)
    d = pd.DataFrame(rows).set_index("symbol")
    d.to_csv(Path(OUT) / "vpin_equal_buckets_by_coin.csv")
    out: dict[str, Any] = {
        "n_symbols": len(d),
        "true_level_mean": float(d["level_y"].mean()),
        "corr_vc_true_mean": float(d["corr_vc_true"].mean()),
        "median_buckets": float(d["n_buckets"].median()),
    }
    lev_y = d["level_y"].to_numpy()
    for m in [*VPIN_SET[1:], "plc_y", "plc_M9", "plc_M4", "plc_y_day"]:
        o: dict[str, Any] = {
            k: float(d[f"{k}_{m}"].mean())
            for k in ("corr", "pcorr", "corr_vc", "bias", "bucket_mae")
        }
        o["corr_median"] = float(d[f"corr_{m}"].median())
        o["corr_ci95"] = _boot_ci(d[f"corr_{m}"].to_numpy(), np.nanmean)
        o["pcorr_ci95"] = _boot_ci(d[f"pcorr_{m}"].to_numpy(), np.nanmean)
        lev = d[f"level_{m}"].to_numpy()
        o["cross_symbol_level_corr"] = float(np.corrcoef(lev, lev_y)[0, 1])
        idx = np.arange(len(lev))
        o["cross_symbol_level_corr_ci95"] = _boot_ci(
            idx, lambda k, lev=lev: np.corrcoef(lev[k], lev_y[k])[0, 1]
        )
        o["pcorr_share_positive"] = float((d[f"pcorr_{m}"] > 0).mean())
        out[m] = o
    for a, b in (("M15_gbm_bvc1m", "M12_bvc1m_cal"), ("M12_bvc1m_cal", "M5_bvc_cal")):
        diff = d[f"pcorr_{a}"] - d[f"pcorr_{b}"]
        out[f"pcorr_{a}_minus_{b}"] = {
            "share_positive": float((diff > 0).mean()),
            "median": float(diff.median()),
        }
    return out


def _summarise(d: pd.DataFrame, keys: Sequence[str], prefix: str = "") -> dict[str, Any]:
    lev_y = d[f"{prefix}level_y"].to_numpy()
    idx = np.arange(len(d))
    out: dict[str, Any] = {
        "n_symbols": len(d),
        "corr_vc_true_mean": float(d[f"{prefix}corr_vc_true"].mean()),
        "true_level_mean": float(lev_y.mean()),
    }
    for m in keys:
        lev = d[f"{prefix}level_{m}"].to_numpy()
        out[m] = {k: float(d[f"{prefix}{k}_{m}"].mean()) for k in ("corr", "pcorr", "corr_vc")}
        out[m]["corr_ci95"] = _boot_ci(d[f"{prefix}corr_{m}"].to_numpy(), np.nanmean)
        out[m]["pcorr_ci95"] = _boot_ci(d[f"{prefix}pcorr_{m}"].to_numpy(), np.nanmean)
        out[m]["cross_symbol_level_corr"] = float(np.corrcoef(lev, lev_y)[0, 1])
        out[m]["cross_symbol_level_corr_ci95"] = _boot_ci(
            idx, lambda k, lev=lev: np.corrcoef(lev[k], lev_y[k])[0, 1]
        )
    return out


def normal_row(g5: pd.DataFrame) -> dict[str, Any]:
    keys = ["M3_bvc_normal", "M4_bvc_t"]
    rows: list[dict[str, Any]] = []
    for s, x in vpin_rows(g5):
        sh = {m: x[m].to_numpy() for m in ["y", *keys]}
        roll, _b = ds.vpin_equal(x["volume"].to_numpy(), sh, x["bucket"].to_numpy())
        if len(roll) < 100:
            continue
        rows.append({"symbol": s, **vpin_stats(roll, keys)})
    d = pd.DataFrame(rows).set_index("symbol")
    out = _summarise(d, keys)
    for m in keys:
        out[m]["bias"] = float((d[f"level_{m}"] - d["level_y"]).mean())
    return out


def one_minute_vpin(g5: pd.DataFrame) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for s, x in vpin_rows(g5):
        bucket5 = x["bucket"]
        m = ob.load_minutes(s)
        m = m.loc[x.index.min() - pd.Timedelta(days=2) : x.index.max() + pd.Timedelta(minutes=5)]
        mf = ob.minute_features(m)
        bar = cast(pd.DatetimeIndex, mf.index).floor("5min")
        keep = (
            bar.isin(bucket5.index) & (m["volume"] > 0).to_numpy() & mf["bvc_t"].notna().to_numpy()
        )
        mm, ff = m[keep], mf[keep]
        bsize = bucket5.reindex(cast(pd.DatetimeIndex, ff.index).floor("5min")).to_numpy()
        sh = {
            "y": (mm["taker_buy_volume"] / mm["volume"]).clip(0.0, 1.0).to_numpy(),
            "bvc_t": ff["bvc_t"].to_numpy(),
            "bvc_n": ff["bvc_n"].to_numpy(),
        }
        roll, bucket = ds.vpin_equal(mm["volume"].to_numpy(), sh, bsize)
        if len(roll) < 100:
            continue
        r: dict[str, Any] = {
            "symbol": s,
            "n_minutes": len(mm),
            "n_buckets": len(bucket),
            "minute_volume_share": float(mm["volume"].sum() / x["volume"].sum()),
        }
        r.update(vpin_stats(roll, ["bvc_t", "bvc_n"]))
        rows.append(r)
        print(
            "one_minute_bars",
            s,
            round(r["corr_vc_bvc_t"], 3),
            round(r["pcorr_bvc_t"], 3),
            flush=True,
        )
    d = pd.DataFrame(rows).set_index("symbol")
    d.to_csv(Path(OUT) / "vpin_one_minute_by_coin.csv")
    out = _summarise(d, ["bvc_t", "bvc_n"])
    out["min_minute_volume_share"] = float(d["minute_volume_share"].min())
    return out


def cross_coin_not_split() -> dict[str, Any]:
    d = pd.read_csv(Path(OUT) / "vpin_time_buckets_by_coin.csv").set_index("symbol")
    lev_y = d["level_y"].to_numpy()
    idx = np.arange(len(d))
    out: dict[str, Any] = {"n_symbols": len(d)}
    for m in [c[len("level_") :] for c in d.columns if c.startswith("level_") and c != "level_y"]:
        lev = d[f"level_{m}"].to_numpy()
        out[m] = {
            "cross_symbol_level_corr": float(np.corrcoef(lev, lev_y)[0, 1]),
            "cross_symbol_level_corr_ci95": _boot_ci(
                idx, lambda k, lev=lev: np.corrcoef(lev[k], lev_y[k])[0, 1]
            ),
        }
    return out


def log_and_restarted_vpin(g5: pd.DataFrame) -> dict[str, Any]:
    rng = np.random.default_rng(0)  # same permutations as equal_bucket_vpin
    keys = [*MECH_SET[1:], "plc_y", "plc_M4"]
    rows: list[dict[str, Any]] = []
    for s, x in vpin_rows(g5):
        sh = {m: x[m].to_numpy() for m in VPIN_SET}
        sh["plc_y"] = rng.permutation(sh["y"])
        sh["plc_M9"] = rng.permutation(sh["M9_mamba"])
        sh["plc_M4"] = rng.permutation(sh["M4_bvc_t"])
        dates = x["date"].to_numpy()
        ud = np.unique(dates)
        perm = dict(zip(ud, rng.permutation(ud), strict=True))
        # keeps the RNG stream aligned with equal_bucket_vpin
        _ = np.argsort(np.array([perm[d] for d in dates]), kind="stable")
        sh = {k: sh[k] for k in ["y", *keys]}
        vol, bsz = x["volume"].to_numpy(), x["bucket"].to_numpy()
        roll, _b = ds.vpin_equal(vol, sh, bsz)
        if len(roll) < 100:
            continue
        r: dict[str, Any] = {"symbol": s}
        r.update(vpin_stats(roll, keys))  # reproduces equal_volume_buckets (check)
        lr = roll[(roll[["y", "vc", *keys]] > 0).all(axis=1)]
        lt, lvc = np.log(lr["y"]), np.log(lr["vc"])
        res_t = lt - np.polyval(np.polyfit(lvc, lt, 1), lvc)
        for m in keys:
            le = np.log(lr[m])
            res_e = le - np.polyval(np.polyfit(lvc, le, 1), lvc)
            r[f"logpcorr_{m}"] = float(np.corrcoef(res_t, res_e)[0, 1])
        dd = pd.to_datetime(pd.Series(dates)).diff().dt.days.fillna(0).to_numpy()
        seg = np.cumsum(dd > 1)
        parts: list[pd.DataFrame] = []
        for k in np.unique(seg):
            w = seg == k
            if w.sum() < 200:
                continue
            rr, _bb = ds.vpin_equal(vol[w], {q: v[w] for q, v in sh.items()}, bsz[w])
            if len(rr):
                parts.append(rr)
        if parts:
            rr = pd.concat(parts, ignore_index=True)
            if len(rr) >= 100:
                r.update(vpin_stats(rr, keys, prefix="reset_"))
                r["n_segments"] = len(parts)
        rows.append(r)
    d = pd.DataFrame(rows).set_index("symbol")
    out: dict[str, Any] = {"check": _summarise(d, keys)}
    out["log_pcorr"] = {
        m: {
            "mean": float(d[f"logpcorr_{m}"].mean()),
            "ci95": _boot_ci(d[f"logpcorr_{m}"].to_numpy(), np.nanmean),
        }
        for m in keys
    }
    dr = d.dropna(subset=["reset_level_y"])
    out["gap_reset"] = _summarise(dr, keys, prefix="reset_")
    out["gap_reset"]["median_segments"] = float(dr["n_segments"].median())
    return out


def time_buckets() -> dict[str, Any]:
    g = load_all("5min")
    return time_bucket_vpin(g[g["set"] == "main"])


def equal_volume_buckets() -> dict[str, Any]:
    g = load_key_rows()["5min"]
    return equal_bucket_vpin(g[g["set"] == "main"].set_index("open_time"))


def normal_whole_bar() -> dict[str, Any]:
    g = load(
        "5min", ["date", "symbol", "y", "volume", "set", "bucket", "M3_bvc_normal", "M4_bvc_t"]
    )  # index: open_time
    return normal_row(g[g["set"] == "main"])


def one_minute_bars() -> dict[str, Any]:
    g = load_vpin_set()["5min"]
    return one_minute_vpin(g[g["set"] == "main"].set_index("open_time"))


def log_and_restarted() -> dict[str, Any]:
    g = load_vpin_set()["5min"]
    return log_and_restarted_vpin(g[g["set"] == "main"].set_index("open_time"))


# ---------------------------------------------------------------------------------- placebos


def _vpin_rows() -> pd.DataFrame:
    # index: open_time
    g = load("5min", ["date", "symbol", "y", "volume", "set", "bucket", *VPIN_SET[1:]])
    return g[g["set"] == "main"]


def tod_shuffle(
    y: NDArray[np.float64], index: pd.DatetimeIndex, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Within one coin: y permuted among the bars of the same UTC 5-minute slot (0..287) on
    different days; slots in order 0..287, one rng.permutation per slot."""
    slot = np.asarray(index.hour * 12 + index.minute // 5)
    out = np.array(y, copy=True)
    for k in range(TOD_SLOTS):
        pos = np.flatnonzero(slot == k)
        if len(pos):
            out[pos] = y[pos[rng.permutation(len(pos))]]
    return out


def placebos() -> tuple[dict[str, Any], dict[str, Any]]:
    g = _vpin_rows()
    rng = np.random.default_rng(0)  # stream of equal_bucket_vpin / time_bucket_vpin
    rng_tod = np.random.default_rng(0)  # separate stream for the new placebo
    keys = CHECK_KEYS + DAY_PLACEBO_KEYS
    rows: list[dict[str, Any]] = []
    n_log_dropped, n_log_rows, slot_bad = 0, 0, 0
    t0 = time.time()
    for k_, (s, x) in enumerate(vpin_rows(g)):
        xi = cast(pd.DatetimeIndex, x.index)
        sh = {m: x[m].to_numpy() for m in VPIN_SET}
        sh["plc_y"] = rng.permutation(sh["y"])
        sh["plc_M9"] = rng.permutation(sh["M9_mamba"])
        sh["plc_M4"] = rng.permutation(sh["M4_bvc_t"])
        dates = x["date"].to_numpy()
        ud = np.unique(dates)
        perm = dict(zip(ud, rng.permutation(ud), strict=True))
        order = np.argsort(np.array([perm[d] for d in dates]), kind="stable")
        sh["plc_y_day"] = sh["y"][order]
        slot_bad += int((np.asarray(xi.minute) % 5 != 0).sum() + (np.asarray(xi.second) != 0).sum())
        sh["plc_y_tod"] = tod_shuffle(sh["y"], xi, rng_tod)
        sh = {q: sh[q] for q in ["y", *keys]}
        vol, bsz = x["volume"].to_numpy(), x["bucket"].to_numpy()
        roll, _b = ds.vpin_equal(vol, sh, bsz)
        if len(roll) < 100:
            continue
        r: dict[str, Any] = {"symbol": s, "n_windows": len(roll)}
        r.update(vpin_stats(roll, keys))  # linear (equal_volume_buckets)
        pos = (roll[["y", "vc", *keys]] > 0).all(axis=1)  # log-linear (log_and_restarted)
        n_log_dropped += int((~pos).sum())
        n_log_rows += len(pos)
        lr = roll[pos]
        lt, lvc = np.log(lr["y"]), np.log(lr["vc"])
        res_t = lt - np.polyval(np.polyfit(lvc, lt, 1), lvc)
        for m in keys:
            le = np.log(lr[m])
            res_e = le - np.polyval(np.polyfit(lvc, le, 1), lvc)
            r[f"logpcorr_{m}"] = float(np.corrcoef(res_t, res_e)[0, 1])
        dd = pd.to_datetime(pd.Series(dates)).diff().dt.days.fillna(0).to_numpy()  # restarted
        seg = np.cumsum(dd > 1)
        parts: list[pd.DataFrame] = []
        for kk in np.unique(seg):
            w = seg == kk
            if w.sum() < 200:
                continue
            rr, _bb = ds.vpin_equal(vol[w], {q: v[w] for q, v in sh.items()}, bsz[w])
            if len(rr):
                parts.append(rr)
        if parts:
            rr = pd.concat(parts, ignore_index=True)
            if len(rr) >= 100:
                r.update(vpin_stats(rr, keys, prefix="reset_"))
                r["n_segments"] = len(parts)
        roll2, _b2 = ds.vpin_detail(vol, sh, bsz)  # bars not split (time_bucket_vpin)
        if len(roll2) >= 100:
            r["ns_level_y"] = float(roll2["y"].mean())
            for m in keys:
                r[f"ns_level_{m}"] = float(roll2[m].mean())
        rows.append(r)
        if k_ % 20 == 0:
            log("placebos", k_, s, f"{time.time() - t0:.0f}s")
    d = pd.DataFrame(rows).set_index("symbol")
    dr = d.dropna(subset=["reset_level_y"])
    dn = d.dropna(subset=["ns_level_y"])

    def cross(dd_: pd.DataFrame, pre: str, m: str) -> dict[str, Any]:
        lev, lev_y = dd_[f"{pre}level_{m}"].to_numpy(), dd_[f"{pre}level_y"].to_numpy()
        idx = np.arange(len(dd_))
        return {
            "corr": float(np.corrcoef(lev, lev_y)[0, 1]),
            "ci95": _boot_ci(idx, lambda k: np.corrcoef(lev[k], lev_y[k])[0, 1]),
            "n_coins": len(dd_),
        }

    def mean_ci(v: npt.ArrayLike) -> dict[str, Any]:
        v = np.asarray(v, dtype=float)
        return {
            "mean": float(np.nanmean(v)),
            "ci95": _boot_ci(v, np.nanmean),
            "n_coins": int(np.isfinite(v).sum()),
        }

    def column_set(m: str) -> dict[str, dict[str, Any]]:
        return {
            "linear_pcorr": mean_ci(d[f"pcorr_{m}"]),
            "loglinear_pcorr": mean_ci(d[f"logpcorr_{m}"]),
            "restarted_pcorr": mean_ci(dr[f"reset_pcorr_{m}"]),
            "cross_coin_split": cross(d, "", m),
            "cross_coin_not_split": cross(dn, "ns_", m),
        }

    res: dict[str, Any] = {
        "n_symbols": len(d),
        "n_symbols_restarted": len(dr),
        "n_symbols_not_split": len(dn),
        "loglinear_rows_dropped_nonpositive": n_log_dropped,
        "loglinear_rows": n_log_rows,
        "time_of_day": column_set("plc_y_tod"),
        "day": column_set("plc_y_day"),
    }
    # ---- checks
    V = json.loads(RESULT.read_text())
    EQ = V["equal_volume_buckets"]
    NS, LOGP, GAP = (
        V["cross_coin_not_split"],
        V["log_and_restarted"]["log_pcorr"],
        V["log_and_restarted"]["gap_reset"],
    )
    v3 = pd.read_csv(Path(OUT) / "vpin_equal_buckets_by_coin.csv").set_index("symbol")
    day = res["day"]
    check: dict[str, Any] = {
        "day_linear_pcorr": [day["linear_pcorr"]["mean"], EQ["plc_y_day"]["pcorr"]],
        "day_cross_split": [
            day["cross_coin_split"]["corr"],
            EQ["plc_y_day"]["cross_symbol_level_corr"],
        ],
        "day_cross_split_ci95": [
            day["cross_coin_split"]["ci95"],
            EQ["plc_y_day"]["cross_symbol_level_corr_ci95"],
        ],
        "day_cross_not_split": [
            day["cross_coin_not_split"]["corr"],
            NS["plc_y_day"]["cross_symbol_level_corr"],
        ],
        "day_cross_not_split_ci95": [
            day["cross_coin_not_split"]["ci95"],
            NS["plc_y_day"]["cross_symbol_level_corr_ci95"],
        ],
        "n_symbols": [
            res["n_symbols"],
            EQ["n_symbols"],
            res["n_symbols_restarted"],
            GAP["n_symbols"],
            res["n_symbols_not_split"],
            NS["n_symbols"],
        ],
        "same_coins_as_equal_buckets_file": bool(set(d.index) == set(v3.index)),
        "slot_not_on_5min_grid": slot_bad,
    }
    pc = {
        m: float(np.max(np.abs(d[f"pcorr_{m}"] - v3.loc[d.index, f"pcorr_{m}"])))
        for m in [*CHECK_KEYS, "plc_y_day"]
    }
    check["max_abs_per_coin_linear_pcorr_vs_equal_buckets"] = pc
    check["check_keys_abs_diff"] = {
        m: {
            "linear": abs(float(d[f"pcorr_{m}"].mean()) - EQ[m]["pcorr"]),
            "loglinear": abs(float(d[f"logpcorr_{m}"].mean()) - LOGP[m]["mean"]),
            "restarted": abs(float(dr[f"reset_pcorr_{m}"].mean()) - GAP[m]["pcorr"]),
            "cross_split": abs(cross(d, "", m)["corr"] - EQ[m]["cross_symbol_level_corr"]),
            "cross_not_split": abs(cross(dn, "ns_", m)["corr"] - NS[m]["cross_symbol_level_corr"]),
        }
        for m in CHECK_KEYS
    }

    def close(a: Any, b: Any) -> bool:
        return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=TOL))

    check["passed"] = bool(
        close(*check["day_linear_pcorr"])
        and close(*check["day_cross_split"])
        and close(*check["day_cross_split_ci95"])
        and close(*check["day_cross_not_split"])
        and close(*check["day_cross_not_split_ci95"])
        and len(set(check["n_symbols"])) == 1
        and check["same_coins_as_equal_buckets_file"]
        and slot_bad == 0
        and max(pc.values()) <= TOL
        and max(v for x in check["check_keys_abs_diff"].values() for v in x.values()) <= TOL
    )
    log("placebos check", json.dumps(clean(check)))
    log(
        "placebos",
        {
            pl: {c: (round(v.get("mean", v.get("corr")), 4)) for c, v in res[pl].items()}
            for pl in ("time_of_day", "day")
        },
    )
    return res, check


# -------------------------------------------------------------------- concentration and duration


def window_duration_days(
    index: pd.DatetimeIndex,
    volume: NDArray[np.float64],
    bucket_size: NDArray[np.float64],
    k: npt.ArrayLike,
    n: int = ds.VPIN_BUCKETS,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Calendar duration (days) of the n-bucket window ending with bucket k of
    downstream.equal_buckets: from the start of bucket k-n+1 (unit position k-n+1 of the cumulative
    bucket units) to the end of bucket k (position k+1). A position inside a 5-minute bar is placed
    by linear interpolation of the bar's five minutes in proportion to the bar's volume, as the
    pieces of equal_buckets. Also flags windows that contain a gap of more than one day between
    consecutive bars (days outside the universe)."""
    u = np.asarray(volume, dtype=float) / np.asarray(bucket_size, dtype=float)
    C = np.cumsum(u)
    # asi8 is missing from pandas-stubs
    t = index.asi8.astype(float)  # type: ignore[attr-defined]

    def at(q: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
        i = np.minimum(np.searchsorted(C, q, side="left"), len(C) - 1)
        prev = np.where(i > 0, C[np.maximum(i - 1, 0)], 0.0)
        return t[i] + np.clip((q - prev) / u[i], 0.0, 1.0) * BAR_NS, i

    k = np.asarray(k, dtype=float)
    ts, i0 = at(k - n + 1)
    te, i1 = at(k + 1)
    # asi8 is missing from pandas-stubs
    gaps = np.r_[0, np.cumsum(np.diff(index.asi8) > DAY_NS)]  # type: ignore[attr-defined]
    return (te - ts) / DAY_NS, (gaps[i1] - gaps[i0]) > 0


def concentration_duration() -> tuple[dict[str, Any], dict[str, Any]]:
    g = _vpin_rows()
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for k_, (s, x) in enumerate(vpin_rows(g)):
        sh = {m: x[m].to_numpy() for m in ("y", "M4_bvc_t")}
        vol, bsz = x["volume"].to_numpy(), x["bucket"].to_numpy()
        roll, _b = ds.vpin_equal(vol, sh, bsz)
        if len(roll) < 100:
            continue
        dur, span = window_duration_days(
            cast(pd.DatetimeIndex, x.index), vol, bsz, roll.index.to_numpy()
        )
        lrv = -np.log(dur)
        r: dict[str, Any] = {
            "symbol": s,
            "n_windows": len(roll),
            "median_duration_days": float(np.median(dur)),
            "share_windows_spanning_gap": float(span.mean()),
        }
        r.update(vpin_stats(roll, ["M4_bvc_t"]))
        for name, col in (("C", "vc"), ("vpin_true", "y"), ("vpin_M4_bvc_t", "M4_bvc_t")):
            r[f"corr_{name}_lrv"] = float(np.corrcoef(roll[col].to_numpy(), lrv)[0, 1])
        rows.append(r)
        if k_ % 20 == 0:
            log("concentration_duration", k_, s, f"{time.time() - t0:.0f}s")
    d = pd.DataFrame(rows).set_index("symbol")
    res: dict[str, Any] = {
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
        res[f"within_coin_corr_{name}_vs_minus_log_duration"] = {
            "mean": float(np.nanmean(v)),
            "ci95": _boot_ci(v, np.nanmean),
        }
    EQ = json.loads(RESULT.read_text())["equal_volume_buckets"]
    check: dict[str, Any] = {
        "n_symbols": [res["n_symbols"], EQ["n_symbols"]],
        "corr_vc_true_mean": [float(d["corr_vc_true"].mean()), EQ["corr_vc_true_mean"]],
        "corr_vc_M4_bvc_t_mean": [float(d["corr_vc_M4_bvc_t"].mean()), EQ["M4_bvc_t"]["corr_vc"]],
        "true_level_mean": [float(d["level_y"].mean()), EQ["true_level_mean"]],
        "min_coin_median_duration_days": float(np.nanmin(d["median_duration_days"])),
    }
    check["passed"] = bool(
        check["n_symbols"][0] == check["n_symbols"][1]
        and all(
            abs(a - b) <= TOL
            for a, b in (
                check["corr_vc_true_mean"],
                check["corr_vc_M4_bvc_t_mean"],
                check["true_level_mean"],
            )
        )
    )
    log("concentration_duration check", json.dumps(clean(check)))
    log("concentration_duration", {k: v for k, v in res.items() if k.startswith("within")})
    return res, check


# ----------------------------------------------------------------------------- placebo draws


def mean_ci(v: npt.ArrayLike) -> dict[str, Any]:
    """Coin mean and common._boot_ci interval (1,000 coin resamples, seed 0), as
    placebos."""
    v = np.asarray(v, dtype=float)
    return {
        "mean": float(np.nanmean(v)),
        "ci95": _boot_ci(v, np.nanmean),
        "n_coins": int(np.isfinite(v).sum()),
    }


def cross_ci(lev: npt.ArrayLike, lev_y: npt.ArrayLike) -> dict[str, Any]:
    """Correlation across coins of mean VPIN levels with its coin-bootstrap interval
    (equal_volume_buckets, placebos)."""
    lev, lev_y = np.asarray(lev, dtype=float), np.asarray(lev_y, dtype=float)
    idx = np.arange(len(lev))
    return {
        "corr": float(np.corrcoef(lev, lev_y)[0, 1]),
        "ci95": _boot_ci(idx, lambda k: np.corrcoef(lev[k], lev_y[k])[0, 1]),
        "n_coins": len(lev),
    }


def pcorr_given(a: npt.ArrayLike, b: npt.ArrayLike, c: npt.ArrayLike) -> float:
    """Partial correlation of a and b given c: both residualized on c by np.polyfit of degree 1
    within coin, as the partial correlation of Table vpin (common.vpin_stats)."""
    a, b, c = (np.asarray(v, dtype=float) for v in (a, b, c))
    ra = a - np.polyval(np.polyfit(c, a, 1), c)
    rb = b - np.polyval(np.polyfit(c, b, 1), c)
    return float(np.corrcoef(ra, rb)[0, 1])


def _gen(state: Mapping[str, Any]) -> np.random.Generator:
    g = np.random.Generator(np.random.PCG64())
    g.bit_generator.state = state
    return g


def _draw_states(
    args: tuple[int, list[tuple[int, int, NDArray[np.intp]]]],
) -> tuple[int, list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Draw b: state of its generator(s) at the start of every coin (and after the last), found by
    consuming the same random numbers as the placebo construction (permutations of the same lengths,
    same order). Draw 0 is the stored construction: one default_rng(0) for plc_y, plc_M9, plc_M4 and
    the day permutation, a separate default_rng(0) for the time-of-day placebo
    (placebos). Draws b >= 1: one default_rng(b) for all five, in the order plc_y,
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
    """tod_shuffle with the slot positions computed once per coin (slots 0..287 in order, one
    rng.permutation per non-empty slot); identical output, checked against tod_shuffle for draw
    0."""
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
    """Draw 0 by the literal code of equal_bucket_vpin (day permutation through a dict) and
    tod_shuffle, for the check that the vectorised construction gives identical series."""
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
    ref["plc_y_tod"] = tod_shuffle(sh["y"], pd.DatetimeIndex(a["index"]), _gen(st_tod))
    return ref


def _draws_coin(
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
    """All draws of one coin: per draw and placebo the raw and partial correlation
    (common.vpin_stats), the log-linear and the restarted partial correlation (log_and_restarted),
    the mean VPIN level with split bars (equal_volume_buckets) and without (downstream.vpin_detail,
    cross_coin_not_split); in draw 0 also the estimators (checks and paired differences)."""
    s, a, n_draws, st_main, st_main_next, st_tod0, st_tod0_next = task
    y, vol, bsz, dates = a["y"], a["volume"], a["bucket"], a["date"]
    ud = np.unique(dates)
    codes = np.searchsorted(ud, dates)
    slot_pos = [np.flatnonzero(a["slot"] == q) for q in range(TOD_SLOTS)]
    dd = pd.to_datetime(pd.Series(dates)).diff().dt.days.fillna(0).to_numpy()  # restarted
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
        st = vpin_stats(roll, keys)  # linear (equal_volume_buckets)
        for b in draws:
            for j, q in enumerate(PLACEBOS):
                for k in ("corr", "pcorr", "corr_vc", "level"):
                    out[k][b, j] = st[f"{k}_{q}#{b}"]
        for b in draws:  # log-linear (log_and_restarted)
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
        parts: list[pd.DataFrame] = []  # restarted (log_and_restarted)
        for w in seg_masks:
            rr, _bb = ds.vpin_equal(vol[w], {q: v[w] for q, v in sh.items()}, bsz[w])
            if len(rr):
                parts.append(rr)
        sr: dict[str, Any] | None = None
        if parts:
            rr = pd.concat(parts, ignore_index=True)
            if len(rr) >= 100:
                sr = vpin_stats(rr, keys, prefix="reset_")
                for b in draws:
                    for j, q in enumerate(PLACEBOS):
                        out["reset_corr"][b, j] = sr[f"reset_corr_{q}#{b}"]
                        out["reset_pcorr"][b, j] = sr[f"reset_pcorr_{q}#{b}"]
        roll2, _b2 = ds.vpin_detail(vol, sh, bsz)  # bars not split (cross_coin_not_split)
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


def _draws_collect() -> tuple[list[tuple[str, dict[str, NDArray[Any]]]], int]:
    # index: open_time
    g = load("5min", ["date", "symbol", "y", "volume", "set", "bucket", *EST_ALL])
    g = g[g["set"] == "main"]
    coins: list[tuple[str, dict[str, NDArray[Any]]]] = []
    slot_bad = 0
    for s, x in vpin_rows(g):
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


def placebo_draws(n_draws: int = N_DRAWS) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.time()
    coins, slot_bad = _draws_collect()
    lens = [
        (
            len(a["y"]),
            len(np.unique(a["date"])),
            np.bincount(a["slot"], minlength=TOD_SLOTS),
        )
        for _s, a in coins
    ]
    log(
        "placebo_draws coins yielded by common.vpin_rows",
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
            _draw_states, [(b, lens) for b in range(n_draws + 1)]
        ):
            states[b] = (main_, tod_)
        log("placebo_draws generator states recorded", f"{time.time() - t0:.0f}s")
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
        for r in pool.imap_unordered(_draws_coin, tasks):
            results[r["symbol"]] = r
            if len(results) % 20 == 0:
                log("placebo_draws coins done", len(results), f"{time.time() - t0:.0f}s")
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
    for m in DRAW_EST:
        for lab, pl in (("day", day_avg), ("time_of_day", tod_avg)):
            d = E[m]["pcorr"] - pl
            pdiff[f"{m}_minus_{lab}"] = {
                **mean_ci(d),
                "estimator_pcorr_mean": float(np.mean(E[m]["pcorr"])),
                "placebo_draw_averaged_pcorr_mean": float(np.mean(pl)),
            }
    pdiff["time_of_day_minus_day"] = mean_ci(tod_avg - day_avg)
    res["paired_differences_linear_pcorr"] = pdiff
    check = placebo_draws_check(
        sym, A, E, level_y, ns_level_y, reset_level_y, dn, dr, R, slot_bad, n_draws, per_draw
    )
    log(
        "placebo_draws check",
        json.dumps(
            clean(
                {
                    k: v
                    for k, v in check.items()
                    if k not in ("per_coin_max_abs_diff", "coin_mean_pairs")
                }
            )
        ),
    )
    log(
        "placebo_draws",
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
    return res, check


def placebo_draws_check(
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
    """Draw 0 must reproduce the stored placebos coin by coin (vpin_equal_buckets_by_coin.csv:
    equal_volume_buckets, split bars; vpin_time_buckets_by_coin.csv: time_buckets, bars not split)
    and the coin means / intervals of equal_volume_buckets, cross_coin_not_split,
    log_and_restarted, normal_whole_bar and placebos (time-of-day and day placebos, all five
    columns); tolerance 1e-12."""
    V = json.loads(RESULT.read_text())
    EQ = V["equal_volume_buckets"]
    NS, LOGP, GAP, NORMAL = (
        V["cross_coin_not_split"],
        V["log_and_restarted"]["log_pcorr"],
        V["log_and_restarted"]["gap_reset"],
        V["normal_whole_bar"],
    )
    PLC = V["placebos"]
    v3 = pd.read_csv(Path(OUT) / "vpin_equal_buckets_by_coin.csv").set_index("symbol")
    v2 = pd.read_csv(Path(OUT) / "vpin_time_buckets_by_coin.csv").set_index("symbol")
    check: dict[str, Any] = {
        "n_symbols": [
            len(sym),
            EQ["n_symbols"],
            len(v3),
            len(v2),
            PLC["n_symbols"],
            GAP["n_symbols"],
            int(dr.sum()),
            int(dn.sum()),
            PLC["n_symbols_restarted"],
            PLC["n_symbols_not_split"],
        ],
        "same_coins_as_equal_and_time_bucket_files": bool(
            set(sym) == set(v3.index) == set(v2.index)
        ),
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
            pc[f"{k}_{q}_vs_equal_buckets"] = float(
                np.max(np.abs(A[k][0, :, j] - s3[f"{k}_{q}"].to_numpy()))
            )
        pc[f"ns_level_{q}_vs_time_buckets"] = float(
            np.max(np.abs(A["ns_level"][0, :, j] - s2[f"level_{q}"].to_numpy()))
        )
    for m in VPIN_SET[1:]:
        for k in ("corr", "pcorr", "corr_vc", "level"):
            pc[f"{k}_{m}_vs_equal_buckets"] = float(
                np.max(np.abs(E[m][k] - s3[f"{k}_{m}"].to_numpy()))
            )
        pc[f"ns_level_{m}_vs_time_buckets"] = float(
            np.max(np.abs(E[m]["ns_level"] - s2[f"level_{m}"].to_numpy()))
        )
    pc["level_y_vs_equal_buckets"] = float(np.max(np.abs(level_y - s3["level_y"].to_numpy())))
    pc["ns_level_y_vs_time_buckets"] = float(np.max(np.abs(ns_level_y - s2["level_y"].to_numpy())))
    pc["corr_vc_true_vs_equal_buckets"] = float(
        np.max(np.abs(np.array([r["corr_vc_true"] for r in R]) - s3["corr_vc_true"].to_numpy()))
    )
    check["per_coin_max_abs_diff"] = pc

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
    for q in STORED4:  # equal_volume_buckets, cross_coin_not_split
        pairs[f"equal_volume_buckets_{q}_corr"] = [d0("raw_corr", q), EQ[q]["corr"]]
        pairs[f"equal_volume_buckets_{q}_corr_ci95"] = [d0_ci("raw_corr", q), EQ[q]["corr_ci95"]]
        pairs[f"equal_volume_buckets_{q}_pcorr"] = [d0("linear_pcorr", q), EQ[q]["pcorr"]]
        pairs[f"equal_volume_buckets_{q}_pcorr_ci95"] = [
            d0_ci("linear_pcorr", q),
            EQ[q]["pcorr_ci95"],
        ]
        pairs[f"equal_volume_buckets_{q}_cross"] = [
            d0("cross_coin_split", q),
            EQ[q]["cross_symbol_level_corr"],
        ]
        pairs[f"equal_volume_buckets_{q}_cross_ci95"] = [
            d0_ci("cross_coin_split", q),
            EQ[q]["cross_symbol_level_corr_ci95"],
        ]
        pairs[f"cross_coin_not_split_{q}_cross"] = [
            d0("cross_coin_not_split", q),
            NS[q]["cross_symbol_level_corr"],
        ]
        pairs[f"cross_coin_not_split_{q}_cross_ci95"] = [
            d0_ci("cross_coin_not_split", q),
            NS[q]["cross_symbol_level_corr_ci95"],
        ]
    for q in ("plc_y", "plc_M4"):  # log_and_restarted
        pairs[f"log_pcorr_{q}"] = [d0("loglinear_pcorr", q), LOGP[q]["mean"]]
        pairs[f"log_pcorr_{q}_ci95"] = [d0_ci("loglinear_pcorr", q), LOGP[q]["ci95"]]
        pairs[f"gap_reset_{q}_pcorr"] = [d0("restarted_pcorr", q), GAP[q]["pcorr"]]
        pairs[f"gap_reset_{q}_pcorr_ci95"] = [d0_ci("restarted_pcorr", q), GAP[q]["pcorr_ci95"]]
        pairs[f"gap_reset_{q}_corr"] = [
            float(np.nanmean(A["reset_corr"][0, dr, j_of[q]])),
            GAP[q]["corr"],
        ]
    d3cols = {
        "linear_pcorr": "linear_pcorr",
        "loglinear_pcorr": "loglinear_pcorr",
        "restarted_pcorr": "restarted_pcorr",
        "cross_coin_split": "cross_coin_split",
        "cross_coin_not_split": "cross_coin_not_split",
    }
    for q, key in (("plc_y_tod", "time_of_day"), ("plc_y_day", "day")):  # placebos
        for col, dk in d3cols.items():
            st = PLC[key][dk]
            pairs[f"placebos_{key}_{col}"] = [
                d0(col, q),
                st["mean"] if "mean" in st else st["corr"],
            ]
            pairs[f"placebos_{key}_{col}_ci95"] = [d0_ci(col, q), st["ci95"]]
    m3 = "M3_bvc_normal"  # normal_whole_bar
    pairs["normal_whole_bar_M3_pcorr"] = [float(np.mean(E[m3]["pcorr"])), NORMAL[m3]["pcorr"]]
    pairs["normal_whole_bar_M3_pcorr_ci95"] = [
        _boot_ci(E[m3]["pcorr"], np.nanmean),
        NORMAL[m3]["pcorr_ci95"],
    ]
    pairs["normal_whole_bar_M3_corr"] = [float(np.mean(E[m3]["corr"])), NORMAL[m3]["corr"]]
    pairs["normal_whole_bar_M3_cross"] = [
        cross_ci(E[m3]["level"], level_y)["corr"],
        NORMAL[m3]["cross_symbol_level_corr"],
    ]
    for m in VPIN_SET[1:]:
        pairs[f"equal_volume_buckets_{m}_pcorr"] = [float(np.mean(E[m]["pcorr"])), EQ[m]["pcorr"]]
    absdiff = {
        k: float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))
        for k, (a, b) in pairs.items()
    }
    check["coin_mean_pairs"] = pairs
    check["coin_mean_max_abs_diff"] = absdiff
    check["max_abs_diff_per_coin"] = float(max(pc.values()))
    check["max_abs_diff_coin_means"] = float(max(absdiff.values()))
    check["passed"] = bool(
        len(set(check["n_symbols"])) == 1
        and check["same_coins_as_equal_and_time_bucket_files"]
        and slot_bad == 0
        and check["generator_state_continuity_all_draws_coins"]
        and check["draw0_vectorised_equals_literal_code"]
        and check["max_abs_diff_per_coin"] <= TOL_DRAWS
        and check["max_abs_diff_coin_means"] <= TOL_DRAWS
    )
    return check


# ----------------------------------------------------------------------- placebo differences


def placebo_differences() -> dict[str, Any]:
    d3 = pd.read_csv(Path(OUT, "vpin_equal_buckets_by_coin.csv")).set_index("symbol")
    V = json.loads(RESULT.read_text())
    EQ, NORMAL = V["equal_volume_buckets"], V["normal_whole_bar"]
    check = {m: abs(d3[f"pcorr_{m}"].mean() - EQ[m]["pcorr"]) for m in [*DIFF_EST[1:], PLACEBO]}
    g = load("5min", ["date", "symbol", "y", "volume", "set", "bucket", "M3_bvc_normal"])
    g = g[g["set"] == "main"]
    rows = []
    for s, x in vpin_rows(g):
        sh = {m: x[m].to_numpy() for m in ("y", "M3_bvc_normal")}
        roll, _b = ds.vpin_equal(x["volume"].to_numpy(), sh, x["bucket"].to_numpy())
        if len(roll) < 100:
            continue
        rows.append({"symbol": s, **vpin_stats(roll, ["M3_bvc_normal"])})
    d20 = pd.DataFrame(rows).set_index("symbol")
    check["M3_bvc_normal"] = abs(
        d20["pcorr_M3_bvc_normal"].mean() - NORMAL["M3_bvc_normal"]["pcorr"]
    )
    if max(check.values()) > 1e-9 or set(d20.index) != set(d3.index):
        raise SystemExit(
            f"placebo_differences check failed: {check}, coins {len(d20)} vs {len(d3)}"
        )
    d = d3.join(d20[["pcorr_M3_bvc_normal"]])
    out: dict[str, Any] = {
        "n_symbols": len(d),
        "placebo": PLACEBO,
        "placebo_pcorr_mean": float(d[f"pcorr_{PLACEBO}"].mean()),
        "check_max_abs_diff": float(max(check.values())),
        "diff": {},
    }
    for m in DIFF_EST:
        diff = (d[f"pcorr_{m}"] - d[f"pcorr_{PLACEBO}"]).to_numpy()
        out["diff"][m] = {
            "mean": float(np.nanmean(diff)),
            "ci95": _boot_ci(diff, np.nanmean),
            "share_positive": float((diff > 0).mean()),
        }
    return out


# ---------------------------------------------------------------------------- gap windows


def gap_windows() -> tuple[dict[str, Any], dict[str, Any]]:
    g = _vpin_rows()
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for k_, (s, x) in enumerate(vpin_rows(g)):
        sh = {m: x[m].to_numpy() for m in ("y", "M4_bvc_t")}
        vol, bsz = x["volume"].to_numpy(), x["bucket"].to_numpy()
        roll, _b = ds.vpin_equal(vol, sh, bsz)
        if len(roll) < 100:
            continue
        dur, span = window_duration_days(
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
        r.update(vpin_stats(roll, ["M4_bvc_t"]))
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
            log("gap_windows", k_, s, f"{time.time() - t0:.0f}s")
    d = pd.DataFrame(rows).set_index("symbol")
    # ---- concentration_duration, recomputed (checks)
    cd: dict[str, Any] = {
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
        cd[f"within_coin_corr_{name}_vs_minus_log_duration"] = {
            "mean": float(np.nanmean(v)),
            "ci95": _boot_ci(v, np.nanmean),
        }
    CD = json.loads(RESULT.read_text())["concentration_duration"]
    CDC = json.loads(RESULT.read_text())["checks"]["concentration_duration"]
    pairs = {
        k: [cd[k], CD[k]]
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
        pairs[k] = [cd[k]["mean"], CD[k]["mean"]]
        pairs[k + "_ci95"] = [cd[k]["ci95"], CD[k]["ci95"]]
    pairs["corr_vc_true_mean"] = [float(d["corr_vc_true"].mean()), CDC["corr_vc_true_mean"][1]]
    pairs["corr_vc_M4_bvc_t_mean"] = [
        float(d["corr_vc_M4_bvc_t"].mean()),
        CDC["corr_vc_M4_bvc_t_mean"][1],
    ]
    pairs["true_level_mean"] = [float(d["level_y"].mean()), CDC["true_level_mean"][1]]
    pairs["min_coin_median_duration_days"] = [
        float(np.nanmin(d["median_duration_days"])),
        CDC["min_coin_median_duration_days"],
    ]
    absdiff = {
        k: float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))
        for k, (a, b) in pairs.items()
    }
    check: dict[str, Any] = {
        "concentration_duration_pairs": pairs,
        "concentration_duration_abs_diff": absdiff,
        "max_abs_diff": float(max(absdiff.values())),
        "bitwise_identical": bool(
            all(
                np.array_equal(np.asarray(a, float), np.asarray(b, float))
                for a, b in pairs.values()
            )
        ),
    }
    check["passed"] = bool(check["max_abs_diff"] <= TOL_GAP)
    log(
        "gap_windows check",
        json.dumps(clean({k: v for k, v in check.items() if k != "concentration_duration_pairs"})),
    )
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
        "gap_windows",
        {
            w: {k: round(v["mean"], 4) for k, v in res[w].items()}
            for w in ("with_gap_windows", "without_gap_windows")
        },
    )
    return res, check


CHOICES = {
    "common": {
        "data": (
            "the stored predictions runs/orderflow/pred2_5min, the local USD-M one-minute klines "
            "(one_minute_bars) and the per-coin files vpin_time_buckets_by_coin.csv and "
            "vpin_equal_buckets_by_coin.csv written by the first two parts; nothing after "
            "2026-08-31; nothing downloaded or trained."
        ),
        "checks": (
            "placebos, placebo_draws, concentration_duration and gap_windows stop if their check "
            "fails, placebo_differences if its differences exceed 1e-9; tolerances: 1e-9 for "
            "quantities recomputed by identical code from the same inputs (placebos, "
            "concentration_duration, placebo_differences), 1e-12 for placebo_draws and gap_windows "
            "(identical code on identical inputs)."
        ),
    },
    "placebos": {
        "construction": (
            "as vpin.equal_volume_buckets: 5-minute pred2 main rows, coins with >= 30 days and >= "
            "2,000 bars with a bucket size (common.vpin_rows), buckets = stored pred2 bucket "
            "column (previous-30-row mean daily volume / 50), bars split across buckets "
            "(downstream.vpin_equal), 50-bucket windows, coins with >= 100 windows: 154 coins."
        ),
        "day_placebo": (
            "the existing plc_y_day, rebuilt with the same np.random.default_rng(0) stream "
            "consumed per coin in the order plc_y, plc_M9, plc_M4, day permutation (as "
            "vpin.time_buckets, vpin.equal_volume_buckets and vpin.log_and_restarted), so it "
            "equals the stored placebo coin by coin."
        ),
        "time_of_day_placebo": (
            "a separate np.random.default_rng(0) (so the existing streams are unchanged), consumed "
            "in coin order (sorted symbols, as groupby) and within a coin for slots 0..287 in "
            "order, one rng.permutation(n_slot) per slot; slot = hour * 12 + minute // 5 of the "
            "bar open time (UTC); bars = the coin's evaluated bars after the bucket filter; y "
            "permuted among the bars of the slot on different days; volumes and bucket sizes "
            "unchanged."
        ),
        "columns": (
            "linear = common.vpin_stats partial correlation (Table vpin, "
            "vpin.equal_volume_buckets); log-linear = vpin.log_and_restarted (log VPIN "
            "residualized on log concentration; rows with any non-positive series dropped, filter "
            "over y, vc and every series computed here; rows dropped reported); restarted = "
            "vpin.log_and_restarted (segments at date gaps > 1 day, segments < 200 bars dropped, "
            ">= 100 windows); split cross-coin = correlation across coins of mean VPIN levels "
            "(vpin.equal_volume_buckets); not split = downstream.vpin_detail (a bar joins the open "
            "bucket, as vpin.time_buckets, coins with >= 100 windows) and the cross-coin "
            "correlation of vpin.cross_coin_not_split."
        ),
        "intervals": (
            "common._boot_ci (1,000 coin resamples, default_rng(0) per call) for every column; "
            "Table vpinrob prints intervals only for the cross-coin columns, the "
            "partial-correlation intervals are those of vpin.equal_volume_buckets and "
            "vpin.log_and_restarted in the json."
        ),
        "check_extra": (
            "besides the day-placebo check (day placebo 0.042; 0.24; 0.37), the "
            "vpin.log_and_restarted series are recomputed in the same loop and must reproduce "
            "vpin.equal_volume_buckets, vpin.log_and_restarted and vpin.cross_coin_not_split."
        ),
    },
    "placebo_draws": {
        "construction": (
            "vpin.placebos / vpin.equal_volume_buckets: pred2_5min main rows, common.vpin_rows (>= "
            "30 days, >= 2,000 bars with a positive bucket size), stored bucket column, split "
            "equal-volume buckets (downstream.vpin_equal), 50-bucket windows, coins with >= 100 "
            "windows (154). Columns: raw within-coin correlation and linear partial correlation "
            "(common.vpin_stats, Table vpin), log-linear partial correlation "
            "(vpin.log_and_restarted), restarted partial correlation (vpin.log_and_restarted: "
            "segments at date gaps > 1 day, segments < 200 bars dropped, >= 100 windows), "
            "cross-coin correlation of mean VPIN levels with split bars "
            "(vpin.equal_volume_buckets) and with bars not split (downstream.vpin_detail, "
            "vpin.cross_coin_not_split)."
        ),
        "columns_not_computed": (
            "Table vpin also prints corr_vc and bias; the draws are computed for the columns raw, "
            "linear, log-linear, restarted, cross-coin split / not split, so corr_vc and bias are "
            "not reported for the draws (corr_vc of draw 0 is used in the checks only)."
        ),
        "random_numbers": (
            "draw b = 1..100: one np.random.default_rng(b), consumed in coin order (sorted "
            "symbols, as groupby), within a coin plc_y, plc_M9, plc_M4 (rng.permutation of the "
            "series), the day permutation (rng.permutation of the sorted unique dates), then the "
            "time-of-day placebo (slots 0..287, one rng.permutation per non-empty slot). Coins "
            "yielded by common.vpin_rows consume numbers even if they had < 100 windows (none "
            "had). Draw 0 = the stored construction: default_rng(0) for the first four placebos "
            "and a separate default_rng(0) for the time-of-day placebo (vpin.placebos)."
        ),
        "parallelism": (
            "multiprocessing (spawn) pool over coins. A first pass per draw (also on the pool, "
            "over draws) consumes the same random numbers (permutations of the same lengths in the "
            "same order) and records each generator state at the start of every coin; each coin "
            "task restores the state, builds the placebos and checks that its generator ends at "
            "the recorded state of the next coin (check: "
            "generator_state_continuity_all_draws_coins). Within a coin, 21 draws (105 placebo "
            "series) go into one downstream.vpin_equal / vpin_detail call; every series is "
            "computed independently in those functions."
        ),
        "vectorisation": (
            "the day permutation uses np.searchsorted codes instead of the dict of "
            "vpin.equal_volume_buckets, and the time-of-day shuffle precomputes the slot "
            "positions; for draw 0 both are checked to give arrays identical to the literal "
            "vpin.equal_volume_buckets / vpin.tod_shuffle code for every coin."
        ),
        "loglinear_filter": (
            "as vpin.log_and_restarted / vpin.placebos, windows with a non-positive value in any "
            "series computed together are dropped; here the series of one draw (y, the "
            "concentration index and the five placebos of that draw; the draw-0 estimators have no "
            "non-positive values). Non-positive values occur only for the bar-shuffled whole-bar "
            "t0.25 placebo (plc_M4): a 50-bucket VPIN of exactly 0 when the 50 buckets are filled "
            "by one or a few very large bars (a single bar spans up to 102 buckets) that received "
            "a shuffled share of exactly 0.5 (zero-return bars). Counts: 1,502 of 128,525,227 "
            "window-draw rows, in 68 coin-draws of 7 coins, none in draw 0 (so "
            "vpin.log_and_restarted and vpin.placebos are reproduced exactly); in those draws the "
            "windows are dropped for all five placebos of the draw (see loglinear_* counts in the "
            "results)."
        ),
        "distribution_over_draws": (
            "(a) per draw the coin mean (np.nanmean over coins; restarted over the coins with a "
            "restarted value) or the cross-coin correlation; mean and np.percentile 2.5 / 97.5 "
            "(linear interpolation) over draws 1..100; draw 0 is not among the 100; the 101 "
            "per-draw values are stored (per_draw_coin_mean, draw 0 first). Percentile rank of "
            "draw 0 = 100 x (draws below + 0.5 x draws equal) / 100; the numbers of draws below "
            "and above are also given."
        ),
        "draw_averaged": (
            "(b) per coin the mean over draws 1..100 of the per-coin statistic (for the cross-coin "
            "columns: of the mean VPIN level), then coin mean and common._boot_ci (1,000 coin "
            "resamples, seed 0), or cross-coin correlation with the true mean level and its coin "
            "bootstrap interval."
        ),
        "paired_differences": (
            "(c) per coin: linear partial correlation of the estimator (draw-independent, the "
            "vpin.equal_volume_buckets / vpin.normal_whole_bar per-coin values) minus the "
            "draw-averaged (1..100) day or time-of-day placebo; and time-of-day minus day (both "
            "draw-averaged); coin mean and common._boot_ci."
        ),
    },
    "concentration_duration": {
        "construction": (
            "the vpin.placebos construction (split equal-volume buckets, 50-bucket windows, the "
            "same 154 coins); C-bar = 50-bucket mean of the bucket concentration index "
            "(downstream.equal_buckets vc)."
        ),
        "duration": (
            "calendar time from the start of the window's first bucket to the end of its last "
            "bucket; a bucket boundary inside a 5-minute bar is placed by linear interpolation of "
            "the bar's five minutes in proportion to its volume (the pieces of equal_buckets); "
            "relative volume = -log(duration in days). Windows that contain days on which the coin "
            "was outside the universe count those days (calendar time); their share is reported."
        ),
        "correlations": (
            "Pearson correlation over all overlapping windows within coin (as Table vpin) of -log "
            "duration with C-bar, with true VPIN and with uncalibrated whole-bar t0.25 VPIN; mean "
            "across coins and common._boot_ci interval (1,000, seed 0)."
        ),
    },
    "gap_windows": {
        "construction": (
            "vpin.concentration_duration unchanged (vpin.window_duration_days); gap windows = the "
            "windows flagged there (a gap of more than one day between consecutive bars inside the "
            "window, the share_windows_spanning_gap rule)."
        ),
        "without_gap": (
            "within-coin Pearson correlations over the windows that do not span a gap; coins kept "
            "if at least 100 such windows remain (the >= 100-window rule of Table vpin); coin mean "
            "and common._boot_ci (1,000, seed 0)."
        ),
        "partial": (
            "whole-bar t0.25 VPIN and -log(duration) each residualized on the concentration index "
            "within coin (np.polyfit degree 1, as the partial correlation of Table vpin), Pearson "
            "correlation of the residuals; with all windows and without the gap windows."
        ),
    },
}
PARTS: dict[str, Callable[[], PartResult]] = {
    "time_buckets": time_buckets,
    "equal_volume_buckets": equal_volume_buckets,
    "normal_whole_bar": normal_whole_bar,
    "one_minute_bars": one_minute_bars,
    "cross_coin_not_split": cross_coin_not_split,
    "log_and_restarted": log_and_restarted,
    "placebos": placebos,
    "placebo_draws": placebo_draws,
    "placebo_differences": placebo_differences,
    "concentration_duration": concentration_duration,
    "gap_windows": gap_windows,
}


def main(parts: list[str]) -> None:
    run_parts(
        "vpin",
        PARTS,
        parts,
        CHOICES,
        cleaned=("placebos", "placebo_draws", "concentration_duration", "gap_windows"),
    )


if __name__ == "__main__":
    main(sys.argv[1:] or list(PARTS))
