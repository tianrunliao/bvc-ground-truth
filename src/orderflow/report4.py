"""Analyses for the second referee round on the revised FRL draft (ideas/06, 2026-12-02).
Specifications A9-A15 were written before any computation in
[internal review document, not included] (20:10:02Z).
Specification A16 (spot taker comparison) was added to the same file after the decision to
download Binance spot minute klines (20:36:37Z), before the download and any computation.
Reads existing predictions (runs/orderflow/pred2_*), the local USD-M minute parquet files, the
local spot minute CSV files and (A16) the spot minute parquet files from
experiments/spot_minute_data.py; trains nothing, downloads nothing, uses no data after 2026-08-31.
Specifications A18-A21 (third referee round: ELO bucket VPIN on spot, accuracy on spot, a normal
whole-bar row for Table 2, previous-day universe) were written before any computation in
[internal review document, not included] (22:14:54Z).
Writes runs/orderflow/report4.json.
Usage: python3 -m orderflow.report4 [A9 A10 ... A16 A18 A19 A20 A21]"""

from __future__ import annotations

import glob
import json
import os
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal, cast, overload

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats as sps

from orderflow import bars as ob
from orderflow import downstream as ds
from orderflow.report2 import MIN_DAYS, VPIN_SET
from orderflow.report3 import EASLEY_COINS, EASLEY_END, _boot_ci, load
from orderflow.run import OUT

# Repository root. Kept as os.path, as orderflow.bars.ROOT: abspath (unlike Path.resolve) leaves
# symlinks in the path unresolved.
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # noqa: PTH100, PTH120
SPOT_DIR = str(Path(REPO) / "data" / "spot")
# Spot CSV timestamps are UTC: at zero shift every close matches the archive spot klines (checked
# 2026-12-02 for BTC, March 2021); the first row 2020-12-31 16:00 is midnight UTC+8. The first A9
# run (20:14Z) wrongly added 8 hours; corrected and rerun.
SPOT_UTC_SHIFT = pd.Timedelta(0)
# A16: archive spot klines with taker volume (str, as ob.load_minutes takes pq_dir: str)
SPOT_PQ_DIR = str(Path(REPO) / "data" / "minute_spot" / "parquet")
EASLEY_TABLE1_AMIHUD_50 = {
    "BTCUSDT": 4.28419e-10,
    "ETHUSDT": 1.19623e-09,
    "XRPUSDT": 8.80316e-09,
    "SOLUSDT": 3.17524e-08,
    "ADAUSDT": 3.04002e-08,
}  # their Table 1, 50 bars
EASLEY_TABLE1_VPIN = {
    "BTCUSDT": (0.469240, 0.459877),
    "ETHUSDT": (0.470528, 0.461890),
    "XRPUSDT": (0.465488, 0.456566),
    "SOLUSDT": (0.469121, 0.462115),
    "ADAUSDT": (0.464679, 0.458025),
}  # (W=50, W=100)
MECH_SET = ["y", "M4_bvc_t", "M5_bvc_cal", "M10_bvc1m", "M12_bvc1m_cal", "M15_gbm_bvc1m"]


# ------------------------------------------------- A9: Easley-style one-minute VPIN, second version
def _archive_minutes(c: str, pq_dir: str, start: str | None = None) -> pd.DataFrame:
    # glob.glob kept: unlike Path.glob it skips dotfiles (e.g. macOS "._*.parquet" metadata files)
    files = sorted(glob.glob(os.path.join(pq_dir, c, "*.parquet")))  # noqa: PTH118, PTH207
    m = pd.concat(
        [
            pd.read_parquet(
                f, columns=["open_time", "close", "volume", "taker_buy_volume", "count"]
            )
            for f in files
        ]
    )
    m = m.drop_duplicates("open_time").set_index("open_time").sort_index()
    if cast(pd.DatetimeIndex, m.index).tz is not None:
        m.index = cast(pd.DatetimeIndex, m.index).tz_localize(None)
    m = m.loc[start:EASLEY_END].astype(float)
    return m[m["volume"] > 0]


def _perp(c: str) -> pd.DataFrame:
    return _archive_minutes(c, ob.PQ_DIR)


def _spot(c: str) -> pd.DataFrame:
    s = pd.read_csv(Path(SPOT_DIR) / f"{c}.csv", parse_dates=["timestamp"])
    s["timestamp"] = s["timestamp"] + SPOT_UTC_SHIFT
    s = s.set_index("timestamp").sort_index()
    s = s[~s.index.duplicated()].loc["2021-01-01":EASLEY_END].astype(float)
    return s[s["volume"] > 0]


def _amihud(m: pd.DataFrame) -> float:
    r = (m["close"].diff() / m["close"].shift(1)).abs()
    a = (r / (m["volume"] * m["close"])).replace([np.inf, -np.inf], np.nan)
    return float(a.mean())


@overload
def _easley_one(
    m: pd.DataFrame, W: int, sigma: str, with_true: bool, return_bar: Literal[False] = ...
) -> dict[str, Any]: ...
@overload
def _easley_one(
    m: pd.DataFrame, W: int, sigma: str, with_true: bool, return_bar: Literal[True]
) -> tuple[dict[str, Any], dict[str, pd.Series]]: ...
def _easley_one(
    m: pd.DataFrame, W: int, sigma: str, with_true: bool, return_bar: bool = False
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, pd.Series]]:
    dp = m["close"].diff()
    sig = (
        dp.rolling(W).std() if sigma == "win" else dp.rolling(1440, min_periods=720).std().shift(1)
    )
    z = dp / sig
    ok = z.notna() & np.isfinite(z)
    z = z[ok]
    v = m["volume"][ok]
    sh = {
        "normal": pd.Series(sps.norm.cdf(z), index=z.index),
        "t025": pd.Series(sps.t.cdf(z, 0.25), index=z.index),
    }
    if with_true:
        sh["true"] = (m["taker_buy_volume"][ok] / v).clip(0.0, 1.0)
    bar = {k: (2 * s - 1).abs().rolling(W).mean() for k, s in sh.items()}
    net = {k: ((2 * s - 1) * v).rolling(W).sum().abs() / v.rolling(W).sum() for k, s in sh.items()}
    common = bar["normal"].dropna().index
    nono = common[::W]
    r: dict[str, Any] = {"n_minutes": len(z), "start": str(z.index[0]), "end": str(z.index[-1])}
    for k in sh:
        r[f"level_{k}"] = float(bar[k].loc[common].mean())
        r[f"net_level_{k}"] = float(net[k].loc[nono].mean())
    if with_true:
        for k in ("normal", "t025"):
            r[f"corr_nonoverlap_{k}"] = float(
                np.corrcoef(bar[k].loc[nono], bar["true"].loc[nono])[0, 1]
            )
            d = {q: bar[q].loc[common].groupby(common.floor("D")).mean() for q in (k, "true")}
            r[f"corr_daily_{k}"] = float(d[k].corr(d["true"]))
            r[f"net_corr_nonoverlap_{k}"] = float(
                np.corrcoef(net[k].loc[nono], net["true"].loc[nono])[0, 1]
            )
        lc = np.log(m["count"][ok].clip(lower=1.0)).rolling(W).mean()
        for k in ("normal", "true"):
            r[f"corr_logcount_{k}"] = float(np.corrcoef(bar[k].loc[nono], lc.loc[nono])[0, 1])
    return (r, bar) if return_bar else r


def a9_easley2() -> dict[str, Any]:
    out = {}
    for c in EASLEY_COINS:
        p, s = _perp(c), _spot(c)
        o: dict[str, Any] = {
            "amihud_perp": _amihud(p),
            "amihud_spot": _amihud(s),
            "amihud_table1_50": EASLEY_TABLE1_AMIHUD_50[c],
            "vpin_table1": EASLEY_TABLE1_VPIN[c],
        }
        for W in (50, 100):
            o[f"perp_win_W{W}"] = _easley_one(p, W, "win", True)
            o[f"spot_win_W{W}"] = _easley_one(s, W, "win", False)
        o["perp_prev1440_W50"] = _easley_one(p, 50, "prev1440", True)
        o["spot_prev1440_W50"] = _easley_one(s, 50, "prev1440", False)
        out[c] = o
        print(
            "A9",
            c,
            {k: (round(v["level_normal"], 3) if isinstance(v, dict) else v) for k, v in o.items()},
            flush=True,
        )
    return out


# ------------------------------------------------- A16: spot taker comparison (archive spot klines)
def _spot_consistency(new: pd.DataFrame, c: str) -> dict[str, Any]:
    old = _spot(c)
    common = new.index.intersection(old.index)
    rc = (new.loc[common, "close"] / old.loc[common, "close"] - 1).abs()
    rv = (new.loc[common, "volume"] / old.loc[common, "volume"] - 1).abs()
    return {
        "common_minutes": len(common),
        "only_archive": len(new.index.difference(old.index)),
        "only_csv": len(old.index.difference(new.index)),
        "max_rel_diff_close": float(rc.max()),
        "max_rel_diff_volume": float(rv.max()),
        "share_identical": float(((rc < 1e-9) & (rv < 1e-9)).mean()),
    }


def a16_spot_taker() -> dict[str, Any]:
    out = {}
    for c in EASLEY_COINS:
        s, p = _archive_minutes(c, SPOT_PQ_DIR, "2021-01-01"), _perp(c)
        o: dict[str, Any] = {
            "consistency_with_csv": _spot_consistency(s, c),
            "minutes_taker_gt_volume": int((s["taker_buy_volume"] > s["volume"]).sum()),
            "amihud_spot_archive": _amihud(s),
            "amihud_table1_50": EASLEY_TABLE1_AMIHUD_50[c],
            "vpin_table1": EASLEY_TABLE1_VPIN[c],
        }
        o["spot_win_W50"], bar_s = _easley_one(s, 50, "win", True, return_bar=True)
        o["spot_win_W100"] = _easley_one(s, 100, "win", True)
        o["spot_prev1440_W50"] = _easley_one(s, 50, "prev1440", True)
        _, bar_p = _easley_one(p, 50, "win", True, return_bar=True)
        common = bar_s["true"].dropna().index.intersection(bar_p["true"].dropna().index)
        nono = common[::50]
        o["spot_vs_perp_true_win_W50"] = {
            "n_windows": len(nono),
            "mean_spot": float(bar_s["true"].loc[nono].mean()),
            "mean_perp": float(bar_p["true"].loc[nono].mean()),
            "corr": float(np.corrcoef(bar_s["true"].loc[nono], bar_p["true"].loc[nono])[0, 1]),
        }
        out[c] = o
        print(
            "A16",
            c,
            {
                k: (round(v["level_normal"], 3), round(v["level_true"], 3))
                for k, v in o.items()
                if isinstance(v, dict) and "level_true" in v
            },
            o["consistency_with_csv"],
            flush=True,
        )
    return out


# ------------------------------------------------- A10: cross-coin intervals, no-split VPIN
def a10_nosplit_cross() -> dict[str, Any]:
    d = pd.read_csv(Path(OUT) / "vpin2_by_symbol.csv").set_index("symbol")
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


# ------------------------------------------------- A11: dispersion by relative volume
def a11_volume_deciles(preds: dict[str, pd.DataFrame]) -> dict[str, Any]:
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


# ------------------------------------------------- A12: one-minute granularity, equal buckets
def _a1_rows(g5: pd.DataFrame) -> Iterator[tuple[str, pd.DataFrame]]:
    days = g5.groupby("symbol")["date"].nunique()
    for s, x in g5.groupby("symbol"):
        if days[s] < MIN_DAYS:
            continue
        x = x.sort_index()
        x = x[x["bucket"].notna() & (x["bucket"] > 0)]
        if len(x) < 2000:
            continue
        yield cast(str, s), x


def _stats(roll: pd.DataFrame, keys: Sequence[str], prefix: str = "") -> dict[str, float]:
    t, vc = roll["y"], roll["vc"]
    resid_t = t - np.polyval(np.polyfit(vc, t, 1), vc)
    r = {f"{prefix}corr_vc_true": float(t.corr(vc)), f"{prefix}level_y": float(t.mean())}
    for m in keys:
        e = roll[m]
        resid_e = e - np.polyval(np.polyfit(vc, e, 1), vc)
        r[f"{prefix}corr_{m}"] = float(t.corr(e))
        r[f"{prefix}pcorr_{m}"] = float(np.corrcoef(resid_t, resid_e)[0, 1])
        r[f"{prefix}corr_vc_{m}"] = float(e.corr(vc))
        r[f"{prefix}level_{m}"] = float(e.mean())
    return r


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


def a12_one_minute(g5: pd.DataFrame) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for s, x in _a1_rows(g5):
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
        r.update(_stats(roll, ["bvc_t", "bvc_n"]))
        rows.append(r)
        print("A12", s, round(r["corr_vc_bvc_t"], 3), round(r["pcorr_bvc_t"], 3), flush=True)
    d = pd.DataFrame(rows).set_index("symbol")
    d.to_csv(Path(OUT) / "vpin4_1min_by_symbol.csv")
    out = _summarise(d, ["bvc_t", "bvc_n"])
    out["min_minute_volume_share"] = float(d["minute_volume_share"].min())
    return out


# ------------------------------------------------- A13: per-coin calibration slopes
def a13_percoin(preds: dict[str, pd.DataFrame]) -> dict[str, Any]:
    out = {}
    for rule in ("5min", "1h"):
        g = preds[rule]
        g = g[(g["set"] == "main") & g["M10_bvc1m"].notna()]
        days = g.groupby("symbol")["date"].nunique()
        sl_list, r2_list = [], []
        for s, x in g.groupby("symbol"):
            if days[s] < MIN_DAYS:
                continue
            e, y = x["M10_bvc1m"].to_numpy(), x["y"].to_numpy()
            sl_list.append(np.cov(e, y)[0, 1] / np.var(e, ddof=1))
            r2_list.append(1 - np.mean((e - y) ** 2) / np.var(y))
        sl, r2 = np.array(sl_list), np.array(r2_list)
        out[rule] = {
            "n_symbols": len(sl),
            "slope_median": float(np.median(sl)),
            "slope_q25": float(np.quantile(sl, 0.25)),
            "slope_q75": float(np.quantile(sl, 0.75)),
            "share_slope_08_12": float(((sl >= 0.8) & (sl <= 1.2)).mean()),
            "share_r2_positive": float((r2 > 0).mean()),
            "r2_median": float(np.median(r2)),
        }
    return out


# ------------------------------------------------- A14, A15: log partial correlation, gap reset
def a14_a15(g5: pd.DataFrame) -> dict[str, Any]:
    rng = np.random.default_rng(0)  # same permutations as report3.a1_vpin_equal
    keys = [*MECH_SET[1:], "plc_y", "plc_M4"]
    rows: list[dict[str, Any]] = []
    for s, x in _a1_rows(g5):
        sh = {m: x[m].to_numpy() for m in VPIN_SET}
        sh["plc_y"] = rng.permutation(sh["y"])
        sh["plc_M9"] = rng.permutation(sh["M9_mamba"])
        sh["plc_M4"] = rng.permutation(sh["M4_bvc_t"])
        dates = x["date"].to_numpy()
        ud = np.unique(dates)
        perm = dict(zip(ud, rng.permutation(ud), strict=True))
        # keeps the RNG stream aligned with A1
        _ = np.argsort(np.array([perm[d] for d in dates]), kind="stable")
        sh = {k: sh[k] for k in ["y", *keys]}
        vol, bsz = x["volume"].to_numpy(), x["bucket"].to_numpy()
        roll, _b = ds.vpin_equal(vol, sh, bsz)
        if len(roll) < 100:
            continue
        r: dict[str, Any] = {"symbol": s}
        r.update(_stats(roll, keys))  # reproduces A1 (check)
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
                r.update(_stats(rr, keys, prefix="reset_"))
                r["n_segments"] = len(parts)
        rows.append(r)
    d = pd.DataFrame(rows).set_index("symbol")
    out: dict[str, Any] = {"A1_check": _summarise(d, keys)}
    out["A14_log_pcorr"] = {
        m: {
            "mean": float(d[f"logpcorr_{m}"].mean()),
            "ci95": _boot_ci(d[f"logpcorr_{m}"].to_numpy(), np.nanmean),
        }
        for m in keys
    }
    dr = d.dropna(subset=["reset_level_y"])
    out["A15_gap_reset"] = _summarise(dr, keys, prefix="reset_")
    out["A15_gap_reset"]["median_segments"] = float(dr["n_segments"].median())
    return out


# ------------------------------------------------- A18: ELO (2012) bucket VPIN on spot
def _bucket_end_index(volume: npt.ArrayLike, bucket_size: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """Position of the bar that completes each equal-volume bucket of downstream.equal_buckets."""
    C = np.cumsum(np.asarray(volume, dtype=float) / np.asarray(bucket_size, dtype=float))
    K = int(np.floor(C[-1] + 1e-12))
    return np.minimum(
        np.searchsorted(C, np.arange(1, K + 1, dtype=float) - 1e-12, side="left"), len(C) - 1
    )


def a18_spot_bucket_vpin() -> dict[str, Any]:
    out = {}
    for c in EASLEY_COINS:
        m = _archive_minutes(c, SPOT_PQ_DIR, "2021-01-01")
        dp = m["close"].diff()
        z_prev = dp / dp.rolling(1440, min_periods=720).std().shift(1)
        z_full = dp / dp.std()
        adv = m["volume"].resample("D").sum().rolling(30, min_periods=15).mean().shift(1)
        adv_m = pd.Series(
            adv.reindex(cast(pd.DatetimeIndex, m.index).floor("D")).to_numpy(), index=m.index
        )
        ok = np.isfinite(z_prev) & np.isfinite(z_full) & np.isfinite(adv_m) & (adv_m > 0)
        mm, zp, zf, a = m[ok], z_prev[ok].to_numpy(), z_full[ok].to_numpy(), adv_m[ok].to_numpy()
        vol = mm["volume"].to_numpy()
        sh = {
            "y": (mm["taker_buy_volume"] / mm["volume"]).clip(0.0, 1.0).to_numpy(),
            "normal_prev1440": sps.norm.cdf(zp),
            "normal_full": sps.norm.cdf(zf),
            "t025_prev1440": sps.t.cdf(zp, 0.25),
        }
        size = a / ds.VPIN_BUCKETS
        roll, b = ds.vpin_equal(vol, sh, size)
        end_times = mm.index[_bucket_end_index(vol, size)][roll.index]
        dates = cast(pd.DatetimeIndex, end_times).floor("D")
        nono = roll.iloc[:: ds.VPIN_BUCKETS]
        daily = roll.groupby(np.asarray(dates)).mean()
        o: dict[str, Any] = {
            "n_minutes": len(mm),
            "n_buckets": len(b),
            "start": str(mm.index[0]),
            "end": str(mm.index[-1]),
        }
        for k in sh:
            o[f"level_{k}"] = float(roll[k].mean())
            o[f"corr_vc_{k}"] = float(roll[k].corr(roll["vc"]))
        for k in ("normal_prev1440", "normal_full", "t025_prev1440"):
            o[f"corr_nonoverlap_{k}_y"] = float(np.corrcoef(nono[k], nono["y"])[0, 1])
            o[f"corr_daily_{k}_y"] = float(daily[k].corr(daily["y"]))
        for per_day in (25, 100):
            r2, _ = ds.vpin_equal(vol, {q: sh[q] for q in ("y", "normal_prev1440")}, a / per_day)
            o[f"buckets_per_day_{per_day}"] = {
                "level_y": float(r2["y"].mean()),
                "level_normal_prev1440": float(r2["normal_prev1440"].mean()),
            }
        out[c] = o
        print(
            "A18", c, {k: round(v, 3) for k, v in o.items() if k.startswith("level_")}, flush=True
        )
    return out


# ------------------------------------------------- A19: accuracy on spot (nothing fitted on spot)
A19_KEYS = [
    "M0b_median",
    "M0_const",
    "Mx_insample_median",
    "M4_bvc_t",
    "M3_bvc_normal",
    "M5_bvc_cal",
    "M10_bvc1m",
    "M11_bvc1m_normal",
    "M12_bvc1m_cal",
]


def _a19_frame(
    minutes: pd.DataFrame, symbol: str, t1: dict[str, Any], t2: dict[str, Any]
) -> dict[str, pd.DataFrame]:
    from orderflow import estimators as est

    mf = ob.minute_features(minutes)
    res = {}
    for rule in ob.RULES:
        f = ob.features(ob.aggregate(minutes, rule), rule, ob.minute_bvc(mf, rule))
        g = f[f["usable2"]]
        cl = est.classic(g)
        d = pd.DataFrame(
            {
                "date": g["date"],
                "symbol": symbol,
                "y": g["y"],
                "volume": g["volume"],
                "M0b_median": t2[rule]["median"],
                "M0_const": 0.5,
                "M4_bvc_t": cl["M4_bvc_t"],
                "M3_bvc_normal": cl["M3_bvc_normal"],
                "M5_bvc_cal": est.apply_calibration(cl["M4_bvc_t"], t1[rule]["calibration"]),
                "M10_bvc1m": g["bvc1m_t"],
                "M11_bvc1m_normal": g["bvc1m_n"],
                "M12_bvc1m_cal": est.apply_calibration(
                    g["bvc1m_t"], t2[rule]["cal"]["M12_bvc1m_cal"]
                ),
            },
            index=g.index,
        )
        d["Mx_insample_median"] = float(d["y"].median())
        res[rule] = d
    return res


def a19_spot_accuracy(check_coin: str = "NEARUSDT") -> dict[str, Any]:
    from orderflow.report2 import metric_row

    t1: dict[str, Any] = json.loads((Path(OUT) / "train_log.json").read_text())
    t2: dict[str, Any] = json.loads((Path(OUT) / "train2_log.json").read_text())
    out: dict[str, Any] = {}
    # pipeline check: the same code on one perpetual test coin must reproduce its stored predictions
    perp = _a19_frame(ob.load_minutes(check_coin), check_coin, t1, t2)
    chk = {}
    for rule in ob.RULES:
        # index: open_time
        p = pd.read_parquet(Path(OUT) / f"pred2_{rule}" / f"{check_coin}.parquet")
        q = perp[rule].loc[p.index]
        chk[rule] = {
            k: float(np.nanmax(np.abs(q[k].to_numpy(float) - p[k].to_numpy(float))))
            for k in (
                "y",
                "M4_bvc_t",
                "M3_bvc_normal",
                "M5_bvc_cal",
                "M10_bvc1m",
                "M11_bvc1m_normal",
                "M12_bvc1m_cal",
            )
        }
        chk[rule]["n_rows"] = len(p)
    out["perp_reproduction_check"] = {"coin": check_coin, **chk}
    print("A19 check", check_coin, chk, flush=True)
    pooled: dict[str, list[pd.DataFrame]] = {rule: [] for rule in ob.RULES}
    for c in EASLEY_COINS:
        m = ob.load_minutes(c, SPOT_PQ_DIR).loc["2021-01-01":EASLEY_END]
        for rule, d in _a19_frame(m, c, t1, t2).items():
            pooled[rule].append(d)
    for rule in ob.RULES:
        g = pd.concat(pooled[rule])
        o: dict[str, Any] = {
            "n_bars": len(g),
            "sd_y": float(g["y"].std(ddof=0)),
            "pooled": {k: metric_row(g, k) for k in A19_KEYS},
        }
        o["by_coin_r2"] = {
            k: {
                c: float(1 - ((x[k] - x["y"]) ** 2).mean() / cast(float, x["y"].var(ddof=0)))
                for c, x in g.groupby("symbol")
            }
            for k in ("M4_bvc_t", "M10_bvc1m", "M12_bvc1m_cal")
        }
        e = {
            k: (g[k] - g["y"]).abs()
            for k in ("M0b_median", "M10_bvc1m", "M5_bvc_cal", "M12_bvc1m_cal")
        }
        o["red_M10_vs_M0b"] = float(1 - e["M10_bvc1m"].mean() / e["M0b_median"].mean())
        o["red_M12_vs_M5"] = float(1 - e["M12_bvc1m_cal"].mean() / e["M5_bvc_cal"].mean())
        o["vw_accuracy_M0b"] = float(1 - o["pooled"]["M0b_median"]["vw_mae"])
        h = g[g["date"] >= pd.Timestamp("2023-01-01")]
        o["sub2023"] = {"n_bars": len(h), **{k: metric_row(h, k)["r2"] for k in A19_KEYS}}
        out[rule] = o
        print("A19", rule, {k: round(v["r2"], 3) for k, v in o["pooled"].items()}, flush=True)
    return out


# ------------------------------------------------- A20: Table 2 with normal whole-bar BVC
def a20_normal_row(g5: pd.DataFrame) -> dict[str, Any]:
    keys = ["M3_bvc_normal", "M4_bvc_t"]
    rows: list[dict[str, Any]] = []
    for s, x in _a1_rows(g5):
        sh = {m: x[m].to_numpy() for m in ["y", *keys]}
        roll, _b = ds.vpin_equal(x["volume"].to_numpy(), sh, x["bucket"].to_numpy())
        if len(roll) < 100:
            continue
        rows.append({"symbol": s, **_stats(roll, keys)})
    d = pd.DataFrame(rows).set_index("symbol")
    out = _summarise(d, keys)
    for m in keys:
        out[m]["bias"] = float((d[f"level_{m}"] - d["level_y"]).mean())
    return out


# ------------------------------------------------- A21: universe membership of the previous day
def a21_prev_day_universe() -> dict[str, Any]:
    from selectivity.data import load_membership

    member = load_membership()
    prev = member.shift(1, freq="D").stack()
    prev.index.names = ["date", "symbol"]
    pairs = {
        "C2": ("M10_bvc1m", "M0b_median"),
        "C1": ("M12_bvc1m_cal", "M5_bvc_cal"),
        "C4": ("M15_gbm_bvc1m", "M12_bvc1m_cal"),
    }
    cols = ["date", "symbol", "y", "set", *sorted({k for p in pairs.values() for k in p})]
    out = {}
    for rule in ob.RULES:
        g = load(rule, cols)
        g = g[g["set"] == "main"]
        keep = (
            prev.reindex(pd.MultiIndex.from_arrays([pd.to_datetime(g["date"]), g["symbol"]]))
            .fillna(False)
            .to_numpy(bool)
        )
        o: dict[str, Any] = {"n_rows": len(g), "share_kept": float(keep.mean())}
        for name, (a, b) in pairs.items():
            ea, eb = (g[a] - g["y"]).abs().to_numpy(float), (g[b] - g["y"]).abs().to_numpy(float)
            o[name] = {
                "all": float(1 - ea.mean() / eb.mean()),
                "prev_day": float(1 - ea[keep].mean() / eb[keep].mean()),
            }
        out[rule] = o
        print("A21", rule, o, flush=True)
    return out


def main(parts: list[str]) -> None:
    path = Path(OUT) / "report4.json"
    res: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    preds: dict[str, pd.DataFrame] = {}
    if any(p in parts for p in ("A11", "A12", "A13", "A14")):
        cols = ["open_time", "date", "symbol", "y", "volume", "set", "bucket", *VPIN_SET[1:]]
        for rule in ("5min", "1h"):
            p = load(rule)
            if "open_time" not in p.columns:
                p = p.reset_index()
            preds[rule] = p[[c for c in cols if c in p.columns]]
    if "A9" in parts:
        res["A9_easley2"] = a9_easley2()
    if "A10" in parts:
        res["A10_nosplit_cross"] = a10_nosplit_cross()
    if "A11" in parts:
        res["A11_volume_deciles"] = a11_volume_deciles(preds)
    if "A13" in parts:
        res["A13_percoin"] = a13_percoin(preds)
    if "A14" in parts:
        g = preds["5min"]
        res["A14_A15"] = a14_a15(g[g["set"] == "main"].set_index("open_time"))
    if "A12" in parts:
        g = preds["5min"]
        res["A12_one_minute"] = a12_one_minute(g[g["set"] == "main"].set_index("open_time"))
    if "A16" in parts:
        res["A16_spot_taker"] = a16_spot_taker()
    if "A18" in parts:
        res["A18_spot_bucket_vpin"] = a18_spot_bucket_vpin()
    if "A19" in parts:
        res["A19_spot_accuracy"] = a19_spot_accuracy()
    if "A20" in parts:
        g = load(
            "5min", ["date", "symbol", "y", "volume", "set", "bucket", "M3_bvc_normal", "M4_bvc_t"]
        )  # index: open_time
        res["A20_normal_row"] = a20_normal_row(g[g["set"] == "main"])
    if "A21" in parts:
        res["A21_prev_day_universe"] = a21_prev_day_universe()
    with path.open("w") as fh:
        json.dump(res, fh, indent=1)
    print("written", path, sorted(res))


if __name__ == "__main__":
    main(sys.argv[1:] or ["A9", "A10", "A11", "A13", "A14", "A12", "A16"])
