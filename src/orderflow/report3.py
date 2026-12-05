"""Analyses for the revision of the FRL draft after the referee report of 2026-12-02 (plan:
ideas/06-orderflow-from-klines/REFEREE_RESPONSE_DRAFT_2026-12-02.md, written before these
computations). A1 equal-volume-bucket VPIN, A2 Easley et al. style one-minute VPIN, A4
development-coin sample, A5 daily order imbalance, A6 signed relative volume regression, A7
ground-truth checks and sensitivity, A8 share of days with a negative loss differential. Reads
predictions and minute klines only; trains nothing.

    python3 -m orderflow.report3            # all parts, writes runs/orderflow/report3.json
"""

from __future__ import annotations

import glob
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats as sps

from orderflow import bars as ob
from orderflow import downstream as ds
from orderflow import evaluate as ev
from orderflow.report2 import MIN_DAYS, VPIN_SET, metric_row
from orderflow.run import DEV, OUT, test_coins

KEY_ROWS = [
    "M0b_median",
    "M3_bvc_normal",
    "M4_bvc_t",
    "M4c_bvc_tfine",
    "M5_bvc_cal",
    "M1c_tick_cal",
    "M11_bvc1m_normal",
    "M10_bvc1m",
    "M12_bvc1m_cal",
    "M14_ols_bvc1m",
    "M15_gbm_bvc1m",
    "M6_gbm",
    "M9_mamba",
]
OI_SET = [
    "M4_bvc_t",
    "M5_bvc_cal",
    "M10_bvc1m",
    "M12_bvc1m_cal",
    "M6_gbm",
    "M15_gbm_bvc1m",
    "M9_mamba",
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
VBAR_WINDOW = {"5min": 288, "15min": 96, "1h": 24, "1d": 30}
EASLEY_COINS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT"]
EASLEY_END = "2023-07-31 23:59"
BOOT = 1000


def load(rule: str, cols: list[str] | None = None) -> pd.DataFrame:
    # glob.glob kept: unlike Path.glob it skips dotfiles (e.g. macOS "._*.parquet" metadata files)
    files = sorted(glob.glob(os.path.join(OUT, f"pred2_{rule}", "*.parquet")))  # noqa: PTH118, PTH207
    return pd.concat([pd.read_parquet(f, columns=cols) for f in files])


def _boot_ci(values: npt.NDArray[Any], stat: Callable[..., Any], seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    out = np.array([stat(values[rng.integers(0, n, n)]) for _ in range(BOOT)])
    return [float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))]


def a1_vpin_equal(g: pd.DataFrame) -> dict[str, Any]:
    """Same coins, rows and placebos as report2.vpin_analysis, with equal-volume buckets."""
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
    d.to_csv(Path(OUT) / "vpin3_by_symbol.csv")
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


def a2_easley(
    sigma_windows: tuple[int, ...] = (1440, 60, 10080), W: tuple[int, ...] = (50, 100)
) -> dict[str, Any]:
    """One-minute VPIN as defined in the working paper of Easley, O'Hara, Yang and Zhang (SSRN
    4814346): (1/W) sum |V_S - V_B| / V over the last W one-minute bars, V_B = V * Z(dp / sigma_dp).
    """
    out: dict[str, Any] = {}
    for c in EASLEY_COINS:
        m = ob.load_minutes(c)
        m = m.loc[:EASLEY_END]
        m = m[m["volume"] > 0]
        dp = m["close"].diff()
        y = (m["taker_buy_volume"] / m["volume"]).clip(0.0, 1.0)
        res: dict[str, Any] = {
            "start": str(m.index[0]),
            "end": str(m.index[-1]),
            "n_minutes": len(m),
        }
        imb_true = (2 * y - 1).abs()
        for sw in sigma_windows:
            sig = dp.rolling(sw, min_periods=sw // 2).std().shift(1)
            zz = dp / sig
            ok = zz.notna() & np.isfinite(zz) & imb_true.notna()
            imb = {
                "true": imb_true[ok],
                "normal": (2 * pd.Series(sps.norm.cdf(zz[ok]), index=zz[ok].index) - 1).abs(),
                "t025": (2 * pd.Series(sps.t.cdf(zz[ok], 0.25), index=zz[ok].index) - 1).abs(),
            }
            for w in W:
                v = {k: s.rolling(w).mean().dropna() for k, s in imb.items()}
                common = v["true"].index
                key = f"sigma{sw}_W{w}"
                r = {f"level_{k}": float(s.loc[common].mean()) for k, s in v.items()}
                nono = common[::w]
                daily = {
                    k: s.loc[common].groupby(s.loc[common].index.floor("D")).mean()
                    for k, s in v.items()
                }
                for k in ("normal", "t025"):
                    r[f"corr_nonoverlap_{k}"] = float(
                        np.corrcoef(v[k].loc[nono], v["true"].loc[nono])[0, 1]
                    )
                    r[f"corr_daily_{k}"] = float(daily[k].corr(daily["true"]))
                out.setdefault(c, {})[key] = r
            if sw == sigma_windows[0]:
                res["share_abs_z_gt_3"] = float((zz[ok].abs() > 3).mean())
                res["mean_abs_2Phi_minus_1"] = float(imb["normal"].mean())
        out.setdefault(c, {}).update(res)
    return out


def a4_dev(preds: dict[str, pd.DataFrame]) -> dict[str, Any]:
    out = {}
    for rule, p in preds.items():
        g = p[p["set"] == "dev"]
        cols = [m for m in KEY_ROWS if m in g.columns]
        out[rule] = {
            "n_rows": len(g),
            "n_symbols": int(g["symbol"].nunique()),
            **{m: metric_row(g, m) for m in cols},
        }
    return out


def a5_daily_oi(g: pd.DataFrame) -> dict[str, Any]:
    days = g.groupby("symbol")["date"].nunique()
    g = g[g["symbol"].isin(days[days >= MIN_DAYS].index)]
    oi = {m: ds.daily_oi(g[m], g["volume"], g["date"], g["symbol"]) for m in ["y", *OI_SET]}
    d = pd.DataFrame(oi)
    out: dict[str, Any] = {}
    for m in OI_SET:
        # B023: apply calls the lambda within this iteration (a default-argument binding of m
        # defeats mypy's lambda inference against the pandas-stubs signature of apply)
        per = d.groupby(level="symbol").apply(lambda x: x["y"].corr(x[m]))  # noqa: B023
        out[m] = {
            "within_coin_corr_mean": float(per.mean()),
            "within_coin_corr_median": float(per.median()),
            "mae": float((d[m] - d["y"]).abs().mean()),
        }
    out["n_symbols"] = int(d.index.get_level_values("symbol").nunique())
    return out


def _vbar(g: pd.DataFrame, rule: str) -> pd.Series:
    w = VBAR_WINDOW[rule]
    return g.groupby("symbol")["volume"].transform(
        lambda v: v.rolling(w, min_periods=w // 2).mean().shift(1)
    )


def a6_signed_volume(preds: dict[str, pd.DataFrame]) -> dict[str, Any]:
    out = {}
    for rule in ("5min", "1h"):
        g = preds[rule]
        g = g[g["set"] == "main"].sort_values(["symbol", "open_time"])
        rel = (g["volume"] / _vbar(g, rule)).to_numpy(float)
        z = g["z"].to_numpy(float).clip(-5, 5)
        ok = np.isfinite(rel) & np.isfinite(z)
        fr: dict[str, Any] = {"n": int(ok.sum())}
        for m in FLOW_SET:
            x = ((2 * g[m].to_numpy(float) - 1) * rel)[ok]
            A = np.column_stack([np.ones(ok.sum()), x])
            coef, *_ = np.linalg.lstsq(A, z[ok], rcond=None)
            resid = z[ok] - A @ coef
            fr[m] = {"slope": float(coef[1]), "r2": float(1 - resid.var() / z[ok].var())}
        out[rule] = fr
    return out


def a7_truth(preds: dict[str, pd.DataFrame]) -> dict[str, Any]:
    out: dict[str, Any] = {"bars": {}, "sensitivity": {}}
    for rule, p in preds.items():
        g = p[p["set"] == "main"]
        out["bars"][rule] = {
            "share_y_eq_0": float((g["y"] == 0).mean()),
            "share_y_eq_1": float((g["y"] == 1).mean()),
        }
    for rule in ("5min", "1h"):
        g = preds[rule]
        g = g[g["set"] == "main"].sort_values(["symbol", "open_time"])
        rel = (g["volume"] / _vbar(g, rule)).to_numpy(float)
        az = g["z"].abs().to_numpy(float)
        masks = {
            "all": np.ones(len(g), bool),
            "drop_top1pct_abs_z": az <= np.nanpercentile(az, 99),
            "drop_top1pct_rel_volume": ~(rel > np.nanpercentile(rel[np.isfinite(rel)], 99)),
        }
        res = {}
        for name, mk in masks.items():
            h = g[mk]
            r: dict[str, Any] = {"n": int(mk.sum())}
            for cname, a, b in (
                ("C1", "M12_bvc1m_cal", "M5_bvc_cal"),
                ("C4", "M15_gbm_bvc1m", "M12_bvc1m_cal"),
            ):
                ea, eb = (h[a] - h["y"]).abs(), (h[b] - h["y"]).abs()
                r[cname] = {
                    "pct_reduction": float(1 - ea.mean() / eb.mean()),
                    "vw_reduction": float(
                        1
                        - ev.weighted_mae(h[a], h["y"], h["volume"])
                        / ev.weighted_mae(h[b], h["y"], h["volume"])
                    ),
                }
            res[name] = r
        out["sensitivity"][rule] = res
    return out


def a7_minutes() -> dict[str, int]:
    """Minutes with taker-buy volume above volume (before clipping), test and development coins to
    2026-08-31."""
    tot, bad, zero_vol = 0, 0, 0
    for c in sorted(set(test_coins()) | set(DEV)):
        # glob.glob kept: unlike Path.glob it skips dotfiles (e.g. macOS "._*.parquet" files)
        for f in sorted(glob.glob(os.path.join(ob.PQ_DIR, c, "*.parquet"))):  # noqa: PTH118, PTH207
            if Path(f).name[:7] > "2026-08":
                continue
            d = pd.read_parquet(f, columns=["volume", "taker_buy_volume"])
            tot += len(d)
            zero_vol += int((d["volume"] <= 0).sum())
            bad += int((d["taker_buy_volume"] > d["volume"] + 1e-12).sum())
    return {"minutes": tot, "minutes_taker_gt_volume": bad, "minutes_zero_volume": zero_vol}


def a8_negative_days(preds: dict[str, pd.DataFrame]) -> dict[str, Any]:
    out = {}
    for rule, p in preds.items():
        g = p[p["set"] == "main"]
        for cname, a, b in (
            ("C1", "M12_bvc1m_cal", "M5_bvc_cal"),
            ("C4", "M15_gbm_bvc1m", "M12_bvc1m_cal"),
            ("C2", "M10_bvc1m", "M0b_median"),
        ):
            dd = ev.daily_differential(
                (g[a] - g["y"]).abs(), (g[b] - g["y"]).abs(), g["date"], g["symbol"]
            )
            ss = (dd - dd.mean()) ** 2
            out[f"{cname}_{rule}"] = {
                "share_negative_days": float((dd < 0).mean()),
                "max_day_share_of_ss": float(ss.max() / ss.sum()),
            }
    return out


def main(parts: list[str]) -> None:
    path = Path(OUT) / "report3.json"
    res: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    need_preds = any(p in parts for p in ("A1", "A4", "A5", "A6", "A7", "A8"))
    preds: dict[str, pd.DataFrame] = {}
    if need_preds:
        cols = ["open_time", "date", "symbol", "y", "volume", "set", "z", "bucket", *KEY_ROWS]
        for rule in ob.RULES:
            p = load(rule)
            p = p[[c for c in cols if c in p.columns]]
            if "open_time" not in p.columns:
                p = p.reset_index()
            preds[rule] = p
    if "A1" in parts:
        g = preds["5min"]
        res["A1_vpin_equal"] = a1_vpin_equal(g[g["set"] == "main"].set_index("open_time"))
    if "A2" in parts:
        res["A2_easley"] = a2_easley()
    if "A4" in parts:
        res["A4_dev"] = a4_dev(preds)
    if "A5" in parts:
        g = preds["5min"]
        res["A5_daily_oi"] = a5_daily_oi(g[g["set"] == "main"])
    if "A6" in parts:
        res["A6_signed_volume"] = a6_signed_volume(preds)
    if "A7" in parts:
        res["A7_truth"] = a7_truth(preds)
    if "A7m" in parts:
        res["A7_minutes"] = a7_minutes()
    if "A8" in parts:
        res["A8_negative_days"] = a8_negative_days(preds)
    with path.open("w") as fh:
        json.dump(res, fh, indent=1)
    print(
        json.dumps({k: (v if k != "A2_easley" else "...") for k, v in res.items()}, indent=1)[:4000]
    )


if __name__ == "__main__":
    main(sys.argv[1:] or ["A1", "A2", "A4", "A5", "A6", "A7", "A7m", "A8"])
