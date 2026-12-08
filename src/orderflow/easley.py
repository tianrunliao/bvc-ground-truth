"""Section 10: the VPIN levels reported by Easley, O'Hara, Yang and Zhang for crypto spot markets.

easley_table1               one-minute VPIN as defined in their working paper (normal
                            distribution function bar by bar, sigma windows of one day, one hour
                            and one week, averages over the last 50 and 100 one-minute bars) on
                            the perpetuals of the five coins, with t0.25 and true VPIN.
bar_by_bar                  Table easley, perpetual panel: their construction on the perpetuals and
                            on Binance spot klines from the REST endpoint (data/spot), with their
                            Amihud measures.
spot_taker                  Table easley, spot rows: the same on the archive spot klines with taker
                            volume (data/minute_spot), true VPIN from the taker-buy field, and the
                            consistency of the two spot sources.
spot_equal_volume_buckets   the spot VPIN with the equal-volume buckets of Section 9.

    python -m orderflow.easley [part ...]   # writes / merges runs/orderflow/easley.json
"""

from __future__ import annotations

import glob
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, cast, overload

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats as sps

from orderflow import bars as ob
from orderflow import downstream as ds
from orderflow.common import EASLEY_COINS, EASLEY_END, REPO, SPOT_PQ_DIR, PartResult, run_parts

SPOT_DIR = str(Path(REPO) / "data" / "spot")


# Spot CSV timestamps are UTC: at zero shift every close matches the archive spot klines (checked
# 2026-12-02 for BTC, March 2021); the first row 2020-12-31 16:00 is midnight UTC+8.
SPOT_UTC_SHIFT = pd.Timedelta(0)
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


def easley_table1(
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


def bar_by_bar() -> dict[str, Any]:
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
            "bar_by_bar",
            c,
            {k: (round(v["level_normal"], 3) if isinstance(v, dict) else v) for k, v in o.items()},
            flush=True,
        )
    return out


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


def spot_taker() -> dict[str, Any]:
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
            "spot_taker",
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


def _bucket_end_index(volume: npt.ArrayLike, bucket_size: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """Position of the bar that completes each equal-volume bucket of downstream.equal_buckets."""
    C = np.cumsum(np.asarray(volume, dtype=float) / np.asarray(bucket_size, dtype=float))
    K = int(np.floor(C[-1] + 1e-12))
    return np.minimum(
        np.searchsorted(C, np.arange(1, K + 1, dtype=float) - 1e-12, side="left"), len(C) - 1
    )


def spot_equal_volume_buckets() -> dict[str, Any]:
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
            "spot_equal_volume_buckets",
            c,
            {k: round(v, 3) for k, v in o.items() if k.startswith("level_")},
            flush=True,
        )
    return out


PARTS: dict[str, Callable[[], PartResult]] = {
    "easley_table1": easley_table1,
    "bar_by_bar": bar_by_bar,
    "spot_taker": spot_taker,
    "spot_equal_volume_buckets": spot_equal_volume_buckets,
}


def main(parts: list[str]) -> None:
    run_parts("easley", PARTS, parts, {})


if __name__ == "__main__":
    main(sys.argv[1:] or list(PARTS))
