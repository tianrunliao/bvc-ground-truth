"""Section 3 (data): descriptive statistics and checks of the ground truth.

descriptive_statistics   Table desc: distribution of the true taker-buy share, of |z| and of
                         trades and quote volume per bar for the test coins in the test period, the
                         training coins in the training period and the five spot pairs.
ground_truth             shares of bars with a true share of exactly 0 or 1, and the MAE
                         reductions of two comparisons without the bars with the largest |z| or
                         relative volume.
ground_truth_minutes     minutes with taker-buy volume above volume (clipped) and with zero volume,
                         test and training coins to August 2026.
aggtrades_comparison     the taker-buy field against the aggregated-trade archive on 60 random
                         test coin-days (runs/orderflow/aggtrades_sample.json, written by
                         scripts/aggtrades_sample.py): minute, daily and bar statistics by liquidity
                         tercile.

descriptive_statistics first checks the stored estimates against runs/orderflow/accuracy.json
(panel.check_predictions) and stops if they differ. Reads the stored per-bar estimates, the
one-minute klines (data/minute_um/parquet, data/minute_spot/parquet) and the training log; trains
nothing.

    python -m orderflow.descriptive [part ...]   # writes / merges runs/orderflow/descriptive.json
"""

from __future__ import annotations

import glob
import json
import os
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd

from orderflow import bars as ob
from orderflow import evaluate as ev
from orderflow.common import (
    BYBIT_SAMPLE,
    TERCILES,
    PartResult,
    _vbar,
    clean,
    load_key_rows,
    log,
    main_sample_days,
    run_parts,
)
from orderflow.panel import PANEL_CHOICES, bar_extras, collect_checked, minutes_ext
from orderflow.run import DEV, OUT, TRAIN, test_coins

REPO = ob.ROOT
SPOT_PQ_DIR = str(Path(REPO, "data", "minute_spot", "parquet"))  # str like ob.PQ_DIR
SPOT_COINS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT"]  # = common.EASLEY_COINS
SPOT_START, SPOT_END = "2021-01-01", "2023-07-31 23:59"  # = accuracy.spot


# ------------------------------------------------------------------ descriptive statistics


def describe(
    y: npt.ArrayLike,
    z: pd.Series,
    n: pd.Series,
    qv: pd.Series,
    eq: pd.Series,
    n_coins: int,
) -> dict[str, Any]:
    y = np.asarray(y, dtype=float)
    return {
        "n_coins": int(n_coins),
        "n_bars": len(y),
        "y_mean": float(y.mean()),
        "y_median": float(np.median(y)),
        "y_sd": float(y.std(ddof=1)),
        "y_q05": float(np.quantile(y, 0.05)),
        "y_q95": float(np.quantile(y, 0.95)),
        "median_trades_per_bar": float(np.median(n)),
        "median_quote_volume_per_bar_usdt": float(np.median(qv)),
        "share_close_eq_open": float(np.mean(eq)),
        "median_abs_z": float(np.median(np.abs(z))),
    }


def _side_sample(
    symbol: str, pq_dir: str, start: str | None, end: str | None
) -> dict[str, pd.DataFrame]:
    """Bars of a training coin (training period) or a spot pair with the evaluation rows of the
    test coins (orderflow.bars.features + minute_bvc, usable2), plus trades, quote volume and
    close == open."""
    m = ob.load_minutes(symbol, pq_dir)
    mx = minutes_ext(symbol, pq_dir)
    if start is not None:
        m, mx = m.loc[start:end], mx.loc[start:end]
    mf = ob.minute_features(m)
    out: dict[str, pd.DataFrame] = {}
    for rule in ob.RULES:
        bars = ob.aggregate(m, rule)
        f = ob.features(bars, rule, ob.minute_bvc(mf, rule))
        sel = f["usable2"]
        if start is None:
            sel &= (f["date"] >= TRAIN[0]) & (f["date"] <= TRAIN[1])
        g = f[sel]
        x = bar_extras(mx, rule).reindex(g.index)
        out[rule] = pd.DataFrame(
            {
                "y": g["y"],
                "z": g["z"],
                "n": x["n"],
                "qv": x["qv"],
                "eq": (bars["close"] == bars["open"]).reindex(g.index),
            }
        )
    return out


def descriptive_table(data: dict[str, Any]) -> dict[str, Any]:
    t2 = json.loads(Path(OUT, "train2_log.json").read_text())
    acc = json.loads(Path(OUT, "accuracy.json").read_text())
    res: dict[str, Any] = {
        "test_coins_test_period": {},
        "training_coins_training_period": {},
        "spot_five_coins": {},
        "checks": {},
    }
    for rule in ob.RULES:
        g = data["main"][rule]
        res["test_coins_test_period"][rule] = describe(
            g["y"], g["z"], g["n"], g["qv"], g["eq"], g["symbol"].nunique()
        )
    for name, coins, pq, start, end, ref in (
        (
            "training_coins_training_period",
            DEV,
            ob.PQ_DIR,
            None,
            None,
            {r: t2[r]["n_train"] for r in ob.RULES},
        ),
        (
            "spot_five_coins",
            SPOT_COINS,
            SPOT_PQ_DIR,
            SPOT_START,
            SPOT_END,
            {r: acc["spot"][r]["n_bars"] for r in ob.RULES},
        ),
    ):
        parts: dict[str, list[pd.DataFrame]] = {r: [] for r in ob.RULES}
        for c in coins:
            for r, f in _side_sample(c, pq, start, end).items():
                parts[r].append(f)
            log("descriptive_statistics", name, c)
        for r in ob.RULES:
            f = pd.concat(parts[r])
            res[name][r] = describe(f["y"], f["z"], f["n"], f["qv"], f["eq"], len(coins))
            res["checks"][f"{name}_{r}"] = {
                "n_bars": len(f),
                "n_bars_reference": int(ref[r]),
                "bars_missing_trades": int(f["n"].isna().sum()),
            }
        log("descriptive_statistics", name, {r: res[name][r]["n_bars"] for r in ob.RULES})
    return res


def descriptive_statistics() -> tuple[dict[str, Any], dict[str, Any]]:
    data, gt = collect_checked("descriptive", list(ob.RULES), with_dev=False)
    return descriptive_table(data), {"predictions": gt, "collected_bars": data["checks"]}


def ground_truth() -> dict[str, Any]:
    return ground_truth_stats(load_key_rows())


# --------------------------------------------------------------------------- ground truth


def ground_truth_stats(preds: dict[str, pd.DataFrame]) -> dict[str, Any]:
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
                ("M12_bvc1m_cal_vs_M5_bvc_cal", "M12_bvc1m_cal", "M5_bvc_cal"),
                ("M15_gbm_bvc1m_vs_M12_bvc1m_cal", "M15_gbm_bvc1m", "M12_bvc1m_cal"),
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


def ground_truth_minutes() -> dict[str, int]:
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


# -------------------------------------------------------------- aggregated-trade archive
AGG_SAMPLE = Path(OUT) / "aggtrades_sample.json"
AGG_MINUTES = Path(ob.ROOT) / "data" / "aggtrades_check" / "um"
AGG_COIN_DAYS = 60


# per coin-day statistics of scripts/aggtrades_check.check_one as stored in the manifest (minutes
# on both sides, identical volume / taker-buy volume, |dy| median / p99 / max, whole-day relative
# differences, correlation of the volume difference with the next minute's, then the others)
AGG_MINUTE_STATS = [
    "agg_minutes",
    "kline_minutes_with_volume",
    "volume_share_identical",
    "taker_buy_volume_share_identical",
    "y_abs_diff_median",
    "y_abs_diff_p99",
    "y_max_abs_diff",
    "volume_daily_rel_diff",
    "taker_buy_volume_daily_rel_diff",
    "volume_diff_corr_next_minute",
    "common_minutes",
    "only_aggtrades",
    "only_klines",
    "volume_max_rel_diff",
    "taker_buy_volume_max_rel_diff",
    "count_share_identical",
    "count_max_rel_diff",
    "count_daily_rel_diff",
]
AGG_BAR_RULES = ("5min", "1h")
AGG_BAR_STATS = [
    "y_max_abs_diff",
    "y_abs_diff_p99",
    "y_corr",
    "y_abs_diff_median",
    "aggtrades_bars",
    "kline_bars",
    "common_bars",
]
AGG_RECOMPUTED = [
    "agg_minutes",
    "kline_minutes_with_volume",
    "volume_daily_rel_diff",
    "taker_buy_volume_daily_rel_diff",
]
QUANTILES = {"p05": 0.05, "median": 0.5, "p95": 0.95}
P99_THRESHOLD = 0.01  # threshold for the 99th percentile of the minute |dy|
TOL_AGG = 1e-12


def spread(v: pd.Series) -> dict[str, Any]:
    """Across coin-days: median, 5th and 95th percentiles (pandas linear interpolation), minimum
    and maximum of the defined values of one statistic; n_undefined counts missing values (a
    correlation with a constant side is stored as None)."""
    x = pd.to_numeric(v, errors="coerce").dropna().astype(float)
    return {
        "n": len(x),
        "n_undefined": int(len(v) - len(x)),
        **{k: float(x.quantile(q)) for k, q in QUANTILES.items()},
        "min": float(x.min()),
        "max": float(x.max()),
    }


def aggtrades_table(sample: Mapping[str, Any], tercile: Mapping[str, str]) -> pd.DataFrame:
    """One row per drawn coin-day: symbol, day, liquidity tercile, the minute statistics and the
    bar statistics ('<rule>/<statistic>') of the coin-day's accepted (last) attempt."""
    rows: list[dict[str, Any]] = []
    for r in sample["coin_days"]:
        a = r["attempts"][-1]
        row: dict[str, Any] = {"symbol": r["symbol"], "day": r["day"]}
        row["tercile"] = tercile[r["symbol"]]
        row.update({k: a[k] for k in AGG_MINUTE_STATS})
        for rule in AGG_BAR_RULES:
            row.update({f"{rule}/{k}": a["bars"][rule][k] for k in AGG_BAR_STATS})
        rows.append(row)
    return pd.DataFrame(rows)


def aggtrades_recompute(symbol: str, day: str) -> dict[str, float]:
    """Check: minute counts and whole-day relative differences of volume and taker-buy volume
    recomputed from the stored aggTrades minute aggregates (data/aggtrades_check/um/<SYM>/<day>
    .parquet) and the local one-minute klines (orderflow.bars.load_minutes), with the
    definitions of scripts/aggtrades_check.py (kline minutes with volume > 0; totals over the
    minutes present on both sides)."""
    a = pd.read_parquet(AGG_MINUTES / symbol / f"{day}.parquet").set_index("open_time")
    idx = cast(pd.DatetimeIndex, a.index)
    if idx.tz is not None:
        a.index = idx.tz_convert("UTC").tz_localize(None)
    start = pd.Timestamp(day)
    k = ob.load_minutes(symbol).loc[start : start + pd.Timedelta(hours=23, minutes=59)]
    kv = k[k["volume"] > 0]
    common = a.index.intersection(kv.index)
    out = {"agg_minutes": float(len(a)), "kline_minutes_with_volume": float(len(kv))}
    for col in ("volume", "taker_buy_volume"):
        tk = float(kv.loc[common, col].astype(float).sum())
        out[f"{col}_daily_rel_diff"] = (float(a.loc[common, col].astype(float).sum()) - tk) / tk
    return out


def aggtrades_comparison() -> tuple[dict[str, Any], dict[str, Any]]:
    sample = json.loads(AGG_SAMPLE.read_text())
    tercile: dict[str, str] = json.loads(BYBIT_SAMPLE.read_text())["liquidity_tercile"]
    cd = sample["coin_days"]
    coins = [r["symbol"] for r in cd]
    excluded = set(sample["excluded_checked_coin_days"])
    check: dict[str, Any] = {
        "coin_days": len(cd),
        "coin_days_status_ok": sum(r["status"] == "ok" for r in cd),
        "distinct_coins": len(set(coins)),
        "coins_equal_draw_order": coins == sample["draw_order"],
        "candidates_equal_test_coins": sample["candidates"] == test_coins(),
        "tercile_table_coins": len(tercile),
        "coins_without_tercile": [c for c in coins if c not in tercile],
        "redraws": sample["totals"]["redraws"],
    }
    ok = (
        check["coin_days_status_ok"] == AGG_COIN_DAYS == len(cd)
        and not check["coins_without_tercile"]
    )
    not_main, earlier, missing = [], [], []
    worst = dict.fromkeys(AGG_RECOMPUTED, 0.0)
    for r in cd if ok else []:
        s, d = r["symbol"], r["day"]
        if d not in main_sample_days(s):
            not_main.append(f"{s}:{d}")
        if f"{s}:{d}" in excluded:
            earlier.append(f"{s}:{d}")
        if not (AGG_MINUTES / s / f"{d}.parquet").exists():
            missing.append(f"{s}:{d}")
            continue
        rc = aggtrades_recompute(s, d)
        for k in AGG_RECOMPUTED:
            worst[k] = max(worst[k], abs(rc[k] - float(r["attempts"][-1][k])))
    check.update(
        {
            "days_not_main_sample": not_main,
            "earlier_check_coin_days_drawn": earlier,
            "minute_files_missing": missing,
            "recomputed_max_abs_diff": worst,
        }
    )
    check["passed"] = bool(
        ok
        and check["distinct_coins"] == AGG_COIN_DAYS
        and check["coins_equal_draw_order"]
        and check["candidates_equal_test_coins"]
        and not not_main
        and not earlier
        and not missing
        and all(v <= TOL_AGG for v in worst.values())
    )
    log("aggtrades_comparison checks", json.dumps(clean(check)))
    if not check["passed"]:
        return {}, check
    t = aggtrades_table(sample, tercile)
    stats = [*AGG_MINUTE_STATS, *(f"{r}/{k}" for r in AGG_BAR_RULES for k in AGG_BAR_STATS)]
    res: dict[str, Any] = {
        "n_coin_days": len(t),
        "coin_days_by_tercile": {g: int((t["tercile"] == g).sum()) for g in TERCILES},
        "tercile_ranges_liquidity": json.loads(BYBIT_SAMPLE.read_text())["tercile_ranges"],
        "first_day": str(t["day"].min()),
        "last_day": str(t["day"].max()),
        "summary": {k: spread(t[k]) for k in stats},
        "by_tercile": {
            g: {k: spread(t.loc[t["tercile"] == g, k]) for k in stats} for g in TERCILES
        },
        "agreement": {
            "volume_daily_rel_diff_exactly_zero": int((t["volume_daily_rel_diff"] == 0).sum()),
            "taker_buy_volume_daily_rel_diff_exactly_zero": int(
                (t["taker_buy_volume_daily_rel_diff"] == 0).sum()
            ),
            "max_abs_volume_daily_rel_diff": float(t["volume_daily_rel_diff"].abs().max()),
            "max_abs_taker_buy_volume_daily_rel_diff": float(
                t["taker_buy_volume_daily_rel_diff"].abs().max()
            ),
            "minute_y_abs_diff_p99_below_0.01": int((t["y_abs_diff_p99"] < P99_THRESHOLD).sum()),
            "n_coin_days": len(t),
        },
        "coin_days": {
            f"{s}:{d}": g for s, d, g in zip(t["symbol"], t["day"], t["tercile"], strict=True)
        },
    }
    log(
        "aggtrades_comparison",
        json.dumps(clean({k: res["summary"][k] for k in ("y_abs_diff_p99", "1h/y_corr")})),
    )
    return res, check


CHOICES = {
    "common": PANEL_CHOICES["common"],
    "descriptive_statistics": {
        "training_coins_training_period": (
            "ten training coins, 2021-03-01..2022-12-31, rows usable2 of orderflow.bars.features "
            "with minute_bvc (the rows train2 fitted on; n_bars checked against train2_log.json "
            "n_train)."
        ),
        "spot_five_coins": (
            "BTC/ETH/SOL/XRP/ADA spot, 2021-01-01..2023-07-31, the rows of accuracy.spot (usable2; "
            "n_bars checked against accuracy.spot n_bars)."
        ),
        "abs_z": (
            "test coins: the stored z of pred2 (clipped at +-5); training and spot: the unclipped "
            "z of orderflow.bars.features. The clip does not change the median of |z|."
        ),
        "y_sd": "ddof=1; quantiles by numpy linear interpolation.",
        "close_eq_open": (
            "bar-level close == open with the bar open/close of orderflow.bars.aggregate."
        ),
    },
    "aggtrades_comparison": {
        "source": (
            "runs/orderflow/aggtrades_sample.json written by scripts/aggtrades_sample.py (coin and "
            "day draws, per coin-day statistics of aggtrades_check.check_one and bar statistics of "
            "aggtrades_sample.bar_stats; its own choices are stored there). Every statistic "
            "reported is in the manifest, so nothing is recomputed except in the checks."
        ),
        "statistics": (
            "all numeric per coin-day statistics of the manifest: first the statistics reported in "
            "the paper (minutes on the aggTrades side = agg_minutes and on the kline side = "
            "kline_minutes_with_volume; share of minutes with identical volume and with identical "
            "taker-buy volume; median, 99th percentile and maximum of the minute |dy|; whole-day "
            "relative differences of volume and taker-buy volume; correlation of the minute volume "
            "difference with the next minute's) and the other fields of scripts/aggtrades_check.py "
            "(common and one-sided minutes, maximum relative differences, trade-count "
            "comparisons); bar statistics at 5 minutes and 1 hour: maximum, 99th percentile and "
            "median of the bar |dy|, correlation, bar counts. Each coin-day uses its accepted "
            "attempt (no redraw happened)."
        ),
        "summary": (
            "across the 60 coin-days: median, 5th and 95th percentiles (pandas Series.quantile, "
            "linear interpolation), minimum and maximum of the defined values; undefined values "
            "(correlation None when one side is constant) are excluded and counted (n_undefined). "
            "Signed statistics (daily relative differences, correlations) are summarized signed."
        ),
        "terciles": (
            "liquidity_tercile of runs/orderflow/bybit_sample.json (heterogeneity.groups liquidity "
            "of the 260 test coins, panel.tertiles: equal-count groups, T1 least liquid); each "
            "coin-day gets its coin's tercile, so the group sizes follow the unstratified draw."
        ),
        "agreement": (
            "coin-days whose whole-day relative differences of volume and of taker-buy volume are "
            "exactly 0, the largest absolute values of both differences, and coin-days with "
            "y_abs_diff_p99 < 0.01."
        ),
        "checks": (
            "60 coin-days with status ok; 60 distinct coins equal to the draw order; the candidate "
            "list equals orderflow.run.test_coins(); every coin in the tercile table; every day a "
            "main-sample day of its coin (pred2_5min, set == 'main') and not a coin-day of the "
            "earlier check of scripts/aggtrades_check.py; the minute aggregate file exists; "
            "agg_minutes, kline minutes with volume and the two whole-day relative differences "
            "recomputed from data/aggtrades_check/um and orderflow.bars.load_minutes equal the "
            "manifest within 1e-12."
        ),
    },
}
PARTS: dict[str, Callable[[], PartResult]] = {
    "descriptive_statistics": descriptive_statistics,
    "ground_truth": ground_truth,
    "ground_truth_minutes": ground_truth_minutes,
    "aggtrades_comparison": aggtrades_comparison,
}


def main(parts: list[str]) -> None:
    run_parts(
        "descriptive",
        PARTS,
        parts,
        CHOICES,
        cleaned=("descriptive_statistics", "aggtrades_comparison"),
    )


if __name__ == "__main__":
    main(sys.argv[1:] or list(PARTS))
