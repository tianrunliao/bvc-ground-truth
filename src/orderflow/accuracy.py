"""Section 6 and Appendices B and C: accuracy of the estimated taker-buy shares.

metrics                Tables main, daily, other, mainseq and allest and Figure r2: MAE, MSE, R2,
                       correlation, volume-weighted MAE, bias, standard deviation and direction
                       accuracy of every estimator on the test coins in the test period, per bar
                       size, and on the hours with all 60 one-minute klines (1h_full60).
network_seeds          MAE of each seed of the neural networks and of their seed average.
training_coins         Table spotdev, Panel B: the same metrics on the ten training coins in the
                       test period.
spot                   Table spotdev, Panel A: Binance spot BTC, ETH, SOL, XRP and ADA, January 2021
                       to July 2023, with the constants, degrees of freedom and calibration lines
                       fitted on the perpetual training coins (nothing fitted on spot data).
bybit                  Section 6 (a second exchange) and Table bybit: Bybit trades and the same bars
                       from Binance klines for 12 test coins in three nine-day windows each, with
                       the estimators fitted on Binance; metrics, one-sided tests, cross-venue
                       correlation of the true shares and the tick-direction check of the side
                       field.
bybit_tick_direction   side x tickDirection counts of the Bybit day files before and from April 23,
                       2024 (zero-tick coding, uptick share of buys and downtick share of sells at
                       a price change).
bybit_by_period        the Bybit metrics by evaluation date before and from April 23, 2024.

Reads the stored per-bar estimates (runs/orderflow/pred2_*), the stored models and training logs,
the one-minute klines of the five spot pairs and, for the Bybit parts,
runs/orderflow/bybit_sample.json and data/bybit_minute/; trains nothing.

    python -m orderflow.accuracy [part ...]   # writes / merges runs/orderflow/accuracy.json
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from orderflow import bars as ob
from orderflow import evaluate as ev
from orderflow.common import (
    BYBIT_SAMPLE,
    EASLEY_COINS,
    EASLEY_END,
    KEY_ROWS,
    MIN_DAYS,
    SPOT_PQ_DIR,
    TERCILES,
    PartResult,
    check_failed,
    clean,
    load_all,
    load_key_rows,
    log,
    main_sample_days,
    metric_row,
    pred_path,
    run_parts,
)
from orderflow.estimators import apply_calibration
from orderflow.run import OUT, _cal_inputs, _x15, load_models

RESULT = Path(OUT) / "accuracy.json"
METHODS2 = [
    "M0_const",
    "M0b_median",
    "M1_tick",
    "M1c_tick_cal",
    "M2_clv",
    "M2c_clv_cal",
    "M3_bvc_normal",
    "M3c_bvcn_cal",
    "M4_bvc_t",
    "M4b_bvc_tfit",
    "M4c_bvc_tfine",
    "M5_bvc_cal",
    "M10_bvc1m",
    "M11_bvc1m_normal",
    "M12_bvc1m_cal",
    "M13_ols",
    "M6_gbm",
    "M14_ols_bvc1m",
    "M15_gbm_bvc1m",
    "M7_mlp",
    "M8_lstm",
    "M9_mamba",
    "M16_intra_lstm",
    "M17_intra_mamba",
]


# ---------------------------------------------------------------- test coins, training coins


def metrics() -> dict[str, Any]:
    res: dict[str, Any] = {}
    for rule in ob.RULES:
        p = load_all(rule)
        main_ = p[p["set"] == "main"]
        days = main_.groupby("symbol")["date"].nunique()
        long_symbols = set(days[days >= MIN_DAYS].index)
        cols = [m for m in METHODS2 if m in p.columns]
        res[rule] = {
            "n_rows": len(main_),
            "n_symbols": int(main_["symbol"].nunique()),
            "n_symbols_30d": len(long_symbols),
            "base_rate_y_below_half": float((main_["y"] < 0.5).mean()),
            "sd_y": float(main_["y"].std()),
            **{
                m: metric_row(main_, m)
                for m in cols
                if m not in ("M16_intra_lstm", "M17_intra_mamba")
            },
        }
        if rule == "1h":
            sub = main_[main_["full60"]]
            res["1h_full60"] = {
                "n_rows": len(sub),
                **{m: metric_row(sub, m) for m in cols},
            }
    return res


def network_seeds() -> dict[str, Any]:
    res: dict[str, Any] = {}
    for rule in ob.RULES:
        p = load_all(rule)
        main_ = p[p["set"] == "main"]
        # per-seed MAE of the networks
        seeds: dict[str, Any] = {}
        for col in ("M7_mlp", "M8_lstm", "M9_mamba", "M16_intra_lstm", "M17_intra_mamba"):
            sc = [c for c in p.columns if c.startswith(col + "_s")]
            if sc:
                g = main_[main_["full60"]] if col.startswith("M1") and "intra" in col else main_
                maes = [float((g[c] - g["y"]).abs().mean()) for c in sc]
                seeds[col] = {
                    "per_seed": maes,
                    "mean": float(np.mean(maes)),
                    "sd": float(np.std(maes, ddof=1)),
                    "ensemble": float((g[col] - g["y"]).abs().mean()),
                }
        if seeds:
            seeds["M6_gbm_single"] = float((main_["M6_gbm"] - main_["y"]).abs().mean())
            seeds["M15_gbm_bvc1m_single"] = float(
                (main_["M15_gbm_bvc1m"] - main_["y"]).abs().mean()
            )
            res[rule] = seeds
    return res


def training_coins() -> dict[str, Any]:
    return training_coin_metrics(load_key_rows())


def training_coin_metrics(preds: dict[str, pd.DataFrame]) -> dict[str, Any]:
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


# ------------------------------------------------------------------- spot (nothing fitted)
SPOT_KEYS = [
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


def _spot_frame(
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


def spot(check_coin: str = "NEARUSDT") -> dict[str, Any]:
    t1: dict[str, Any] = json.loads((Path(OUT) / "train_log.json").read_text())
    t2: dict[str, Any] = json.loads((Path(OUT) / "train2_log.json").read_text())
    out: dict[str, Any] = {}
    # pipeline check: the same code on one perpetual test coin must reproduce its stored predictions
    perp = _spot_frame(ob.load_minutes(check_coin), check_coin, t1, t2)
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
    print("spot check", check_coin, chk, flush=True)
    pooled: dict[str, list[pd.DataFrame]] = {rule: [] for rule in ob.RULES}
    for c in EASLEY_COINS:
        m = ob.load_minutes(c, SPOT_PQ_DIR).loc["2021-01-01":EASLEY_END]
        for rule, d in _spot_frame(m, c, t1, t2).items():
            pooled[rule].append(d)
    for rule in ob.RULES:
        g = pd.concat(pooled[rule])
        o: dict[str, Any] = {
            "n_bars": len(g),
            "sd_y": float(g["y"].std(ddof=0)),
            "pooled": {k: metric_row(g, k) for k in SPOT_KEYS},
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
        o["sub2023"] = {"n_bars": len(h), **{k: metric_row(h, k)["r2"] for k in SPOT_KEYS}}
        out[rule] = o
        print("spot", rule, {k: round(v["r2"], 3) for k, v in o["pooled"].items()}, flush=True)
    return out


# ------------------------------------------------------------------------------------ Bybit
BYBIT_PQ = str(Path(ob.ROOT) / "data" / "bybit_minute")  # str like ob.PQ_DIR
BYBIT_RULES = ("5min", "15min", "1h")
BYBIT_COINS, BYBIT_PER_TERCILE, BYBIT_WINDOWS, BYBIT_DAYS, BYBIT_WARMUP = 12, 4, 3, 9, 2
BYBIT_EST = [
    "M0b_median",
    "M3_bvc_normal",
    "M4_bvc_t",
    "M5_bvc_cal",
    "M10_bvc1m",
    "M11_bvc1m_normal",
    "M12_bvc1m_cal",
    "M6_gbm",
    "M15_gbm_bvc1m",
]
BYBIT_TESTS = {
    "M10_vs_M0b": ("M10_bvc1m", "M0b_median"),
    "M12_vs_M5": ("M12_bvc1m_cal", "M5_bvc_cal"),
}
VENUES = ("bybit", "binance")
OHLC = ["open", "high", "low", "close"]


# Bybit files dated 2024-04-22 or earlier have no ZeroPlusTick trade
TICK_SPLIT = "2024-04-23"
PERIODS = {f"before_{TICK_SPLIT}": False, f"from_{TICK_SPLIT}": True}
SPLIT_RULES = ("5min", "1h")
TICKS = ("PlusTick", "MinusTick", "ZeroPlusTick", "ZeroMinusTick")


def window_span(days: Sequence[str]) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last minute of a window of consecutive UTC days."""
    return pd.Timestamp(days[0]), pd.Timestamp(days[-1]) + pd.Timedelta(hours=23, minutes=59)


def fill_grid(m: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, int]:
    """Bybit minutes of [start, end] on the full minute grid, as the Binance klines show minutes
    without trades: volume = taker_buy_volume = 0 and open = high = low = close = the close of the
    previous minute (carried through runs of empty minutes). Also the number of filled minutes. A
    window whose first minute has no trade keeps NaN prices there (the checks require a trade)."""
    grid = pd.date_range(start, end, freq="min", name=m.index.name)
    x = m.loc[start:end].reindex(grid)
    empty = x["close"].isna().to_numpy()
    x[["volume", "taker_buy_volume"]] = x[["volume", "taker_buy_volume"]].fillna(0.0)
    prev_close = x["close"].ffill()
    for c in OHLC:
        x[c] = x[c].fillna(prev_close)
    return x, int(empty.sum())


def flat_violations(m: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> tuple[int, int]:
    """Zero-volume minutes of [start, end] and how many of them are not open = high = low = close =
    previous close with zero taker-buy volume (the previous close may precede the window)."""
    prev = m["close"].shift(1).loc[start:end]
    x = m.loc[start:end]
    zero = (x["volume"] == 0).to_numpy()
    flat = (x[OHLC].eq(prev, axis=0).all(axis=1) & (x["taker_buy_volume"] == 0)).to_numpy()
    return int(zero.sum()), int((zero & ~flat).sum())


def window_frames(minutes: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """orderflow.run.frames2 on one window's minutes: minute_features, then per bar size aggregate,
    minute_bvc and features (no daily bars, no intrabar windows)."""
    mf = ob.minute_features(minutes)
    return {
        rule: ob.features(ob.aggregate(minutes, rule), rule, ob.minute_bvc(mf, rule))
        for rule in BYBIT_RULES
    }


def bybit_models() -> dict[str, Any]:
    """Stored Binance parameters as orderflow.run.predict2 loads them: load_models (whole-bar
    calibration, LightGBM), train2_log.json (training median, one-minute calibration) and the
    gbm15 boosters."""

    return {
        "old": load_models(),
        "log2": json.loads((Path(OUT) / "train2_log.json").read_text()),
        "gbm15": {r: lgb.Booster(model_file=Path(OUT, f"gbm15_{r}.txt")) for r in BYBIT_RULES},
    }


def bybit_estimates(g: pd.DataFrame, rule: str, models: Mapping[str, Any]) -> pd.DataFrame:
    """The nine estimator columns for the rows g of a features frame with the statements of
    orderflow.run.predict2 (stored Binance parameters, float32 as stored), plus y, volume, date."""
    old, L, gbm15 = models["old"][rule], models["log2"][rule], models["gbm15"][rule]
    c = _cal_inputs(g)
    out = pd.DataFrame(
        {"date": g["date"], "y": g["y"].astype("float32"), "volume": g["volume"]}, index=g.index
    )
    out["M0b_median"] = np.float32(L["median"])
    out["M3_bvc_normal"] = c["M3_bvc_normal"].astype("float32")
    out["M4_bvc_t"] = c["M4_bvc_t"].astype("float32")
    out["M5_bvc_cal"] = apply_calibration(c["M4_bvc_t"], old["cal"]).astype("float32")
    out["M10_bvc1m"] = g["bvc1m_t"].astype("float32")
    out["M11_bvc1m_normal"] = g["bvc1m_n"].astype("float32")
    out["M12_bvc1m_cal"] = apply_calibration(c["bvc1m_t"], L["cal"]["M12_bvc1m_cal"]).astype(
        "float32"
    )
    out["M6_gbm"] = np.clip(old["gbm"].predict(g[ob.FEATURES].to_numpy()), 0, 1).astype("float32")
    out["M15_gbm_bvc1m"] = np.clip(gbm15.predict(_x15(g)), 0, 1).astype("float32")
    return out


def _stored_diff(mine: pd.DataFrame, stored: pd.DataFrame) -> dict[str, Any]:
    """Recomputed Binance columns against the stored pred2 rows with the same open_time: rows
    compared, y mismatches (exact float32 comparison), max absolute difference and share of exactly
    equal values per estimator column."""
    ov = mine.index.intersection(stored.index)
    a, b = mine.loc[ov], stored.loc[ov]
    out: dict[str, Any] = {
        "rows": len(ov),
        "y_mismatches": int((a["y"].to_numpy() != b["y"].to_numpy()).sum()),
    }
    for k in BYBIT_EST:
        d = np.abs(a[k].to_numpy(np.float64) - b[k].to_numpy(np.float64))
        out[k] = (float(d.max()) if len(d) else 0.0, int((d == 0).sum()))
    return out


def _bybit_coin(
    coin: Mapping[str, Any], models: Mapping[str, Any], manifest_minutes: Mapping[str, int]
) -> tuple[dict[str, list[pd.DataFrame]], dict[str, Any]]:
    """Evaluation rows of one coin's three windows for both venues (key '<venue>/<rule>'; the two
    venues' frames of a rule have the same rows in the same order) and the coin's check values."""
    sym = coin["symbol"]
    bn_all = ob.load_minutes(sym)
    by_all = ob.load_minutes(sym, pq_dir=BYBIT_PQ)
    main_days = main_sample_days(sym)
    stored = {
        r: pd.read_parquet(pred_path(r, sym), columns=["date", "y", *BYBIT_EST])
        for r in BYBIT_RULES
    }
    rows: dict[str, list[pd.DataFrame]] = {f"{v}/{r}": [] for v in VENUES for r in BYBIT_RULES}
    info: dict[str, Any] = {"windows": [], "stored": {r: [] for r in BYBIT_RULES}}
    for w in coin["windows"]:
        days, ev_days = w["days"], pd.DatetimeIndex(w["evaluation_days"])
        start, end = window_span(days)
        grid = pd.date_range(start, end, freq="min")
        bn = bn_all.loc[start:end]
        by_raw = by_all.loc[start:end]
        by, n_filled = fill_grid(by_all, start, end)
        n_zero, n_bad = flat_violations(bn_all, start, end)
        wi: dict[str, Any] = {
            "start": days[0],
            "days": len(days),
            "days_not_main_sample": [d for d in days if d not in main_days],
            "binance_full_grid": bool(bn.index.equals(grid)),
            "binance_zero_volume_minutes": n_zero,
            "binance_zero_volume_not_flat": n_bad,
            "bybit_minutes_with_trades": len(by_raw),
            "bybit_minutes_manifest": sum(manifest_minutes[f"{sym}:{d}"] for d in days),
            "bybit_first_minute_traded": bool(len(by_raw) > 0 and by_raw.index[0] == start),
            "bybit_filled_minutes": n_filled,
            "bybit_nan_after_fill": int(by[OHLC].isna().to_numpy().sum()),
            "rows": {},
        }
        fb, fn = window_frames(by), window_frames(bn)
        for rule in BYBIT_RULES:
            gb, gn = fb[rule], fn[rule]
            mb = gb["usable2"] & gb["date"].isin(ev_days)
            mn = gn["usable2"] & gn["date"].isin(ev_days)
            common = gb.index[mb.to_numpy()].intersection(gn.index[mn.to_numpy()])
            en_all = bybit_estimates(gn[mn], rule, models)
            st = stored[rule]
            st_ev = st[st["date"].isin(ev_days)]
            sd = _stored_diff(en_all, st_ev)
            sd["binance_rows_not_in_stored"] = len(en_all.index.difference(st_ev.index))
            sd["stored_rows_not_in_binance_rows"] = len(st_ev.index.difference(en_all.index))
            info["stored"][rule].append(sd)
            eb = bybit_estimates(gb.loc[common], rule, models)
            for venue, e in (("bybit", eb), ("binance", en_all.loc[common])):
                rows[f"{venue}/{rule}"].append(e.assign(symbol=sym, window=w["index"]))
            wi["rows"][rule] = {
                "bybit_usable2": int(mb.sum()),
                "binance_usable2": int(mn.sum()),
                "common": len(common),
            }
        info["windows"].append(wi)
    return rows, info


def bybit_metrics(d: pd.DataFrame) -> dict[str, Any]:
    """Pooled metrics of one venue and bar size: common.metric_row per estimator (MAE, R2 = 1 -
    MSE / var(y), corr = rho, sd = s, ...), the MAE reduction relative to M0b and the implied
    slope rho sd(y) / s (sd with ddof = 0, as mechanism.scale)."""
    y = d["y"].to_numpy(float)
    sd_y = float(y.std())
    out: dict[str, Any] = {
        "n_rows": len(d),
        "n_coins": int(d["symbol"].nunique()),
        "n_coin_days": int(d.groupby(["symbol", "date"]).ngroups),
        "mean_y": float(y.mean()),
        "sd_y": sd_y,
        "estimators": {},
    }
    base = metric_row(d, "M0b_median")["mae"]
    for m in BYBIT_EST:
        r = metric_row(d, m)
        r["mae_reduction_vs_M0b"] = 1.0 - r["mae"] / base
        r["implied_slope"] = None if r["corr"] is None else r["corr"] * sd_y / r["sd"]
        out["estimators"][m] = r
    return out


def bybit_tests(D: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    """The six comparisons of one venue (M10 vs M0b and M12 vs M5 at each bar size):
    evaluate.daily_differential of the absolute errors, evaluate.one_sided_less (H1: the first has
    the smaller error), Holm over the six one-sided p-values."""
    res: dict[str, Any] = {}
    for rule, d in D.items():
        y = d["y"].to_numpy(float)
        for name, (a, b) in BYBIT_TESTS.items():
            ea, eb = np.abs(d[a].to_numpy(float) - y), np.abs(d[b].to_numpy(float) - y)
            r = ev.one_sided_less(ev.daily_differential(ea, eb, d["date"], d["symbol"]))
            r.update(
                {
                    "mae_a": float(ea.mean()),
                    "mae_b": float(eb.mean()),
                    "pct_reduction": float(1 - ea.mean() / eb.mean()),
                }
            )
            res[f"{name}_{rule}"] = r
    adj = ev.holm({k: v["p_one_sided"] for k, v in res.items()})
    for k, p in adj.items():
        res[k]["p_holm"] = p
    return res


def cross_venue(yb: NDArray[np.float64], yn: NDArray[np.float64]) -> dict[str, Any]:
    """Pearson correlation and mean absolute difference of the true shares of the same bars."""
    return {
        "n_rows": len(yb),
        "corr": float(np.corrcoef(yb, yn)[0, 1]),
        "mean_abs_diff": float(np.abs(yb - yn).mean()),
    }


def tick_shares(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pooled tick-direction check over Bybit day files: share of side == Buy trades with
    tickDirection PlusTick or ZeroPlusTick, of side == Sell trades with MinusTick or ZeroMinusTick,
    and the files with any ZeroPlusTick / ZeroMinusTick trade."""
    b = sum(int(r["buy_trades"]) for r in recs)
    s = sum(int(r["sell_trades"]) for r in recs)

    def has(tick: str) -> int:
        return sum(any(t.get(tick, 0) > 0 for t in r["side_tick_counts"].values()) for r in recs)

    return {
        "files": len(recs),
        "buy_trades": b,
        "sell_trades": s,
        "buy_share_plus_or_zeroplus": sum(int(r["buy_plus_or_zeroplus"]) for r in recs) / b,
        "sell_share_minus_or_zerominus": sum(int(r["sell_minus_or_zerominus"]) for r in recs) / s,
        "files_with_zero_plus_tick": has("ZeroPlusTick"),
        "files_with_zero_minus_tick": has("ZeroMinusTick"),
    }


def bybit_tick(manifest: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """Tick-direction check from the manifest counts: per coin-day, per coin and pooled, each also
    split by file date before / from 2024-04-23; and whether the per-coin
    shares equal the manifest's tick_check_by_coin."""
    dl: Mapping[str, Mapping[str, Any]] = manifest["downloads"]
    coins = [c["symbol"] for c in manifest["coins"]]

    def split(keys: Sequence[str]) -> dict[str, Any]:
        out = {"all": tick_shares([dl[k] for k in keys])}
        for name, late in PERIODS.items():
            sub = [dl[k] for k in keys if (k.split(":")[1] >= TICK_SPLIT) == late]
            if sub:
                out[name] = tick_shares(sub)
        return out

    by_coin = {c: split([k for k in dl if k.split(":")[0] == c]) for c in coins}
    ref = manifest["tick_check_by_coin"]
    same = all(
        by_coin[c]["all"][q] == ref[c][q] and by_coin[c]["all"]["files"] == ref[c]["days"]
        for c in coins
        for q in ("buy_share_plus_or_zeroplus", "sell_share_minus_or_zerominus")
    )
    res = {
        "pooled": split(list(dl)),
        "by_coin": by_coin,
        "by_coin_day": {
            k: {
                "buy_share_plus_or_zeroplus": r["buy_plus_or_zeroplus"] / r["buy_trades"],
                "sell_share_minus_or_zerominus": r["sell_minus_or_zerominus"] / r["sell_trades"],
            }
            for k, r in dl.items()
        },
    }
    return res, same


def bybit() -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = json.loads(BYBIT_SAMPLE.read_text())
    coins = manifest["coins"]
    minutes = {k: int(r["minutes"]) for k, r in manifest["downloads"].items()}
    tick, tick_same = bybit_tick(manifest)
    check: dict[str, Any] = {
        "manifest_status": manifest["status"],
        "files_selected": manifest["totals"]["files_selected"],
        "files_stored": manifest["totals"]["files_stored"],
        "download_failures": len(manifest["download_failures"]),
        "n_coins": len(coins),
        "coins_per_tercile": {t: sum(c["tercile"] == t for c in coins) for t in TERCILES},
        "windows_per_coin": sorted({len(c["windows"]) for c in coins}),
        "days_per_window": sorted({len(w["days"]) for c in coins for w in c["windows"]}),
        "warmup_days_per_window": sorted(
            {len(w["warmup_days"]) for c in coins for w in c["windows"]}
        ),
        "windows_overlapping_within_coin": [
            c["symbol"]
            for c in coins
            if len({d for w in c["windows"] for d in w["days"]}) != BYBIT_WINDOWS * BYBIT_DAYS
        ],
        "tick_check_equals_manifest": tick_same,
    }
    models = bybit_models()
    acc: dict[str, list[pd.DataFrame]] = {f"{v}/{r}": [] for v in VENUES for r in BYBIT_RULES}
    per_coin: dict[str, dict[str, Any]] = {}
    t0 = time.time()
    for c in coins:
        rows, info = _bybit_coin(c, models, minutes)
        for k, v in rows.items():
            acc[k].extend(v)
        per_coin[c["symbol"]] = info
        log(
            "bybit", c["symbol"], json.dumps(info["windows"][0]["rows"]), f"{time.time() - t0:.0f}s"
        )
    W = [w for i in per_coin.values() for w in i["windows"]]
    stored: dict[str, Any] = {}
    for rule in BYBIT_RULES:
        S = [s for i in per_coin.values() for s in i["stored"][rule]]
        stored[rule] = {
            "rows_compared": sum(s["rows"] for s in S),
            "y_mismatches": sum(s["y_mismatches"] for s in S),
            "binance_rows_not_in_stored": sum(s["binance_rows_not_in_stored"] for s in S),
            "stored_rows_not_in_binance_rows": sum(s["stored_rows_not_in_binance_rows"] for s in S),
            "max_abs_diff": {k: max(s[k][0] for s in S) for k in BYBIT_EST},
            "share_exactly_equal": {
                k: sum(s[k][1] for s in S) / n_cmp if (n_cmp := sum(s["rows"] for s in S)) else None
                for k in BYBIT_EST
            },
        }
    D = {k: pd.concat(v) for k, v in acc.items()}
    finite = {
        k: bool(np.isfinite(d[["y", *BYBIT_EST]].to_numpy(np.float64)).all()) for k, d in D.items()
    }
    aligned = all(
        D[f"bybit/{r}"].index.equals(D[f"binance/{r}"].index)
        and (D[f"bybit/{r}"]["symbol"].to_numpy() == D[f"binance/{r}"]["symbol"].to_numpy()).all()
        for r in BYBIT_RULES
    )
    check.update(
        {
            "window_days_not_main_sample": [
                f"{s}:{d}"
                for s, i in per_coin.items()
                for w in i["windows"]
                for d in w["days_not_main_sample"]
            ],
            "binance_windows_not_full_grid": sum(not w["binance_full_grid"] for w in W),
            "binance_zero_volume_minutes": sum(w["binance_zero_volume_minutes"] for w in W),
            "binance_zero_volume_minutes_not_flat_at_previous_close": sum(
                w["binance_zero_volume_not_flat"] for w in W
            ),
            "bybit_windows_first_minute_without_trade": sum(
                not w["bybit_first_minute_traded"] for w in W
            ),
            "bybit_windows_minutes_not_equal_manifest": sum(
                w["bybit_minutes_with_trades"] != w["bybit_minutes_manifest"] for w in W
            ),
            "bybit_filled_minutes": sum(w["bybit_filled_minutes"] for w in W),
            "bybit_nan_prices_after_fill": sum(w["bybit_nan_after_fill"] for w in W),
            "evaluation_rows_finite": finite,
            "venues_aligned": aligned,
            "binance_vs_stored_pred2": stored,
        }
    )
    check["passed"] = bool(
        check["manifest_status"] == "complete"
        and check["files_stored"]
        == check["files_selected"]
        == BYBIT_COINS * BYBIT_WINDOWS * BYBIT_DAYS
        and check["download_failures"] == 0
        and check["n_coins"] == BYBIT_COINS
        and all(v == BYBIT_PER_TERCILE for v in check["coins_per_tercile"].values())
        and check["windows_per_coin"] == [BYBIT_WINDOWS]
        and check["days_per_window"] == [BYBIT_DAYS]
        and check["warmup_days_per_window"] == [BYBIT_WARMUP]
        and not check["windows_overlapping_within_coin"]
        and tick_same
        and not check["window_days_not_main_sample"]
        and check["binance_windows_not_full_grid"] == 0
        and check["binance_zero_volume_minutes_not_flat_at_previous_close"] == 0
        and check["bybit_windows_first_minute_without_trade"] == 0
        and check["bybit_windows_minutes_not_equal_manifest"] == 0
        and check["bybit_nan_prices_after_fill"] == 0
        and all(finite.values())
        and aligned
        and all(s["rows_compared"] > 0 and s["y_mismatches"] == 0 for s in stored.values())
    )
    log("bybit checks", json.dumps(clean(check)))
    if not check["passed"]:
        return {}, check
    res: dict[str, Any] = {
        "sample": {
            "coins": {
                c["symbol"]: {
                    "tercile": c["tercile"],
                    "window_starts": [w["start"] for w in c["windows"]],
                }
                for c in coins
            },
            "replacements": [
                {"dropped": r["symbol"], "tercile": r["tercile"], "replacement": r["replacement"]}
                for r in manifest["replacements"]
            ],
            "evaluation_coin_days": sum(
                len(w["evaluation_days"]) for c in coins for w in c["windows"]
            ),
        },
        "rows": {
            rule: {
                q: sum(w["rows"][rule][q] for w in W)
                for q in ("bybit_usable2", "binance_usable2", "common")
            }
            for rule in BYBIT_RULES
        },
        "metrics": {v: {r: bybit_metrics(D[f"{v}/{r}"]) for r in BYBIT_RULES} for v in VENUES},
        "tests": {v: bybit_tests({r: D[f"{v}/{r}"] for r in BYBIT_RULES}) for v in VENUES},
        "mae_comparisons": {},
        "cross_venue_true_share": {},
        "cross_venue_true_share_by_period": {},
        "tick_direction": tick,
    }
    for venue in VENUES:
        res["mae_comparisons"][venue] = {}
        for r in BYBIT_RULES:
            mae = {m: x["mae"] for m, x in res["metrics"][venue][r]["estimators"].items()}
            res["mae_comparisons"][venue][r] = {
                "M10_mae_below_M0b": bool(mae["M10_bvc1m"] < mae["M0b_median"]),
                "M12_mae_below_M5": bool(mae["M12_bvc1m_cal"] < mae["M5_bvc_cal"]),
                "M4_mae_above_M0b": bool(mae["M4_bvc_t"] > mae["M0b_median"]),
            }
    for rule in BYBIT_RULES:
        b, n = D[f"bybit/{rule}"], D[f"binance/{rule}"]
        yb, yn = b["y"].to_numpy(np.float64), n["y"].to_numpy(np.float64)
        res["cross_venue_true_share"][rule] = cross_venue(yb, yn)
        if rule in SPLIT_RULES:
            late = (b["date"] >= pd.Timestamp(TICK_SPLIT)).to_numpy()
            res["cross_venue_true_share_by_period"][rule] = {
                name: {
                    **cross_venue(yb[late == lt], yn[late == lt]),
                    "n_coin_days": int(b[late == lt].groupby(["symbol", "date"]).ngroups),
                    "coins": sorted(b.loc[late == lt, "symbol"].unique().tolist()),
                }
                for name, lt in PERIODS.items()
            }
    for venue in VENUES:
        p_holm = {k: t["p_holm"] for k, t in res["tests"][venue].items()}
        log("bybit", venue, json.dumps(clean(p_holm)))
    return res, check


def bybit_tick_counts(manifest: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Side x tickDirection counts of the stored Bybit manifest, by file date before / from
    2024-04-23 and pooled: zero-tick shares and how zero ticks are coded, and the uptick share of
    Buy and the downtick share of Sell among trades at a price change (PlusTick or MinusTick),
    pooled and per coin. Checks: per file, the counts sum to buy_trades / sell_trades, and the
    check shares of the bybit part recomputed from the counts."""
    dl: Mapping[str, Mapping[str, Any]] = manifest["downloads"]
    bad_sum = [
        k
        for k, r in dl.items()
        if sum(r["side_tick_counts"].get("Buy", {}).values()) != r["buy_trades"]
        or sum(r["side_tick_counts"].get("Sell", {}).values()) != r["sell_trades"]
    ]

    def summary(keys: Sequence[str]) -> dict[str, Any]:
        c = {
            side: {
                tk: sum(int(dl[k]["side_tick_counts"].get(side, {}).get(tk, 0)) for k in keys)
                for tk in TICKS
            }
            for side in ("Buy", "Sell")
        }
        other = {
            side: sum(
                int(v)
                for k in keys
                for tk, v in dl[k]["side_tick_counts"].get(side, {}).items()
                if tk not in TICKS
            )
            for side in ("Buy", "Sell")
        }
        nb = sum(int(dl[k]["buy_trades"]) for k in keys)
        ns = sum(int(dl[k]["sell_trades"]) for k in keys)
        b, s = c["Buy"], c["Sell"]
        bz, sz = b["ZeroPlusTick"] + b["ZeroMinusTick"], s["ZeroPlusTick"] + s["ZeroMinusTick"]
        bp, sp = b["PlusTick"] + b["MinusTick"], s["PlusTick"] + s["MinusTick"]
        return {
            "files": len(keys),
            "coins": sorted({k.split(":")[0] for k in keys}),
            "buy_trades": nb,
            "sell_trades": ns,
            "counts": c,
            "other_tick_values": other,
            "buy_zero_tick_share": bz / nb,
            "sell_zero_tick_share": sz / ns,
            "buy_zero_ticks_coded_zero_minus": b["ZeroMinusTick"] / bz if bz else None,
            "sell_zero_ticks_coded_zero_minus": s["ZeroMinusTick"] / sz if sz else None,
            "buy_uptick_share_at_price_change": b["PlusTick"] / bp if bp else None,
            "sell_downtick_share_at_price_change": s["MinusTick"] / sp if sp else None,
            "buy_share_plus_or_zeroplus": (b["PlusTick"] + b["ZeroPlusTick"]) / nb,
            "sell_share_minus_or_zerominus": (s["MinusTick"] + s["ZeroMinusTick"]) / ns,
        }

    def split(keys: Sequence[str]) -> dict[str, Any]:
        out = {"all": summary(keys)}
        for name, late in PERIODS.items():
            sub = [k for k in keys if (k.split(":")[1] >= TICK_SPLIT) == late]
            if sub:
                out[name] = summary(sub)
        return out

    coins = [c["symbol"] for c in manifest["coins"]]
    pooled = split(list(dl))
    by_coin = {
        c: {
            p: {
                q: v[q]
                for q in (
                    "files",
                    "buy_uptick_share_at_price_change",
                    "sell_downtick_share_at_price_change",
                )
            }
            for p, v in split([k for k in dl if k.split(":")[0] == c]).items()
        }
        for c in coins
    }
    check = {"files_counts_not_summing_to_trades": bad_sum}
    return {"pooled": pooled, "by_coin": by_coin}, check


def bybit_periods() -> tuple[dict[str, Any], dict[str, Any]]:
    """The evaluation rows of the bybit part rebuilt with _bybit_coin; check: the pooled metrics
    of both venues equal accuracy.json bybit metrics; result: bybit_metrics of the Bybit rows by
    evaluation date before / from 2024-04-23."""
    manifest = json.loads(BYBIT_SAMPLE.read_text())
    minutes = {k: int(r["minutes"]) for k, r in manifest["downloads"].items()}
    models = bybit_models()
    acc: dict[str, list[pd.DataFrame]] = {f"{v}/{r}": [] for v in VENUES for r in BYBIT_RULES}
    for c in manifest["coins"]:
        rows, _ = _bybit_coin(c, models, minutes)
        for k, v in rows.items():
            acc[k].extend(v)
    D = {k: pd.concat(v) for k, v in acc.items()}
    mine = clean({v: {r: bybit_metrics(D[f"{v}/{r}"]) for r in BYBIT_RULES} for v in VENUES})
    stored = json.loads(RESULT.read_text())["bybit"]["metrics"]
    same = json.dumps(mine, sort_keys=True) == json.dumps(stored, sort_keys=True)
    res: dict[str, Any] = {}
    for rule in BYBIT_RULES:
        b = D[f"bybit/{rule}"]
        late = (b["date"] >= pd.Timestamp(TICK_SPLIT)).to_numpy()
        res[rule] = {name: bybit_metrics(b[late == lt]) for name, lt in PERIODS.items()}
    return res, {"metrics_equal_stored": same}


def bybit_tick_direction() -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = json.loads(BYBIT_SAMPLE.read_text())
    tick, check_tick = bybit_tick_counts(manifest)
    stored_tick = json.loads(RESULT.read_text())["bybit"]["tick_direction"]["pooled"]
    check_tick["shares_equal_stored"] = all(
        tick["pooled"][p][q] == stored_tick[p][q]
        for p in stored_tick
        for q in ("buy_share_plus_or_zeroplus", "sell_share_minus_or_zerominus", "files")
    )
    log(
        "bybit_tick_direction",
        json.dumps(clean({p: v for p, v in tick["pooled"].items() if p != "all"}))[:900],
    )
    if check_tick["files_counts_not_summing_to_trades"] or not check_tick["shares_equal_stored"]:
        check_failed("accuracy", "bybit_tick_direction", check_tick)
    return tick, check_tick


def bybit_by_period() -> tuple[dict[str, Any], dict[str, Any]]:
    res, check_by_period = bybit_periods()
    if not check_by_period["metrics_equal_stored"]:
        check_failed("accuracy", "bybit_by_period", check_by_period)
    return res, check_by_period


CHOICES = {
    "common": {
        "data": "test period 2023-01-01..2026-08-31, nothing after 2026-08-31; main-sample days = "
        "dates of the pred2_5min rows with set == 'main'.",
        "checks": "a part with checks stops if they fail (check values written, results not).",
    },
    "bybit": {
        "sample": "runs/orderflow/bybit_sample.json written by scripts/bybit_trades.py (liquidity "
        "terciles, the 12 coins, replacements, three 9-day windows per coin, per-file sha256, "
        "bytes and side x tickDirection counts; its own choices are stored there).",
        "minutes": "Bybit: orderflow.bars.load_minutes(coin, pq_dir='data/bybit_minute'); "
        "Binance: orderflow.bars.load_minutes(coin); both restricted to the window's nine UTC "
        "days (day 1 00:00 to day 9 23:59), so the standardization windows and lags of both "
        "venues use only the window's minutes and bars.",
        "empty_minutes": "checked first: in all 36 windows the Binance klines have every minute "
        "and each zero-volume minute has open = high = low = close = previous close and zero "
        "taker-buy "
        "volume (checks). Bybit minutes without trades (no row) are therefore added on the full "
        "minute grid with volume = taker_buy_volume = 0 and open = high = low = close = the "
        "previous minute's close (carried through runs of empty minutes). The checks require a "
        "Bybit trade in the first minute of every window, so every filled minute has a previous "
        "close inside the window (it holds for all 36). load_minutes reads only the kline columns "
        "(no trade count), and no estimator uses trade counts, so no trades column is filled.",
        "bars": "window_frames repeats orderflow.run.frames2 for 5min, 15min and 1h: "
        "minute_features on the window's minutes, then aggregate (bars without volume dropped, "
        "on both venues), minute_bvc and features (usable2); daily bars and intrabar windows are "
        "not built.",
        "evaluation_rows": "bars whose date (UTC day of the bar's open time) is one of the "
        "window's seven evaluation days and whose usable2 is true on both venues, intersected by "
        "open_time; the same rows for every estimator and both venues.",
        "estimators": "statements of orderflow.run.predict2 with the stored Binance parameters, "
        "no refitting: M0b_median = train2_log.json[rule]['median'] (median of y on the training "
        "rows, run.train2); M3_bvc_normal and M4_bvc_t = estimators.classic; M5_bvc_cal = "
        "apply_calibration(M4_bvc_t, load_models()[rule]['cal']); M10_bvc1m / M11_bvc1m_normal = "
        "bvc1m_t / bvc1m_n; M12_bvc1m_cal = apply_calibration(bvc1m_t, train2_log.json "
        "cal['M12_bvc1m_cal']); M6_gbm = clip(gbm_<rule>.predict(FEATURES), 0, 1); M15_gbm_bvc1m "
        "= clip(gbm15_<rule>.predict(run._x15), 0, 1). Predictions and y cast to float32 as "
        "predict2 stores them.",
        "metrics": "absolute errors in float64 from the float32 values; common.metric_row per "
        "venue and bar size over the pooled evaluation rows (MAE; R2 = 1 - MSE / var(y), var "
        "with ddof 0; corr = rho; sd = s with ddof 0; bias, volume-weighted MAE, direction "
        "accuracy); MAE reduction = 1 - MAE / MAE(M0b_median); sd(y) with ddof 0; implied slope = "
        "rho sd(y) / s (as mechanism.scale); None for the constant.",
        "tests": "per bar size M10_bvc1m vs M0b_median and M12_bvc1m_cal vs M5_bvc_cal: "
        "evaluate.daily_differential of |a - y| - |b - y| (mean within coin-day, then across the "
        "coins of each date), evaluate.one_sided_less (selectivity.stats.newey_west_t with its "
        "default lag floor(4 (T / 100)^(2/9)) over the T sorted dates, normal p, one-sided, H1: "
        "a has the smaller error); evaluate.holm over the six Bybit p-values; the same six on the "
        "Binance side of the same rows with their own Holm adjustment (comparison only). The "
        "dates are those of 36 windows spread over 2023-2026, so the series is not a run of "
        "consecutive days; the Newey-West lags run over the sorted dates as in the main tests.",
        "mae_comparisons": "pooled MAE comparisons on each venue and bar size: M10 below M0b, M12 "
        "below M5, M4 above M0b.",
        "cross_venue": "Pearson correlation and mean absolute difference of the two venues' "
        "float32 true shares over the evaluation rows of each bar size.",
        "check_vs_stored": "Binance side: rows with usable2 on the evaluation days that also exist "
        "(same open_time) in runs/orderflow/pred2_<rule>/<coin>.parquet; y must match exactly "
        "(float32); for the nine estimator columns the maximum absolute difference and the "
        "share of exactly equal values are reported, not checked (the window-only history "
        "can change "
        "the start of the rolling standardization). Row counts present on one side only are "
        "listed.",
        "tick_check": "from the manifest counts over all 27 day files per coin (warm-up days "
        "included): per coin-day, per coin and pooled share of side == Buy trades with "
        "PlusTick or ZeroPlusTick and of side == Sell trades with MinusTick or ZeroMinusTick "
        "(ratios of summed counts); check: the per-coin shares equal the manifest's "
        "tick_check_by_coin.",
        "descriptive_additions": "Bybit files dated 2024-04-22 or earlier contain no "
        "ZeroPlusTick trade and their Buy-side share is low while the Sell-side share is high; "
        "therefore (1) the tick shares are also given per coin and pooled for files dated before "
        "2024-04-23 and from 2024-04-23, and (2) as a check of the side field that does not "
        "depend on tickDirection, the cross-venue correlation and mean absolute difference of the "
        "true shares are given separately for evaluation days before and from 2024-04-23 (5-minute "
        "and 1-hour bars). Both splits are descriptive.",
    },
    "bybit_tick_direction": "counts of side x tickDirection per Bybit day file stored in "
    "bybit_sample.json (no download, no minute data); periods by file date before / from "
    "2024-04-23 (the split of the bybit part) and all; zero ticks = ZeroPlusTick + "
    "ZeroMinusTick; trades at a price change = PlusTick + MinusTick; shares are ratios of "
    "summed counts; per coin only the two price-change shares. Checks: the counts of every "
    "file sum to its buy_trades and sell_trades, and the tick-check shares of the bybit part "
    "recomputed from them equal accuracy.json bybit.",
    "bybit_by_period": "the evaluation rows of the bybit part rebuilt with _bybit_coin and "
    "bybit_models (check: bybit_metrics of both venues and all bar sizes equal accuracy.json "
    "bybit metrics exactly); bybit_metrics of the Bybit rows by evaluation date before / "
    "from 2024-04-23; no tests.",
}
PARTS: dict[str, Callable[[], PartResult]] = {
    "metrics": metrics,
    "network_seeds": network_seeds,
    "training_coins": training_coins,
    "spot": spot,
    "bybit": bybit,
    "bybit_tick_direction": bybit_tick_direction,
    "bybit_by_period": bybit_by_period,
}


def main(parts: list[str]) -> None:
    run_parts(
        "accuracy",
        PARTS,
        parts,
        CHOICES,
        cleaned=("bybit", "bybit_tick_direction", "bybit_by_period"),
    )


if __name__ == "__main__":
    main(sys.argv[1:] or list(PARTS))
