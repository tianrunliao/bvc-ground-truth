"""The check of the kline taker-buy field against Binance's aggregated-trade archive
(scripts/aggtrades_check.py) on a random sample of test coin-days (Section 3).
numpy.random.default_rng(0) draws 60 of the 260 test coins (orderflow.run.test_coins, sorted)
without replacement and then, coin by coin in draw order, one day uniformly from the coin's
main-sample days (dates of runs/orderflow/pred2_5min/<SYM>.parquet with set == "main"), leaving out
the coin-days checked by aggtrades_check.py. A missing daily zip (HTTP 404) or a failed .CHECKSUM
redraws that coin's day with the same rng, at most 5 times. Each coin-day gets the statistics of
aggtrades_check.check_one (which also stores the minute aggregates in
data/aggtrades_check/um/<SYM>/<date>.parquet; the zip is not stored) and, at 5-minute and 1-hour
bars, the maximum, 99th percentile and median of the absolute difference of the bar taker-buy share
from aggTrades and from the local one-minute klines (orderflow.bars.load_minutes / aggregate), with
their correlation. Rerunning reuses the stored minute aggregates and the recorded checksums.
Writes runs/orderflow/aggtrades_sample.json.  Usage: python3 -I scripts/aggtrades_sample.py
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from orderflow import bars as ob
from orderflow.run import OUT, test_coins

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import aggtrades_check as agc  # noqa: E402

RESULT = Path(OUT) / "aggtrades_sample.json"
PRED_DIR = Path(OUT) / "pred2_5min"
SEED = 0
N_COINS = 60
MAX_REDRAWS = 5
BAR_RULES = ("5min", "1h")
CHECKED_DAYS = {(c, d) for market, c, d in agc.ITEMS if market == "um"}
CHOICES = {
    "coin_draw": "rng = numpy.random.default_rng(0); rng.choice(sorted test coins, 60, "
    "replace=False); the draw order is kept (draw_order) and the days are drawn in that order.",
    "day_draw": "per coin, one day = eligible[rng.integers(len(eligible))], eligible = the coin's "
    "sorted main-sample days (pred2_5min, set == 'main') minus the um coin-days of "
    "aggtrades_check.ITEMS minus the days already tried for that coin; a redraw follows the "
    "failure immediately, before the next coin.",
    "redraws": "at most 5 redraws after the first draw (up to 6 days per "
    "coin); a coin whose 6 days all fail would keep status 'failed' and no coin-day.",
    "missing": "a day counts as missing when the zip or its .CHECKSUM returns HTTP 404 (after the "
    "retries of broad_universe_data._get); any other download error stops the run (a rerun resumes "
    "with the same draws).",
    "excluded_coin_days": "the um coin-days of aggtrades_check.ITEMS are excluded; of those coins "
    "only NEARUSDT is a test coin (BTCUSDT is a training coin).",
    "minute_statistics": "the dict returned by aggtrades_check.check_one, unchanged (it also holds "
    "the trade-count comparisons of aggtrades_check.py).",
    "bar_statistics": "aggTrades side: the stored minute aggregates summed into UTC 5-minute and "
    "1-hour bins, bins with volume > 0; kline side: orderflow.bars.aggregate of "
    "orderflow.bars.load_minutes restricted to the UTC day (bars with volume > 0); compared on the "
    "bars present on both sides. y = taker_buy_volume / volume, not clipped (as in the minute "
    "statistics of aggtrades_check.py). Quantiles are pandas' linear interpolation; correlation is "
    "Pearson, None when either side is constant.",
    "liquidity_terciles": "not computed here; the summary by liquidity tercile "
    "(descriptive.aggtrades_comparison) uses the terciles of all 260 test coins stored in "
    "runs/orderflow/bybit_sample.json (the liquidity variable of Table hetero).",
}


def main_days(symbol: str) -> list[str]:
    """Sorted main-sample days of a test coin: dates in pred2_5min with set == "main"."""
    p = pd.read_parquet(PRED_DIR / f"{symbol}.parquet", columns=["date", "set"])
    days = pd.DatetimeIndex(p.loc[p["set"] == "main", "date"].unique()).sort_values()
    return [str(d.date()) for d in days]


def _corr(a: pd.Series, b: pd.Series) -> float | None:
    if a.std() > 0 and b.std() > 0:
        return float(np.corrcoef(a.to_numpy(), b.to_numpy())[0, 1])
    return None


def bar_stats(coin: str, day: str, minutes: pd.DataFrame) -> dict[str, Any]:
    """5-minute and 1-hour taker-buy shares from the aggTrades minutes against the klines."""
    agg = pd.read_parquet(agc.OUT_DIR / "um" / coin / f"{day}.parquet")
    a = agg.set_index("open_time")[["volume", "taker_buy_volume"]].astype("float64")
    idx = cast(pd.DatetimeIndex, a.index)
    if idx.tz is not None:
        a.index = idx.tz_convert("UTC").tz_localize(None)
    start = pd.Timestamp(day)
    k = minutes.loc[start : start + pd.Timedelta(hours=23, minutes=59)]
    out: dict[str, Any] = {}
    for rule in BAR_RULES:
        kb = ob.aggregate(k, rule)
        ab = a.resample(rule).sum()
        ab = ab[ab["volume"] > 0]
        common = ab.index.intersection(kb.index)
        ya = ab.loc[common, "taker_buy_volume"] / ab.loc[common, "volume"]
        yk = kb.loc[common, "taker_buy_volume"] / kb.loc[common, "volume"]
        d = (ya - yk).abs()
        out[rule] = {
            "aggtrades_bars": len(ab),
            "kline_bars": len(kb),
            "common_bars": len(common),
            "y_max_abs_diff": float(d.max()),
            "y_abs_diff_p99": float(d.quantile(0.99)),
            "y_abs_diff_median": float(d.median()),
            "y_corr": _corr(ya, yk),
        }
    return out


def try_day(coin: str, day: str, prev: dict[str, Any] | None) -> dict[str, Any]:
    """aggtrades_check.check_one of one coin-day; status 'missing' on HTTP 404,
    'checksum_mismatch' from check_one."""
    if prev and prev.get("status") in ("missing", "checksum_mismatch"):
        return {k: v for k, v in prev.items() if k != "day"}
    try:
        return agc.check_one("um", coin, day, prev)
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        return {"status": "missing", "detail": f"HTTP 404 {exc.filename}"}


def _write(res: dict[str, Any]) -> None:
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    tmp = RESULT.with_name(RESULT.name + ".tmp")
    with tmp.open("w") as f:
        json.dump(res, f, indent=1)
    tmp.replace(RESULT)


def main() -> None:
    t0 = time.time()
    old = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    prev = {f"{r['symbol']}:{a['day']}": a for r in old.get("coin_days", []) for a in r["attempts"]}
    candidates = test_coins()  # sorted
    rng = np.random.default_rng(SEED)
    coins = [str(c) for c in rng.choice(np.array(candidates), size=N_COINS, replace=False)]
    res: dict[str, Any] = {
        "seed": SEED,
        "n_candidates": len(candidates),
        "candidates": candidates,
        "draw_order": coins,
        "excluded_checked_coin_days": sorted(f"{c}:{d}" for c, d in CHECKED_DAYS),
        "coin_days": [],
        "replacements": [],
        "choices": CHOICES,
    }
    for i, coin in enumerate(coins):
        all_days = main_days(coin)
        eligible = [d for d in all_days if (coin, d) not in CHECKED_DAYS]
        rec: dict[str, Any] = {
            "draw_index": i,
            "symbol": coin,
            "main_days": len(all_days),
            "eligible_days": len(eligible),
            "status": "failed",
            "day": None,
            "attempts": [],
        }
        for _ in range(MAX_REDRAWS + 1):
            day = eligible.pop(int(rng.integers(len(eligible))))
            r = try_day(coin, day, prev.get(f"{coin}:{day}"))
            if r["status"] == "ok":
                r["bars"] = bar_stats(coin, day, ob.load_minutes(coin))
            rec["attempts"].append({"day": day, **r})
            if r["status"] == "ok":
                rec["status"], rec["day"] = "ok", day
                break
        if len(rec["attempts"]) > 1:
            res["replacements"].append(
                {
                    "symbol": coin,
                    "failed": [
                        {"day": a["day"], "status": a["status"]}
                        for a in rec["attempts"]
                        if a["status"] != "ok"
                    ],
                    "used_day": rec["day"],
                }
            )
        res["coin_days"].append(rec)
        last = rec["attempts"][-1]
        print(
            i,
            coin,
            rec["day"],
            rec["status"],
            {k: last.get(k) for k in ("zip_bytes", "y_abs_diff_p99", "volume_daily_rel_diff")},
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
        _write(res)
    ok = [r["attempts"][-1] for r in res["coin_days"] if r["status"] == "ok"]
    res["totals"] = {
        "coin_days_ok": len(ok),
        "coins_failed": [r["symbol"] for r in res["coin_days"] if r["status"] != "ok"],
        "zip_files": len(ok),
        "zip_bytes": sum(int(a["zip_bytes"]) for a in ok),
        "aggtrades_minutes": sum(int(a["agg_minutes"]) for a in ok),
        "redraws": sum(len(r["attempts"]) - 1 for r in res["coin_days"]),
    }
    res["generated_utc"] = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    _write(res)
    print("totals", res["totals"])
    print("written", RESULT)


if __name__ == "__main__":
    main()
