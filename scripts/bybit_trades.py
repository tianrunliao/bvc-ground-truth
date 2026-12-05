"""Spec F2 (addendum F of the JFM analysis addendum): Bybit as a second exchange. The liquidity
variable of report5 B3 (median over the main-sample test days of the daily sum of one-minute
quote_volume) is computed for the 260 test coins and cut into terciles over all 260. Candidates are
the test coins with an identically named directory in Bybit's public trade archive
(https://public.bybit.com/trading/<SYM>/<SYM><YYYY-MM-DD>.csv.gz, USDT linear perpetuals).
numpy.random.default_rng(1) draws 4 candidates per tercile without replacement and then, coin by
coin, 3 non-overlapping 9-day windows (uniform start among the coin's main-sample days) whose 9
days are all main-sample days with a Bybit daily file; a coin without 3 windows in 50 attempts is
replaced by another candidate of its tercile, drawn with the same rng. Before downloading, the
Content-Length of the selected files is summed; above 15 GB the script stops. Each daily file is
downloaded into memory only (at most 4 at a time), its SHA-256 and size recorded, and its trades
aggregated by UTC minute: open/high/low/close from the trade prices in time order, volume = sum of
size, taker_buy_volume = sum of size with side == "Buy", trades = number of trades, saved as
data/bybit_minute/<SYM>/<YYYY-MM-DD>.parquet (columns of orderflow.bars.MINUTE_COLS plus trades),
with per-day counts for the tick-direction check of the aggressor side. Days whose parquet and
manifest record exist are skipped on a rerun. Nothing after 2026-08-31 is used.
Writes runs/orderflow/bybit_sample.json.  Usage: python3 -I scripts/bybit_trades.py
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import time
import urllib.request
from collections.abc import Hashable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from orderflow import bars as ob
from orderflow import report5 as r5
from orderflow.run import OUT, test_coins

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import aggtrades_sample as f1  # noqa: E402
import broad_universe_data as bud  # noqa: E402

SPEC = "jfm_paper/ANALYSIS_ADDENDUM.md, addendum F, F2"
BASE_URL = "https://public.bybit.com/trading/"
OUT_DIR = ROOT / "data" / "bybit_minute"
RESULT = Path(OUT) / "bybit_sample.json"
LAST_DAY = "2026-08-31"
SEED = 1
TERCILES = ("T1", "T2", "T3")
PER_TERCILE = 4
N_WINDOWS = 3
WINDOW_DAYS = 9
WARMUP_DAYS = 2
MAX_ATTEMPTS = 50
THREADS = 4
SIZE_CAP_BYTES = 15e9
DTYPES: Mapping[Hashable, str] = {
    "timestamp": "float64",
    "symbol": "category",
    "side": "category",
    "size": "float64",
    "price": "float64",
    "tickDirection": "category",
    "RPI": "float64",  # only in the newer files
}
BUY_TICKS = ("PlusTick", "ZeroPlusTick")
SELL_TICKS = ("MinusTick", "ZeroMinusTick")
CHOICES = {
    "liquidity": "report5.daily_table(report5.minutes_ext(coin, first_month='2022-12'))['qv_day'] "
    "(sum of one-minute quote_volume per UTC day), median over the coin's main-sample days "
    "(pred2_5min, set == 'main'), as report5.collect / coin_characteristics compute it; compared "
    "with the stored values in runs/orderflow/report5.json (liquidity_check).",
    "terciles": "report5.tertiles over the 260 test coins (ranks with ties by order, equal-count "
    "groups, T1 = least liquid).",
    "candidates": "test coins whose symbol equals a directory name of the "
    "https://public.bybit.com/trading/ listing fetched at run time; kept in sorted order.",
    "coin_draw": "one rng = numpy.random.default_rng(1) for the whole F2 draw: "
    "rng.choice(tercile candidates, 4, replace=False) for T1, then T2, then T3; then windows coin "
    "by coin (T1 in draw order, then T2, then T3). A replacement is drawn right after a failure "
    "as candidates[rng.integers(n)] among the tercile's candidates not drawn so far (sorted) and "
    "its windows are drawn next.",
    "window_draw": "one attempt = start = main_days[rng.integers(len(main_days))] (uniform over "
    "the coin's sorted main-sample days); window = 9 consecutive calendar days from the start; "
    "accepted when all 9 days are main-sample days, all 9 daily files are in the coin's Bybit "
    "directory listing and no day overlaps an accepted window. '50 attempts' = 50 start draws per "
    "coin in total. Windows are kept in acceptance order; days 1-2 are warm-up, days 3-9 "
    "evaluation.",
    "file_existence": "from the per-symbol directory listing (one GET per drawn coin); the "
    "Content-Length of the selected files comes from HEAD requests.",
    "size_cap": "15e9 bytes (decimal GB) on the summed Content-Length.",
    "download": "broad_universe_data._get (shared pacing of at most 8 requests per second, 6 tries "
    "with exponential back-off), 4 threads; the gzip payload is kept in memory only; sha256 and "
    "bytes are of the payload as served.",
    "parse": "pandas.read_csv on the gzip payload, reading only timestamp, symbol, side, size, "
    "price, tickDirection and (newer files) RPI.",
    "order": "stable sort by timestamp, so trades with equal timestamps keep the file order; "
    "ascending_in_file records whether the file was already in ascending order.",
    "minute": "open_time = floor(timestamp / 60) * 60 seconds since the epoch, stored as UTC-naive "
    "datetime64[ns] (data/minute_um stores tz-aware UTC; orderflow.bars.load_minutes makes both "
    "naive). Only trades inside the file's UTC day are aggregated; others are counted in "
    "rows_outside_day.",
    "empty_minutes": "minutes without trades have no row (no zero-volume filler rows); whether to "
    "reindex to a full minute grid before orderflow.bars.minute_features (rolling windows over "
    "rows) is left to the analysis.",
    "rpi": "all trades are aggregated, including those flagged RPI = 1 in the newer files "
    "(counted in rpi_trades; None when the file has no RPI column).",
    "columns": "open, high, low, close, volume, taker_buy_volume, trades as float64.",
    "tick_check": "counts over the aggregated trades: buy_trades, buy_plus_or_zeroplus (side Buy "
    "and tickDirection PlusTick or ZeroPlusTick), sell_trades, sell_minus_or_zerominus (side Sell "
    "and MinusTick or ZeroMinusTick); the full side x tickDirection table is in side_tick_counts.",
    "resume": "a day is skipped when its parquet exists and the previous manifest holds its "
    "record (sha256 kept); otherwise it is downloaded again.",
}


def liquidity(coins: list[str]) -> pd.Series:
    """report5 B3 liquidity: median over main-sample days of the daily one-minute quote volume."""
    out = {}
    for c in coins:
        daily = r5.daily_table(r5.minutes_ext(c, first_month="2022-12"))
        out[c] = float(daily["qv_day"].reindex(pd.DatetimeIndex(f1.main_days(c))).median())
    return pd.Series(out)


def liquidity_check(liq: pd.Series) -> dict[str, Any]:
    ref = json.loads(r5.RESULT.read_text())["B3"]["coin_characteristics"]
    common = [c for c in liq.index if c in ref]
    rel = [abs(liq[c] / ref[c]["liquidity_median_daily_quote_volume"] - 1.0) for c in common]
    return {
        "reference": "runs/orderflow/report5.json B3 coin_characteristics",
        "coins_compared": len(common),
        "coins_not_in_reference": [c for c in liq.index if c not in ref],
        "max_abs_rel_diff": float(max(rel)),
    }


def _links(path: str) -> list[str]:
    return re.findall(r'<a href="([^"]+)">', bud._get(BASE_URL + path).decode())


def bybit_days(symbol: str) -> set[str]:
    pattern = re.compile(rf"{re.escape(symbol)}(\d{{4}}-\d{{2}}-\d{{2}})\.csv\.gz")
    return {m.group(1) for x in _links(symbol + "/") if (m := pattern.fullmatch(x))}


def draw_windows(
    rng: np.random.Generator, days: list[str], available: set[str]
) -> tuple[list[list[str]], list[dict[str, Any]]]:
    main = set(days)
    windows: list[list[str]] = []
    attempts: list[dict[str, Any]] = []
    for k in range(MAX_ATTEMPTS):
        start = pd.Timestamp(days[int(rng.integers(len(days)))])
        w = [str((start + pd.Timedelta(days=j)).date()) for j in range(WINDOW_DAYS)]
        used = {d for x in windows for d in x}
        reason = (
            "not_all_main_sample_days"
            if not main.issuperset(w)
            else "bybit_file_missing"
            if not available.issuperset(w)
            else "overlaps_accepted_window"
            if used.intersection(w)
            else None
        )
        attempts.append({"attempt": k + 1, "start": w[0], "rejected": reason})
        if reason is None:
            windows.append(w)
            if len(windows) == N_WINDOWS:
                break
    return windows, attempts


def select(rng: np.random.Generator, terc: pd.Series, candidates: list[str]) -> dict[str, Any]:
    groups = {t: [c for c in candidates if terc[c] == t] for t in TERCILES}
    initial: dict[str, list[str]] = {}
    for t in TERCILES:
        initial[t] = [str(c) for c in rng.choice(np.array(groups[t]), PER_TERCILE, replace=False)]
    coins: list[dict[str, Any]] = []
    replacements: list[dict[str, Any]] = []
    for t in TERCILES:
        tried, queue = list(initial[t]), list(initial[t])
        while queue:
            c = queue.pop(0)
            days, available = f1.main_days(c), bybit_days(c)
            windows, attempts = draw_windows(rng, days, available)
            info = {
                "symbol": c,
                "tercile": t,
                "main_days": len(days),
                "bybit_days_listed": len(available),
                "window_attempts": attempts,
            }
            if len(windows) == N_WINDOWS:
                info["windows"] = [
                    {
                        "index": k,
                        "start": w[0],
                        "end": w[-1],
                        "days": w,
                        "warmup_days": w[:WARMUP_DAYS],
                        "evaluation_days": w[WARMUP_DAYS:],
                    }
                    for k, w in enumerate(windows)
                ]
                coins.append(info)
                continue
            rest = [x for x in groups[t] if x not in tried]
            new = rest[int(rng.integers(len(rest)))] if rest else None
            replacements.append({**info, "windows_found": windows, "replacement": new})
            if new is not None:
                tried.append(new)
                queue.insert(0, new)
    return {
        "candidates_by_tercile": groups,
        "initial_draw": initial,
        "coins": coins,
        "replacements": replacements,
    }


def head_length(url: str, retries: int = 6) -> int:
    """Content-Length from a paced HEAD request, with exponential back-off."""
    attempt = 0
    while True:
        bud.THROTTLE.wait()
        try:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=30) as response:
                return int(response.headers["Content-Length"])
        except Exception:
            attempt += 1
            if attempt >= retries:
                raise
            time.sleep(2.0 ** (attempt - 1))


def minute_bars(trades: pd.DataFrame, day: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """UTC-minute OHLC, volume, taker-buy volume and trade count of one day's trades."""
    ascending = bool(trades["timestamp"].is_monotonic_increasing)
    t = trades.sort_values("timestamp", kind="stable")
    sec = (np.floor(t["timestamp"].to_numpy() / 60.0) * 60.0).astype("int64")
    minute = pd.DatetimeIndex(pd.to_datetime(sec, unit="s"), name="open_time")
    start = pd.Timestamp(day)
    inside = np.asarray((minute >= start) & (minute < start + pd.Timedelta(days=1)))
    t, minute = t[inside], minute[inside]
    buy = np.asarray(t["side"] == "Buy")
    sell = np.asarray(t["side"] == "Sell")
    size = t["size"].to_numpy()
    g = pd.DataFrame(
        {"price": t["price"].to_numpy(), "size": size, "buy_size": np.where(buy, size, 0.0)},
        index=minute,
    )
    bars = g.groupby(level="open_time", sort=True).agg(
        open=("price", "first"),
        high=("price", "max"),
        low=("price", "min"),
        close=("price", "last"),
        volume=("size", "sum"),
        taker_buy_volume=("buy_size", "sum"),
        trades=("price", "size"),
    )
    bars = bars.astype("float64").reset_index()
    tick = t["tickDirection"]
    table = pd.crosstab(t["side"], tick)
    info: dict[str, Any] = {
        "rows": len(trades),
        "rows_outside_day": int((~inside).sum()),
        "minutes": len(bars),
        "ascending_in_file": ascending,
        "symbols_in_file": sorted(str(s) for s in trades["symbol"].dropna().unique()),
        "first_trade_utc": str(pd.to_datetime(t["timestamp"].min(), unit="s")),
        "last_trade_utc": str(pd.to_datetime(t["timestamp"].max(), unit="s")),
        "rpi_trades": int((t["RPI"] == 1).sum()) if "RPI" in t.columns else None,
        "buy_trades": int(buy.sum()),
        "buy_plus_or_zeroplus": int((buy & np.asarray(tick.isin(BUY_TICKS))).sum()),
        "sell_trades": int(sell.sum()),
        "sell_minus_or_zerominus": int((sell & np.asarray(tick.isin(SELL_TICKS))).sum()),
        "side_tick_counts": {
            str(s): {str(k): int(v) for k, v in row.items() if v} for s, row in table.iterrows()
        },
    }
    return bars, info


def fetch_day(symbol: str, day: str) -> dict[str, Any]:
    url = f"{BASE_URL}{symbol}/{symbol}{day}.csv.gz"
    payload = bud._get(url, timeout=60)
    rec: dict[str, Any] = {
        "url": url,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
    }
    trades = pd.read_csv(
        io.BytesIO(payload), compression="gzip", usecols=lambda c: c in DTYPES, dtype=DTYPES
    )
    del payload
    bars, info = minute_bars(trades, day)
    rec.update(info)
    path = OUT_DIR / symbol / f"{day}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    bars[[*ob.MINUTE_COLS, "trades"]].to_parquet(tmp, index=False)
    tmp.replace(path)
    return rec


def tick_check_by_coin(downloads: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, dict[str, Any]] = {}
    for key, r in downloads.items():
        o = out.setdefault(key.split(":")[0], {"days": 0, "bp": 0, "b": 0, "sm": 0, "s": 0})
        o["days"] += 1
        o["bp"] += r["buy_plus_or_zeroplus"]
        o["b"] += r["buy_trades"]
        o["sm"] += r["sell_minus_or_zerominus"]
        o["s"] += r["sell_trades"]
    return {
        c: {
            "days": o["days"],
            "buy_share_plus_or_zeroplus": o["bp"] / o["b"],
            "sell_share_minus_or_zerominus": o["sm"] / o["s"],
        }
        for c, o in out.items()
    }


def _write(res: dict[str, Any]) -> None:
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    tmp = RESULT.with_name(RESULT.name + ".tmp")
    with tmp.open("w") as f:
        json.dump(res, f, indent=1)
    tmp.replace(RESULT)


def main() -> None:
    t0 = time.time()
    old = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    previous = old.get("downloads", {})
    coins = test_coins()
    liq = liquidity(coins)
    terc = r5.tertiles(liq)
    print(f"liquidity of {len(coins)} test coins {time.time() - t0:.0f}s", flush=True)
    dirs = {x[:-1] for x in _links("") if x.endswith("/")}
    candidates = [c for c in coins if c in dirs]
    sel = select(np.random.default_rng(SEED), terc, candidates)
    files = [
        {
            "symbol": c["symbol"],
            "day": d,
            "window": w["index"],
            "role": "warmup" if d in w["warmup_days"] else "evaluation",
            "url": f"{BASE_URL}{c['symbol']}/{c['symbol']}{d}.csv.gz",
        }
        for c in sel["coins"]
        for w in c["windows"]
        for d in w["days"]
    ]
    if max(f["day"] for f in files) > LAST_DAY:
        raise ValueError("a selected day is after the freeze cutoff")
    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        sizes = list(pool.map(head_length, [f["url"] for f in files]))
    for f, n in zip(files, sizes, strict=True):
        f["content_length"] = n
    total = sum(sizes)
    print(f"{len(files)} files selected, total Content-Length {total} bytes", flush=True)
    res: dict[str, Any] = {
        "spec": SPEC,
        "seed": SEED,
        "liquidity_variable": "report5 B3 liquidity_median_daily_quote_volume",
        "liquidity": {c: float(v) for c, v in liq.items()},
        "liquidity_tercile": {c: str(v) for c, v in terc.items()},
        "tercile_ranges": {
            t: [float(liq[terc == t].min()), float(liq[terc == t].max())] for t in TERCILES
        },
        "liquidity_check": liquidity_check(liq),
        "bybit_directories": len(dirs),
        "candidates": candidates,
        **sel,
        "files": files,
        "total_content_length": total,
        "status": "downloading",
        "downloads": {},
        "download_failures": {},
        "choices": CHOICES,
    }
    if total > SIZE_CAP_BYTES:
        res["status"] = "stopped before downloading: total Content-Length above 15 GB"
        _write(res)
        raise SystemExit(f"stopped: {total} bytes selected, above the 15 GB cap; see {RESULT}")
    todo = []
    for f in files:
        key = f"{f['symbol']}:{f['day']}"
        if (OUT_DIR / f["symbol"] / f"{f['day']}.parquet").exists() and key in previous:
            res["downloads"][key] = previous[key]
        else:
            todo.append(f)
    print(f"{len(files) - len(todo)} days already stored, {len(todo)} to download", flush=True)
    _write(res)
    done_bytes = 0
    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        futures = {pool.submit(fetch_day, f["symbol"], f["day"]): f for f in todo}
        for k, fut in enumerate(as_completed(futures), 1):
            f = futures[fut]
            key = f"{f['symbol']}:{f['day']}"
            try:
                res["downloads"][key] = fut.result()
                done_bytes += res["downloads"][key]["bytes"]
            except Exception as exc:  # noqa: BLE001  (a failed file is recorded in the result file)
                res["download_failures"][key] = f"{type(exc).__name__}: {exc}"[:200]
            _write(res)
            print(
                k,
                key,
                "failed" if key in res["download_failures"] else "ok",
                f"{done_bytes / 1e9:.2f} GB",
                f"{time.time() - t0:.0f}s",
                flush=True,
            )
    keys = [f"{f['symbol']}:{f['day']}" for f in files]
    res["downloads"] = {k: res["downloads"][k] for k in keys if k in res["downloads"]}
    dl = res["downloads"].values()
    res["totals"] = {
        "files_selected": len(files),
        "files_stored": len(res["downloads"]),
        "files_failed": len(res["download_failures"]),
        "bytes": sum(r["bytes"] for r in dl),
        "trade_rows": sum(r["rows"] for r in dl),
        "minute_rows": sum(r["minutes"] for r in dl),
        "rows_outside_day": sum(r["rows_outside_day"] for r in dl),
        "content_length_mismatches": [
            f"{f['symbol']}:{f['day']}"
            for f in files
            if f"{f['symbol']}:{f['day']}" in res["downloads"]
            and res["downloads"][f"{f['symbol']}:{f['day']}"]["bytes"] != f["content_length"]
        ],
    }
    res["tick_check_by_coin"] = tick_check_by_coin(res["downloads"])
    res["status"] = "complete" if not res["download_failures"] else "incomplete"
    res["generated_utc"] = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    _write(res)
    print("totals", res["totals"])
    print("written", RESULT)


if __name__ == "__main__":
    main()
