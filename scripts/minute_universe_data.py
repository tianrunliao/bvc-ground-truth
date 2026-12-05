"""One-minute bars (with trade count and taker volume) for the point-in-time
top-N USDT-M perpetual universe, from Binance's public archive.

Universe: each day, the top ``--top-n`` names by trailing 30-day mean quote
volume among names listed at least 90 days (``broad_universe_data.volume_ranks``,
which uses only information known at each day's close), after removing the
perpetuals whose underlying is not a crypto asset (``TRADFI_EXCLUDED``), so the
ranking rolls down past them. For every month in which a name is in the
universe, that month's and the previous month's 1m file is fetched (the
previous month gives look-back history).

The freeze cutoff of ``broad_universe_data`` (last month 2026-08) is kept:
nothing after 2026-08-31 is fetched, so the post-cutoff window stays sealed as
the out-of-sample test of the research plan.

Raw archives go to data/minute_um/raw/<SYM>/, each checked against the
archive's .CHECKSUM (sha256). Parquet copies (zstd) go to
data/minute_um/parquet/<SYM>/<YYYY-MM>.parquet with UTC timestamps and the
columns open, high, low, close, volume, quote_volume, count,
taker_buy_volume, taker_buy_quote_volume.

Usage::

    python scripts/minute_universe_data.py plan --top-n 30
    python scripts/minute_universe_data.py download --top-n 30 --limit 5   # trial
    python scripts/minute_universe_data.py download --top-n 30 --file-threads 4 --rate 8
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import broad_universe_data as bud  # noqa: E402

OUT_DIR = ROOT / "data" / "minute_um"
RAW_DIR = OUT_DIR / "raw"
PQ_DIR = OUT_DIR / "parquet"
FIRST_UNIVERSE_DAY = pd.Timestamp("2021-02-01")
COLS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]

# Perpetuals on non-crypto underlyings (research plan, pending item 13, fixed on
# 2026-11-30 before the corrected universe was ranked): equities (including the
# SpaceX pre-IPO contract, which converts to the listed share), ETFs, commodities,
# and gold-backed tokens. Classified by hand from contract names, checked against
# Binance listing announcements where the name was ambiguous (DRAM = Roundhill
# Memory ETF, SPCX = SpaceX; OPN and BSB are crypto tokens and stay). The review
# covered every name that ranks within the top REVIEWED_DEPTH before exclusion;
# ``member_ranks`` refuses to return a universe containing an unreviewed name.
TRADFI_EXCLUDED = (
    # commodities and gold-backed tokens
    "XAUUSDT",
    "XAGUSDT",
    "CLUSDT",
    "BZUSDT",
    "PAXGUSDT",
    # single equities
    "TSLAUSDT",
    "INTCUSDT",
    "CRCLUSDT",
    "MSTRUSDT",
    "GOOGLUSDT",
    "NVDAUSDT",
    "MUUSDT",
    "SNDKUSDT",
    "AMDUSDT",
    "MRVLUSDT",
    "NBISUSDT",
    "SKHYNIXUSDT",
    "SAMSUNGUSDT",
    "SPCXUSDT",
    # exchange-traded funds
    "EWYUSDT",
    "QQQUSDT",
    "SOXLUSDT",
    "DRAMUSDT",
)
REVIEWED_DEPTH = 60


def member_ranks(klines: dict[str, pd.DataFrame], top_n: int) -> pd.DataFrame:
    """Point-in-time universe (date x symbol booleans) with TRADFI_EXCLUDED removed
    before ranking."""
    reviewed = (
        bud.volume_ranks(klines).loc[FIRST_UNIVERSE_DAY : bud.LAST_DAY].min() <= REVIEWED_DEPTH
    )
    crypto = {s: df for s, df in klines.items() if s not in TRADFI_EXCLUDED}
    member = (bud.volume_ranks(crypto) <= top_n).loc[FIRST_UNIVERSE_DAY : bud.LAST_DAY]
    entered = member.columns[member.any(axis=0)]
    unreviewed = [s for s in entered if not reviewed.get(s, False)]
    if unreviewed:
        raise ValueError(
            f"names enter the top {top_n} without having been reviewed for "
            f"TRADFI_EXCLUDED: {unreviewed}"
        )
    return member


def needed_months(top_n: int) -> pd.DataFrame:
    klines = bud.load_klines()
    member = member_ranks(klines, top_n)
    rows: set[tuple[str, str]] = set()
    for symbol in member.columns[member.any(axis=0)]:
        months = pd.PeriodIndex(member.index[member[symbol]], freq="M").unique()
        for month in months:
            for m in (month - 1, month):
                if str(m) <= bud.LAST_MONTH:
                    rows.add((symbol, str(m)))
    plan = pd.DataFrame(sorted(rows), columns=["symbol", "month"])
    summary = {
        "top_n": top_n,
        "universe_days": [str(member.index.min().date()), str(member.index.max().date())],
        "n_symbols": int(plan["symbol"].nunique()),
        "n_symbol_days_in_universe": int(member.values.sum()),
        "n_symbol_months": len(plan),
        "last_month": bud.LAST_MONTH,
        "excluded_tradfi": list(TRADFI_EXCLUDED),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plan.to_csv(OUT_DIR / f"plan_top{top_n}.csv", index=False)
    member.to_csv(OUT_DIR / f"membership_top{top_n}.csv")
    with (OUT_DIR / f"plan_top{top_n}.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1), flush=True)
    return plan


def _to_parquet(zip_path: Path, pq_path: Path) -> int:
    with zipfile.ZipFile(zip_path) as archive:
        text = archive.read(archive.namelist()[0]).decode()
    df = pd.read_csv(io.StringIO(text), header=0 if not text[:1].isdigit() else None)
    df = df.iloc[:, : len(COLS)]
    df.columns = COLS[: df.shape[1]]
    out = pd.DataFrame({"open_time": pd.to_datetime(bud._to_datetime(df["open_time"]), utc=True)})
    for col in [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "taker_buy_volume",
        "taker_buy_quote_volume",
    ]:
        out[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    out["count"] = pd.to_numeric(df["count"], errors="coerce").astype("Int64")
    out = out.drop_duplicates("open_time").sort_values("open_time")
    pq_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = pq_path.with_name(pq_path.name + ".tmp")
    out.to_parquet(tmp, compression="zstd", index=False)
    tmp.replace(pq_path)
    return len(out)


def fetch_one(item: tuple[str, str]) -> dict[str, Any]:
    symbol, month = item
    key = f"data/futures/um/monthly/klines/{symbol}/1m/{symbol}-1m-{month}.zip"
    zip_path = RAW_DIR / symbol / f"{symbol}-1m-{month}.zip"
    pq_path = PQ_DIR / symbol / f"{month}.parquet"
    if pq_path.exists() and zip_path.exists():
        return {"symbol": symbol, "month": month, "status": "cached"}
    try:
        if not (zip_path.exists() and zip_path.stat().st_size > 0):
            payload = bud._get(bud.FILE_URL + key)
            expected = bud._get(bud.FILE_URL + key + ".CHECKSUM").decode().split()[0]
            actual = hashlib.sha256(payload).hexdigest()
            if actual != expected:
                return {"symbol": symbol, "month": month, "status": "checksum_mismatch"}
            zip_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = zip_path.with_name(zip_path.name + ".tmp")
            with tmp.open("wb") as f:
                f.write(payload)
            tmp.replace(zip_path)
        rows = _to_parquet(zip_path, pq_path)
        return {"symbol": symbol, "month": month, "status": "ok", "rows": rows}
    except Exception as exc:  # noqa: BLE001  (404 for months the archive lacks, network errors)
        return {
            "symbol": symbol,
            "month": month,
            "status": f"error: {type(exc).__name__}: {exc}"[:200],
        }


def download(top_n: int, file_threads: int, limit: int | None) -> None:
    plan_path = OUT_DIR / f"plan_top{top_n}.csv"
    plan = pd.read_csv(plan_path) if plan_path.exists() else needed_months(top_n)
    items = cast(list[tuple[str, str]], list(plan.itertuples(index=False, name=None)))
    if limit:
        items = items[:limit]
    t0 = time.time()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=file_threads) as pool:
        for k, res in enumerate(pool.map(fetch_one, items), start=1):
            results.append(res)
            if k % 100 == 0 or k == len(items):
                bad = sum(r["status"] not in ("ok", "cached") for r in results)
                print(
                    f"{k}/{len(items)} files, {bad} problems, {time.time() - t0:.0f}s", flush=True
                )
    log = pd.DataFrame(results)
    log.to_csv(OUT_DIR / f"download_log_top{top_n}.csv", index=False)
    counts = log["status"].str.split(":").str[0].value_counts().to_dict()
    print("status counts:", counts, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["plan", "download"])
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--file-threads", type=int, default=4)
    parser.add_argument("--rate", type=float, default=8.0, help="max requests per second")
    parser.add_argument(
        "--limit", type=int, default=None, help="only the first N files (trial run)"
    )
    args = parser.parse_args()
    bud.THROTTLE.interval = 1.0 / args.rate
    if args.command == "plan":
        needed_months(args.top_n)
    else:
        download(args.top_n, args.file_threads, args.limit)


if __name__ == "__main__":
    main()
