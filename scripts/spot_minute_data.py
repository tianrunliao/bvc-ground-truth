"""One-minute spot klines (with trade count and taker volume) for the five coins of
Easley, O'Hara, Yang and Zhang (BTC, ETH, SOL, XRP, ADA against USDT), January 2021
to July 2023, from Binance's public archive (spec A16, ideas/06 FRL letter).

Each monthly archive is checked against its .CHECKSUM (sha256) in memory, converted
with ``minute_universe_data._to_parquet`` (same columns as the perpetual files), then
rewritten losslessly with zstd level 19, plain encoding of the float columns and
delta encoding of open_time and count, without dictionaries (on three test files 21-49%
smaller than the default zstd file; the rewrite is checked to read back identical), to
data/minute_spot/parquet/<SYM>/<YYYY-MM>.parquet, and the zip is deleted. The sha256 of every archive is kept in data/minute_spot/download_log.csv.

Usage::

    python3 -I scripts/spot_minute_data.py --limit 1     # trial
    python3 -I scripts/spot_minute_data.py
    python3 -I scripts/spot_minute_data.py --recompact   # rewrite existing files with the current settings
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import broad_universe_data as bud  # noqa: E402
import minute_universe_data as mud  # noqa: E402

OUT_DIR = os.path.join(ROOT, "data", "minute_spot")
TMP_DIR = os.path.join(OUT_DIR, "tmp")
PQ_DIR = os.path.join(OUT_DIR, "parquet")
COINS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT")
MONTHS = [str(p) for p in pd.period_range("2021-01", "2023-07", freq="M")]


def _compact(pq_path: str) -> None:
    df = pd.read_parquet(pq_path)
    enc = {c: "PLAIN" for c in df.columns if df[c].dtype == "float64"}
    enc.update({"open_time": "DELTA_BINARY_PACKED", "count": "DELTA_BINARY_PACKED"})
    pq.write_table(
        pa.Table.from_pandas(df, preserve_index=False),
        pq_path + ".tmp",
        compression="zstd",
        compression_level=19,
        use_dictionary=False,
        column_encoding=enc,
    )
    if not pd.read_parquet(pq_path + ".tmp").equals(df):
        os.remove(pq_path + ".tmp")
        raise ValueError("compacted parquet differs from the converted file")
    os.replace(pq_path + ".tmp", pq_path)


def fetch_one(item: tuple[str, str]) -> dict:
    symbol, month = item
    key = f"data/spot/monthly/klines/{symbol}/1m/{symbol}-1m-{month}.zip"
    pq_path = os.path.join(PQ_DIR, symbol, f"{month}.parquet")
    zip_path = os.path.join(TMP_DIR, f"{symbol}-1m-{month}.zip")
    if os.path.exists(pq_path):
        return {"symbol": symbol, "month": month, "status": "cached"}
    try:
        payload = bud._get(bud.FILE_URL + key)
        expected = bud._get(bud.FILE_URL + key + ".CHECKSUM").decode().split()[0]
        actual = hashlib.sha256(payload).hexdigest()
        if actual != expected:
            return {
                "symbol": symbol,
                "month": month,
                "status": "checksum_mismatch",
                "sha256": actual,
            }
        with open(zip_path, "wb") as f:
            f.write(payload)
        rows = mud._to_parquet(zip_path, pq_path)
        _compact(pq_path)
        return {
            "symbol": symbol,
            "month": month,
            "status": "ok",
            "rows": rows,
            "sha256": actual,
            "zip_bytes": len(payload),
            "parquet_bytes": os.path.getsize(pq_path),
        }
    except Exception as exc:  # noqa: BLE001  (404 for months the archive lacks, network errors)
        if os.path.exists(pq_path):  # a half-done file must not count as cached on the next run
            os.remove(pq_path)
        return {
            "symbol": symbol,
            "month": month,
            "status": f"error: {type(exc).__name__}: {exc}"[:200],
        }
    finally:
        if os.path.exists(zip_path):
            os.remove(zip_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--file-threads", type=int, default=4)
    parser.add_argument("--rate", type=float, default=8.0, help="max requests per second")
    parser.add_argument(
        "--limit", type=int, default=None, help="only the first N files (trial run)"
    )
    parser.add_argument(
        "--recompact",
        action="store_true",
        help="rewrite existing parquet files with the current settings",
    )
    args = parser.parse_args()
    if args.recompact:
        log_path = os.path.join(OUT_DIR, "download_log.csv")
        log = pd.read_csv(log_path)
        for i, r in log.iterrows():
            path = os.path.join(PQ_DIR, r["symbol"], f"{r['month']}.parquet")
            _compact(path)
            log.loc[i, "parquet_bytes"] = os.path.getsize(path)
        log.to_csv(log_path, index=False)
        print(
            f"recompacted {len(log)} files, {log['parquet_bytes'].sum() / 1e6:.1f} MB", flush=True
        )
        return
    bud.THROTTLE.interval = 1.0 / args.rate
    os.makedirs(TMP_DIR, exist_ok=True)
    items = [(c, m) for c in COINS for m in MONTHS][: args.limit]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.file_threads) as pool:
        results = list(pool.map(fetch_one, items))
    log_path = os.path.join(OUT_DIR, "download_log.csv")
    log = pd.DataFrame(results)
    log = log[log["status"] != "cached"]  # keep the earlier row (with its sha256) for cached files
    if os.path.exists(log_path):
        old = pd.read_csv(log_path)
        log = pd.concat(
            [
                old[
                    ~old.set_index(["symbol", "month"]).index.isin(
                        log.set_index(["symbol", "month"]).index
                    )
                ],
                log,
            ]
        )
    log.sort_values(["symbol", "month"]).to_csv(log_path, index=False)
    counts = pd.Series([r["status"].split(":")[0] for r in results]).value_counts().to_dict()
    print(f"{len(items)} files in {time.time() - t0:.0f}s, status counts: {counts}", flush=True)
    if not os.listdir(TMP_DIR):
        os.rmdir(TMP_DIR)


if __name__ == "__main__":
    main()
