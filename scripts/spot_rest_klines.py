"""Binance REST minute klines for 12 symbols: data/spot/<SYMBOL>.csv (used only by part A9 of orderflow.report4).

BinanceDownloader is copied verbatim from data_processing/data_processor.py of the research repository, in which
the CSV files in data/spot/ were produced; the exact invocation was not recorded (README, Data).  run() also
downloads USDT-margined futures klines and funding rates for the same symbols, which the paper does not use.
SYMBOLS is the research repository's portfolio_system.data_bundle.DEFAULT_SYMBOLS.

Usage: python scripts/spot_rest_klines.py [--start 2021-01-01] [--end YYYY-MM-DD]
"""

import argparse
import json
import os
import time
import urllib.request
from datetime import datetime, timezone

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
SPOT_DIR = os.path.join(DATA_DIR, "spot")
FUTURES_DIR = os.path.join(DATA_DIR, "futures")
FUNDING_DIR = os.path.join(DATA_DIR, "funding")
DOWNLOAD_PROGRESS_PATH = os.path.join(DATA_DIR, "download_progress.json")

SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "BNBUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "ADAUSDT",
    "DOGEUSDT",
    "TRXUSDT",
    "DOTUSDT",
    "LTCUSDT",
    "LINKUSDT",
    "AVAXUSDT",
]


def ensure_directories():
    for directory in [DATA_DIR, SPOT_DIR, FUTURES_DIR, FUNDING_DIR]:
        os.makedirs(directory, exist_ok=True)


class BinanceDownloader:
    BASE_URL_SPOT = "https://api.binance.com/api/v3/klines"
    BASE_URL_FUTURES = "https://fapi.binance.com/fapi/v1/klines"
    BASE_URL_FUNDING = "https://fapi.binance.com/fapi/v1/fundingRate"

    def __init__(
        self,
        flush_interval_batches: int = 5,
        progress_save_interval: float = 5.0,
        max_consecutive_errors: int = 5,
    ):
        ensure_directories()
        self.flush_interval_batches = max(1, int(flush_interval_batches))
        self.progress_save_interval = max(1.0, float(progress_save_interval))
        # A delisted symbol or a persistent network failure must abort instead
        # of spinning forever in the retry loop.
        self.max_consecutive_errors = max(1, int(max_consecutive_errors))
        self.progress_state = self._load_progress_state()
        self._last_progress_save = 0.0

    def _load_progress_state(self):
        if not os.path.exists(DOWNLOAD_PROGRESS_PATH):
            return {}
        try:
            with open(DOWNLOAD_PROGRESS_PATH, encoding="utf-8") as file_obj:
                payload = json.load(file_obj)
            if isinstance(payload, dict):
                return payload
        except Exception as exc:
            print(f"  Warning: failed to read download progress file: {exc}")
        return {}

    def _save_progress_state(self, force: bool = False):
        now = time.time()
        if not force and (now - self._last_progress_save) < self.progress_save_interval:
            return
        temp_path = DOWNLOAD_PROGRESS_PATH + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as file_obj:
            json.dump(self.progress_state, file_obj, ensure_ascii=False, indent=2)
        os.replace(temp_path, DOWNLOAD_PROGRESS_PATH)
        self._last_progress_save = now

    def _progress_key(self, symbol, data_type):
        return f"{data_type}:{symbol}"

    def _inspect_existing_file(self, filepath):
        if not os.path.exists(filepath):
            return None
        try:
            current = pd.read_csv(filepath, usecols=["timestamp"])
            if current.empty:
                return None
            # ISO8601 parses each element individually, tolerating the funding
            # file's mix of full timestamps and midnight date-only rows.
            current["timestamp"] = pd.to_datetime(
                current["timestamp"].astype(str).str.split(".").str[0], format="ISO8601"
            )
            last_dt = current["timestamp"].iloc[-1]
            return {
                "rows": len(current),
                "last_dt": last_dt,
                "last_ts": int(last_dt.timestamp() * 1000),
            }
        except Exception as exc:
            print(f"    Warning: failed to inspect existing file {filepath}: {exc}")
            return None

    def _describe_resume_point(self, symbol, data_type, existing_info, start_ts):
        if existing_info is None:
            print(
                f"  {symbol} {data_type}: no local file, starting from {datetime.fromtimestamp(start_ts / 1000):%Y-%m-%d %H:%M}"
            )
            return
        print(
            f"  {symbol} {data_type}: detected existing file with {existing_info['rows']} rows, "
            f"resuming from {existing_info['last_dt']:%Y-%m-%d %H:%M}"
        )

    def _update_progress(
        self, symbol, data_type, filepath, start_ts, end_ts, current_ts, rows_saved, status
    ):
        key = self._progress_key(symbol, data_type)
        self.progress_state[key] = {
            "symbol": symbol,
            "data_type": data_type,
            "file_path": filepath,
            "start_ts": int(start_ts),
            "end_ts": int(end_ts),
            "last_ts": int(current_ts),
            "rows_saved": int(rows_saved),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "status": status,
        }
        self._save_progress_state(force=False)

    def _print_chunk_progress(
        self, symbol, data_type, start_ts, current_ts, end_ts, rows_saved, batch_rows
    ):
        covered = max(0, min(current_ts, end_ts) - start_ts)
        total = max(end_ts - start_ts, 1)
        progress = covered / total
        print(
            f"    {symbol} {data_type}: +{batch_rows} rows saved | "
            f"through {datetime.fromtimestamp(min(current_ts, end_ts) / 1000):%Y-%m-%d %H:%M} | "
            f"total_rows={rows_saved} | progress={progress:.2%}"
        )

    def fetch_data(self, symbol, start_ts, end_ts, data_type="futures"):
        url_base = self.BASE_URL_FUTURES if data_type == "futures" else self.BASE_URL_SPOT
        current_start = start_ts
        interval = "1m"
        limit = 1000
        consecutive_errors = 0

        while current_start < end_ts:
            params = f"?symbol={symbol}&interval={interval}&startTime={current_start}&endTime={end_ts}&limit={limit}"
            url = url_base + params
            try:
                with urllib.request.urlopen(url, timeout=10) as response:
                    if response.status != 200:
                        raise RuntimeError(f"HTTP {response.status}")
                    payload = json.loads(response.read().decode())
            except Exception as exc:
                consecutive_errors += 1
                print(
                    f"    Error downloading {symbol} {data_type}: {exc} "
                    f"({consecutive_errors}/{self.max_consecutive_errors})"
                )
                if consecutive_errors >= self.max_consecutive_errors:
                    raise RuntimeError(
                        f"{symbol} {data_type}: {consecutive_errors} consecutive "
                        f"download failures; aborting instead of retrying forever."
                    ) from exc
                time.sleep(2)
                continue

            consecutive_errors = 0
            if not payload:
                break

            current_start = payload[-1][0] + 60000
            yield payload
            time.sleep(0.05)

    def process_and_save(self, raw_data, filepath, mode="w"):
        if not raw_data:
            return 0, None
        df = pd.DataFrame(
            raw_data,
            columns=[
                "open_time",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "close_time",
                "qav",
                "num_trades",
                "taker_base_vol",
                "taker_quote_vol",
                "ignore",
            ],
        )
        for column in ["open", "high", "low", "close", "volume"]:
            df[column] = pd.to_numeric(df[column], errors="coerce")
        df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")
        final_df = df[["timestamp", "open", "high", "low", "close", "volume"]].set_index(
            "timestamp"
        )
        final_df.to_csv(filepath, mode=mode, header=(mode == "w"))
        return len(final_df), final_df.index[-1]

    def _download_symbol(self, symbol, data_type, base_dir, start_ts, end_ts):
        path = os.path.join(base_dir, f"{symbol}.csv")
        existing_info = self._inspect_existing_file(path)
        self._describe_resume_point(symbol, data_type, existing_info, start_ts)

        current_start_ts = start_ts
        rows_saved = 0
        write_mode = "w"
        if existing_info is not None:
            current_start_ts = existing_info["last_ts"] + 60000
            rows_saved = existing_info["rows"]
            write_mode = "a"

        if current_start_ts >= end_ts - 60000:
            print(f"  {symbol} {data_type}: already up to date.")
            self._update_progress(
                symbol, data_type, path, start_ts, end_ts, end_ts, rows_saved, "completed"
            )
            return

        pending_batches = []
        last_saved_ts = current_start_ts
        for batch_idx, payload in enumerate(
            self.fetch_data(symbol, current_start_ts, end_ts, data_type), start=1
        ):
            pending_batches.extend(payload)
            last_saved_ts = payload[-1][0]
            should_flush = batch_idx % self.flush_interval_batches == 0
            if should_flush:
                saved_rows, saved_dt = self.process_and_save(pending_batches, path, mode=write_mode)
                if saved_rows > 0:
                    rows_saved += saved_rows
                    write_mode = "a"
                    pending_batches = []
                    saved_ts = int(saved_dt.timestamp() * 1000)
                    self._print_chunk_progress(
                        symbol, data_type, start_ts, saved_ts, end_ts, rows_saved, saved_rows
                    )
                    self._update_progress(
                        symbol,
                        data_type,
                        path,
                        start_ts,
                        end_ts,
                        saved_ts,
                        rows_saved,
                        "downloading",
                    )

        if pending_batches:
            saved_rows, saved_dt = self.process_and_save(pending_batches, path, mode=write_mode)
            if saved_rows > 0:
                rows_saved += saved_rows
                saved_ts = int(saved_dt.timestamp() * 1000)
                self._print_chunk_progress(
                    symbol, data_type, start_ts, saved_ts, end_ts, rows_saved, saved_rows
                )
                self._update_progress(
                    symbol, data_type, path, start_ts, end_ts, saved_ts, rows_saved, "downloading"
                )
                last_saved_ts = saved_ts

        final_ts = max(last_saved_ts, current_start_ts)
        self._update_progress(
            symbol, data_type, path, start_ts, end_ts, final_ts, rows_saved, "completed"
        )
        print(f"  {symbol} {data_type}: completed, total_rows={rows_saved}")

    def fetch_funding(self, symbol, start_ts, end_ts):
        """Page through the USDT-M funding-rate history for one symbol."""
        current_start = start_ts
        limit = 1000
        consecutive_errors = 0
        while current_start < end_ts:
            params = f"?symbol={symbol}&startTime={current_start}&endTime={end_ts}&limit={limit}"
            url = self.BASE_URL_FUNDING + params
            try:
                with urllib.request.urlopen(url, timeout=10) as response:
                    if response.status != 200:
                        raise RuntimeError(f"HTTP {response.status}")
                    payload = json.loads(response.read().decode())
            except Exception as exc:
                consecutive_errors += 1
                print(
                    f"    Error downloading {symbol} funding: {exc} "
                    f"({consecutive_errors}/{self.max_consecutive_errors})"
                )
                if consecutive_errors >= self.max_consecutive_errors:
                    raise RuntimeError(
                        f"{symbol} funding: {consecutive_errors} consecutive "
                        f"download failures; aborting instead of retrying forever."
                    ) from exc
                time.sleep(2)
                continue

            consecutive_errors = 0
            if not payload:
                break

            current_start = int(payload[-1]["fundingTime"]) + 1
            yield payload
            time.sleep(0.05)

    def _download_symbol_funding(self, symbol, start_ts, end_ts):
        path = os.path.join(FUNDING_DIR, f"{symbol}.csv")
        existing_info = self._inspect_existing_file(path)
        self._describe_resume_point(symbol, "funding", existing_info, start_ts)

        current_start_ts = start_ts
        rows_saved = 0
        write_mode = "w"
        if existing_info is not None:
            current_start_ts = existing_info["last_ts"] + 1
            rows_saved = existing_info["rows"]
            write_mode = "a"

        if current_start_ts >= end_ts:
            print(f"  {symbol} funding: already up to date.")
            return

        pending_rows = []
        for payload in self.fetch_funding(symbol, current_start_ts, end_ts):
            for event in payload:
                # Floor to the second: Binance adds a few-ms offset to snapshot
                # times, and mixing ms / no-ms rows breaks date parsing later.
                pending_rows.append(
                    {
                        "timestamp": pd.to_datetime(int(event["fundingTime"]), unit="ms").floor(
                            "s"
                        ),
                        "funding_rate": float(event["fundingRate"]),
                    }
                )
            if len(pending_rows) >= 5000:
                frame = pd.DataFrame(pending_rows).set_index("timestamp")
                frame.to_csv(
                    path,
                    mode=write_mode,
                    header=(write_mode == "w"),
                    date_format="%Y-%m-%d %H:%M:%S",
                )
                rows_saved += len(frame)
                write_mode = "a"
                pending_rows = []

        if pending_rows:
            frame = pd.DataFrame(pending_rows).set_index("timestamp")
            # Explicit date_format keeps midnight rows as full timestamps so
            # the file never mixes date-only and datetime strings.
            frame.to_csv(
                path, mode=write_mode, header=(write_mode == "w"), date_format="%Y-%m-%d %H:%M:%S"
            )
            rows_saved += len(frame)

        print(f"  {symbol} funding: completed, total_rows={rows_saved}")

    def run(self, start_date="2021-01-01", end_date=None):
        # Anchor the download range in UTC: bar timestamps are UTC and daily
        # bars are resampled on UTC midnight, so the range must not depend on
        # the machine's local timezone.
        start_dt = pd.Timestamp(start_date).tz_localize("UTC").to_pydatetime()
        if end_date is None:
            end_dt = datetime.now(timezone.utc)
        else:
            end_dt = min(
                pd.Timestamp(end_date).tz_localize("UTC").to_pydatetime(),
                datetime.now(timezone.utc),
            )
        start_ts = int(start_dt.timestamp() * 1000)
        end_ts = int(end_dt.timestamp() * 1000)

        print("\n=== [1/2] Downloading Data ===")
        for symbol in SYMBOLS:
            for data_type, base_dir in [("spot", SPOT_DIR), ("futures", FUTURES_DIR)]:
                self._download_symbol(symbol, data_type, base_dir, start_ts, end_ts)
            self._download_symbol_funding(symbol, start_ts, end_ts)
        self._save_progress_state(force=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default=None)
    args = parser.parse_args()
    ensure_directories()
    BinanceDownloader().run(start_date=args.start, end_date=args.end)


if __name__ == "__main__":
    main()
