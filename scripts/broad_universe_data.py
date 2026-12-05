"""Point-in-time broad-universe data from Binance's public archive (data.binance.vision).

The shipped universe is 12 names chosen in late 2025 as the largest by
volume "in recent years" - a hindsight criterion.  To test the funding
hypothesis without it, this module downloads, for every USDT-margined
perpetual the archive has ever listed (delisted names included), the monthly
daily-kline files (open/high/low/close/volume/quote volume) and the monthly
funding-rate files, capped at the freeze cutoff (last month 2026-08).

The trading API (fapi) is not used; the archive is a public static bucket.
Files are cached under ``data/broad_universe/raw`` and a hash manifest is
written to ``data/broad_universe/manifest.json``.

Usage::

    python scripts/broad_universe_data.py download --cached-listing --file-threads 4 --rate 8
    python scripts/broad_universe_data.py build
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import re
import sys
import threading
import time
import urllib.request
import zipfile
from collections.abc import Callable, Hashable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar, cast

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def sha256(
    path: str | Path, chunk: int = 1 << 20
) -> str:  # = freeze_snapshot.sha256 of the research repository
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as file_obj:
        for block in iter(lambda: file_obj.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILE_URL = "https://data.binance.vision/"
OUT_DIR = ROOT / "data" / "broad_universe"
RAW_DIR = OUT_DIR / "raw"
FIRST_MONTH = "2020-12"
LAST_MONTH = "2026-08"  # freeze cutoff: nothing after 2026-08-31 is fetched
LAST_DAY = pd.Timestamp("2026-08-31")
TOP_N_FOR_FUNDING = 60  # funding is fetched for every name that ever ranks this high
LISTING_AGE_DAYS = 90
VOLUME_WINDOW = 30


class _Throttle:
    """Process-wide request pacing shared by all download threads.

    Requests are spaced to at most ``rate`` per second, and a refused
    connection (the network rejecting bursts) pauses every thread for
    ``cool_down`` seconds instead of retrying into the block.
    """

    def __init__(self, rate: float = 8.0, cool_down: float = 60.0) -> None:
        self.lock = threading.Lock()
        self.interval = 1.0 / rate
        self.cool_down_seconds = cool_down
        self.next_time = 0.0
        self.pause_until = 0.0

    def wait(self) -> None:
        with self.lock:
            start = max(time.time(), self.next_time, self.pause_until)
            self.next_time = start + self.interval
        time.sleep(max(0.0, start - time.time()))

    def back_off(self) -> None:
        with self.lock:
            self.pause_until = max(self.pause_until, time.time() + self.cool_down_seconds)


THROTTLE = _Throttle()


def _get(url: str, retries: int = 6, refused_retries: int = 10, timeout: int = 30) -> bytes:
    """Paced GET.  A refused connection triggers a shared cool-down (up to
    ``refused_retries`` times); other failures back off exponentially."""
    attempt = refused = 0
    while True:
        THROTTLE.wait()
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.read()
        except Exception as exc:
            if (
                isinstance(getattr(exc, "reason", None), ConnectionRefusedError)
                and refused < refused_retries
            ):
                refused += 1
                THROTTLE.back_off()
                continue
            attempt += 1
            if attempt >= retries:
                raise
            time.sleep(2.0 ** (attempt - 1))


_T = TypeVar("_T", bound=Hashable)
_R = TypeVar("_R")


def _map_collecting(
    fn: Callable[[_T], _R], items: Iterable[_T], threads: int
) -> tuple[dict[_T, _R], list[str]]:
    """Thread-map ``fn`` over ``items``; failures are retried once sequentially,
    and items that still fail are returned instead of aborting the download."""
    done = [0]

    def safe(item: _T) -> tuple[_T, _R | None, Exception | None]:
        result: tuple[_T, _R | None, Exception | None]
        try:
            result = (item, fn(item), None)
        except Exception as exc:  # noqa: BLE001  (failures are collected and reported)
            result = (item, None, exc)
        done[0] += 1
        return result

    with ThreadPoolExecutor(max_workers=threads) as pool:
        results = list(pool.map(safe, items))
    out: dict[_T, _R] = {}
    failed: list[str] = []
    for item, value, exc in results:
        if exc is None:
            out[item] = cast(_R, value)
            continue
        item, value, exc = safe(item)
        if exc is None:
            out[item] = cast(_R, value)
        else:
            failed.append(f"{item}: {exc}")
    return out, failed


def _list(prefix: str, delimiter: bool) -> list[str]:
    out, marker = [], ""
    while True:
        url = (
            f"{LIST_URL}?prefix={prefix}"
            + ("&delimiter=/" if delimiter else "")
            + (f"&marker={marker}" if marker else "")
        )
        text = _get(url).decode()
        if delimiter:
            items = re.findall(r"<CommonPrefixes><Prefix>([^<]*)</Prefix></CommonPrefixes>", text)
        else:
            items = re.findall(r"<Key>([^<]*)</Key>", text)
        out.extend(items)
        if "<IsTruncated>true</IsTruncated>" not in text:
            return out
        next_marker = re.search(r"<NextMarker>([^<]*)</NextMarker>", text)
        marker = next_marker.group(1) if next_marker else items[-1]


def usdt_perpetuals() -> list[str]:
    prefixes = _list("data/futures/um/monthly/klines/", delimiter=True)
    symbols = [p.rstrip("/").split("/")[-1] for p in prefixes]
    return sorted(s for s in symbols if s.endswith("USDT") and "_" not in s)


def _month_of(key: str) -> str | None:
    match = re.search(r"-(\d{4}-\d{2})\.zip$", key)
    return match.group(1) if match else None


def _download_keys(keys: list[str], threads: int) -> list[str]:
    def fetch(key: str) -> str | None:
        dest = RAW_DIR / key.replace("data/futures/um/monthly/", "")
        if dest.exists() and dest.stat().st_size > 0:
            return None
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            payload = _get(FILE_URL + key)
        except Exception as exc:  # noqa: BLE001  (a failed file is recorded, not fatal)
            return f"{key}: {exc}"
        tmp = dest.with_name(dest.name + ".tmp")
        with tmp.open("wb") as file_obj:
            file_obj.write(payload)
        tmp.replace(dest)
        return None

    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for k, err in enumerate(pool.map(fetch, keys), start=1):
            if err:
                errors.append(err)
            if k % 1000 == 0:
                print(f"    {k}/{len(keys)} files, {len(errors)} errors", flush=True)
    return errors


def _cached_listing(
    name: str, prefix_of: Callable[[str], str], symbols: list[str], threads: int
) -> tuple[dict[str, list[str]], list[str]]:
    """Per-symbol key listings, cached in OUT_DIR so a restart does not re-list."""
    path = OUT_DIR / f"listing_{name}.json"
    cached: dict[str, list[str]] = {}
    if path.exists():
        with path.open(encoding="utf-8") as file_obj:
            cached = json.load(file_obj)
    todo = [s for s in symbols if s not in cached]

    def keys_of(symbol: str) -> list[str]:
        keys = _list(prefix_of(symbol), delimiter=False)
        return [
            k
            for k in keys
            if k.endswith(".zip") and FIRST_MONTH <= (_month_of(k) or "") <= LAST_MONTH
        ]

    errors: list[str] = []
    for start in range(0, len(todo), 50):  # persist progress every 50 symbols
        listed, chunk_errors = _map_collecting(keys_of, todo[start : start + 50], threads)
        cached.update(listed)
        errors.extend(chunk_errors)
        with path.open("w", encoding="utf-8") as file_obj:
            json.dump(cached, file_obj)
        print(f"    {name}: {len(cached)}/{len(symbols)} listed, {len(errors)} failed", flush=True)
    return cached, errors


def download(threads: int = 2, file_threads: int = 4, cached_only: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if cached_only:
        with (OUT_DIR / "listing_klines.json").open(encoding="utf-8") as file_obj:
            symbols = sorted(json.load(file_obj))
    else:
        symbols = usdt_perpetuals()
    print(f"{len(symbols)} USDT-M perpetual symbols ({time.time() - t0:.0f}s)", flush=True)

    if cached_only:
        # S3 listing is unreliable from some networks: reuse whatever listing is
        # cached and skip uncached symbols (reported, not silently dropped).
        with (OUT_DIR / "listing_klines.json").open(encoding="utf-8") as file_obj:
            listed = json.load(file_obj)
        errors: list[str] = []
    else:
        listed, errors = _cached_listing(
            "klines", lambda s: f"data/futures/um/monthly/klines/{s}/1d/", symbols, threads
        )
    all_keys = [k for s in symbols for k in listed.get(s, [])]
    print(
        f"{len(all_keys)} monthly daily-kline files to fetch, {len(errors)} listing errors "
        f"({time.time() - t0:.0f}s)",
        flush=True,
    )
    errors += _download_keys(all_keys, file_threads)
    print(f"klines downloaded, {len(errors)} errors ({time.time() - t0:.0f}s)", flush=True)

    klines = load_klines()
    ranks = volume_ranks(klines)
    ever_top = sorted(ranks.columns[(ranks <= TOP_N_FOR_FUNDING).any(axis=0)])
    print(
        f"{len(ever_top)} symbols ever rank in the top {TOP_N_FOR_FUNDING} by trailing volume",
        flush=True,
    )

    if cached_only:
        # Funding files follow the same monthly naming; derive them from each
        # symbol's kline months (a missing month is a recorded 404, not a crash).
        fkeys = [
            f"data/futures/um/monthly/fundingRate/{s}/{s}-fundingRate-{_month_of(k)}.zip"
            for s in ever_top
            for k in listed.get(s, [])
        ]
        ferrors: list[str] = []
    else:
        flisted, ferrors = _cached_listing(
            "funding", lambda s: f"data/futures/um/monthly/fundingRate/{s}/", ever_top, threads
        )
        fkeys = [k for s in ever_top for k in flisted.get(s, [])]
    errors += ferrors + _download_keys(fkeys, file_threads)
    print(
        f"{len(fkeys)} funding files; {len(errors)} total errors ({time.time() - t0:.0f}s)",
        flush=True,
    )
    with (OUT_DIR / "download_errors.json").open("w", encoding="utf-8") as file_obj:
        json.dump(errors, file_obj, indent=1)


def _read_zip_csv(path: str) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        name = archive.namelist()[0]
        raw = archive.read(name)
    text = raw.decode()
    has_header = not text[:1].isdigit()
    return pd.read_csv(io.StringIO(text), header=0 if has_header else None)


def _to_datetime(stamps: pd.Series) -> pd.Series:
    """Archive timestamps are epoch milliseconds; some newer files use microseconds."""
    values = stamps.astype("int64")
    return pd.to_datetime(values.where(values < 10**14, values // 1000), unit="ms")


KLINE_COLS = [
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


def load_klines() -> dict[str, pd.DataFrame]:
    out = {}
    # glob.glob, unlike Path.glob, skips dot-files (e.g. macOS ._ AppleDouble files).
    for sym_dir in sorted(glob.glob(str(RAW_DIR / "klines" / "*"))):  # noqa: PTH207
        symbol = Path(sym_dir).name
        frames = []
        for path in sorted(glob.glob(str(Path(sym_dir) / "1d" / "*.zip"))):  # noqa: PTH207
            frame = _read_zip_csv(path)
            if list(frame.columns[:1]) != ["open_time"]:
                frame.columns = KLINE_COLS[: frame.shape[1]]
            frames.append(frame)
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True)
        df["date"] = _to_datetime(df["open_time"]).dt.normalize()
        df = df.drop_duplicates("date").set_index("date").sort_index()
        df = df.loc[:LAST_DAY, ["open", "high", "low", "close", "volume", "quote_volume"]].astype(
            float
        )
        out[symbol] = df
    return out


def volume_ranks(klines: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Rank (1 = largest) by trailing VOLUME_WINDOW-day mean quote volume, known at
    each day's close, among names listed at least LISTING_AGE_DAYS days."""
    qv = pd.DataFrame({s: df["quote_volume"] for s, df in klines.items()}).sort_index()
    trailing = qv.rolling(VOLUME_WINDOW, min_periods=VOLUME_WINDOW // 2).mean()
    first_day = pd.Series({s: df.index.min() for s, df in klines.items()})
    age_ok = pd.DataFrame(
        {
            s: trailing.index >= first_day[s] + pd.Timedelta(days=LISTING_AGE_DAYS)
            for s in trailing.columns
        },
        index=trailing.index,
    )
    alive = qv.notna()
    eligible = trailing.where(age_ok & alive)
    return eligible.rank(axis=1, ascending=False, method="first")


def load_funding_events(symbols: Iterable[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for symbol in symbols:
        # glob.glob, unlike Path.glob, skips dot-files (e.g. macOS ._ AppleDouble files).
        pattern = str(RAW_DIR / "fundingRate" / symbol / "*.zip")
        frames = [_read_zip_csv(p) for p in sorted(glob.glob(pattern))]  # noqa: PTH207
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True)
        ts = _to_datetime(df["calc_time"]).dt.floor("s")
        out[symbol] = (
            pd.DataFrame({"timestamp": ts, "funding_rate": df["last_funding_rate"].astype(float)})
            .drop_duplicates("timestamp")
            .sort_values("timestamp")
        )
    return out


def build() -> dict[str, Any]:
    """Write production-format inputs: price frames pickle, funding CSVs, ranks."""
    import pickle

    klines = load_klines()
    ranks = volume_ranks(klines)
    ever_top = sorted(ranks.columns[(ranks <= TOP_N_FOR_FUNDING).any(axis=0)])
    funding = load_funding_events(ever_top)
    symbols = [s for s in ever_top if s in funding]

    dates = pd.date_range("2020-12-01", LAST_DAY, freq="D")
    prices_ohlc, opens, closes = {}, {}, {}
    for symbol in symbols:
        daily = klines[symbol][["open", "high", "low", "close", "volume"]].copy()
        daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D")).ffill(
            limit=3
        )
        if daily.index.max() < LAST_DAY:
            # Delisted: positions settle at the last close; afterwards the name
            # is flat (zero return, zero volume) so a stale weight can be closed.
            tail = pd.DataFrame(
                index=pd.date_range(daily.index.max() + pd.Timedelta(days=1), LAST_DAY, freq="D")
            )
            last_close = float(daily["close"].dropna().iloc[-1])
            tail["open"] = tail["high"] = tail["low"] = tail["close"] = last_close
            tail["volume"] = 0.0
            daily = pd.concat([daily, tail])
        prices_ohlc[symbol] = daily
        opens[symbol] = daily["open"]
        closes[symbol] = daily["close"]
    open_df = pd.DataFrame(opens).reindex(dates).sort_index()
    close_df = pd.DataFrame(closes).reindex(dates).sort_index()
    close_returns = close_df.pct_change()
    frames = {
        "prices_close": {s: prices_ohlc[s]["close"] for s in symbols},
        "prices_ohlc": prices_ohlc,
        "open_df": open_df,
        "close_df": close_df,
        "close_returns": close_returns,
        "asset_vol_20d": close_returns.rolling(20, min_periods=5).std(),
        "asset_momentum_20d": close_df.div(close_df.shift(20)).sub(1.0),
    }
    (OUT_DIR / "funding").mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "price_frames.pkl").open("wb") as file_obj:
        pickle.dump(frames, file_obj, protocol=pickle.HIGHEST_PROTOCOL)
    for symbol in symbols:
        funding[symbol].set_index("timestamp").to_csv(
            OUT_DIR / "funding" / f"{symbol}.csv", date_format="%Y-%m-%d %H:%M:%S"
        )
    ranks.reindex(columns=symbols).to_csv(OUT_DIR / "volume_ranks.csv")
    delisted = [s for s in symbols if klines[s].index.max() < LAST_DAY]
    manifest = {
        "archive": "data.binance.vision futures/um monthly klines 1d + fundingRate",
        "months": [FIRST_MONTH, LAST_MONTH],
        "n_symbols_in_archive_with_klines": len(klines),
        "n_symbols_ever_top": len(ever_top),
        "n_symbols_used": len(symbols),
        "delisted_symbols_used": delisted,
        # glob.glob keeps the sorted str keys and, unlike Path.glob, skips dot-files.
        "files": {
            os.path.relpath(p, ROOT): sha256(p)
            for p in sorted(
                glob.glob(str(OUT_DIR / "*.pkl"))  # noqa: PTH207
                + glob.glob(str(OUT_DIR / "*.csv"))  # noqa: PTH207
            )
        },
    }
    with (OUT_DIR / "manifest.json").open("w", encoding="utf-8") as file_obj:
        json.dump(manifest, file_obj, indent=1)
    print(f"{len(symbols)} symbols built ({len(delisted)} delisted before 2026-08-31)")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["download", "build"])
    parser.add_argument("--threads", type=int, default=2, help="concurrent listing requests")
    parser.add_argument("--file-threads", type=int, default=4, help="concurrent file downloads")
    parser.add_argument("--rate", type=float, default=8.0, help="max requests per second")
    parser.add_argument(
        "--cached-listing",
        action="store_true",
        help="use data/broad_universe/listing_klines.json instead of listing S3",
    )
    args = parser.parse_args()
    if args.command == "download":
        THROTTLE.interval = 1.0 / args.rate
        download(args.threads, args.file_threads, args.cached_listing)
    else:
        build()


if __name__ == "__main__":
    main()
