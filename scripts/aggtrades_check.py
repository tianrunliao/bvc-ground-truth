"""Spec A17 (ideas/06 FRL letter): check the kline taker-buy field against Binance's
aggregated-trade archive on a few coin-days. Each daily aggTrades zip is checked
against its .CHECKSUM (sha256) in memory, aggregated by minute (volume = sum of
quantity, taker-buy volume = sum of quantity with is_buyer_maker false, trades =
sum of last_trade_id - first_trade_id + 1), and compared with the local one-minute
klines (USD-M: data/minute_um, spot: data/minute_spot). Only the minute aggregates
are kept (data/aggtrades_check/<market>/<SYM>/<date>.parquet); the zip is not stored.
Writes runs/orderflow/aggtrades_check.json.  Usage: python3 -I scripts/aggtrades_check.py
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import broad_universe_data as bud  # noqa: E402
import spot_minute_data as smd  # noqa: E402

OUT_DIR = ROOT / "data" / "aggtrades_check"
RESULT = ROOT / "runs" / "orderflow" / "aggtrades_check.json"
ITEMS = [
    ("um", c, d)
    for c in ("BTCUSDT", "NEARUSDT")
    for d in ("2023-03-10", "2024-08-05", "2025-10-10")
] + [("spot", c, "2022-05-12") for c in ("BTCUSDT", "ADAUSDT")]
KEY = {
    "um": "data/futures/um/daily/aggTrades/{c}/{c}-aggTrades-{d}.zip",
    "spot": "data/spot/daily/aggTrades/{c}/{c}-aggTrades-{d}.zip",
}
KLINES = {"um": ROOT / "data" / "minute_um" / "parquet", "spot": smd.PQ_DIR}


def _minutes(payload: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        raw = z.read(z.namelist()[0])
    header = 0 if not raw[:1].isdigit() else None
    df = pd.read_csv(io.BytesIO(raw), header=header, usecols=[2, 3, 4, 5, 6])
    df.columns = ["qty", "first", "last", "time", "buyer_maker"]
    t = pd.to_datetime(bud._to_datetime(df["time"]), utc=True).dt.floor("min")
    maker = df["buyer_maker"].astype(str).str.lower().eq("true")
    g = pd.DataFrame(
        {
            "open_time": t,
            "volume": df["qty"].astype("float64"),
            "taker_buy_volume": df["qty"].astype("float64").where(~maker, 0.0),
            "count": (df["last"] - df["first"] + 1).astype("int64"),
        }
    )
    out = g.groupby("open_time", as_index=False).sum()
    out["count"] = out["count"].astype("Int64")
    return out


def _rel(a: pd.Series, b: pd.Series) -> pd.Series:
    a, b = a.astype("float64"), b.astype("float64")
    d = (a - b).abs()
    return pd.Series(np.where(d == 0, 0.0, d / np.maximum(b.abs(), 1e-300)), index=a.index)


def check_one(
    market: str, coin: str, day: str, prev: dict[str, Any] | None = None
) -> dict[str, Any]:
    path = OUT_DIR / market / coin / f"{day}.parquet"
    # reuse the verified minute aggregates
    if prev and prev.get("status") == "ok" and path.exists():
        agg, sha, nbytes = pd.read_parquet(path), prev["sha256"], prev["zip_bytes"]
    else:
        key = KEY[market].format(c=coin, d=day)
        payload = bud._get(bud.FILE_URL + key)
        expected = bud._get(bud.FILE_URL + key + ".CHECKSUM").decode().split()[0]
        sha, nbytes = hashlib.sha256(payload).hexdigest(), len(payload)
        if sha != expected:
            return {"status": "checksum_mismatch", "sha256": sha}
        agg = _minutes(payload)
        path.parent.mkdir(parents=True, exist_ok=True)
        agg.to_parquet(path, index=False)
        smd._compact(path)
    k = pd.read_parquet(
        KLINES[market] / coin / f"{day[:7]}.parquet",
        columns=["open_time", "volume", "taker_buy_volume", "count"],
    )
    k = k[k["open_time"].dt.strftime("%Y-%m-%d") == day].set_index("open_time")
    a = agg.set_index("open_time")
    kv = k[k["volume"] > 0]
    common = a.index.intersection(kv.index)
    r: dict[str, Any] = {
        "status": "ok",
        "sha256": sha,
        "zip_bytes": nbytes,
        "agg_minutes": len(a),
        "kline_minutes_with_volume": len(kv),
        "common_minutes": len(common),
        "only_aggtrades": len(a.index.difference(kv.index)),
        "only_klines": len(kv.index.difference(a.index)),
    }
    for col in ("volume", "taker_buy_volume", "count"):
        rel = _rel(a.loc[common, col], kv.loc[common, col])
        r[f"{col}_share_identical"] = float((rel < 1e-9).mean())
        r[f"{col}_max_rel_diff"] = float(rel.max())
    ya = a.loc[common, "taker_buy_volume"] / a.loc[common, "volume"]
    yk = kv.loc[common, "taker_buy_volume"] / kv.loc[common, "volume"]
    r["y_max_abs_diff"] = float((ya - yk).abs().max())
    r["y_abs_diff_median"], r["y_abs_diff_p99"] = (
        float(x) for x in (ya - yk).abs().quantile([0.5, 0.99])
    )
    for col in (
        "volume",
        "taker_buy_volume",
        "count",
    ):  # whole-day totals: minute boundaries cancel
        r[f"{col}_daily_rel_diff"] = float(
            (a.loc[common, col].astype(float).sum() - kv.loc[common, col].astype(float).sum())
            / kv.loc[common, col].astype(float).sum()
        )
    dv = (a.loc[common, "volume"] - kv.loc[common, "volume"]).to_numpy()
    r["volume_diff_corr_next_minute"] = (
        float(np.corrcoef(dv[:-1], dv[1:])[0, 1]) if dv.std() > 0 else None
    )
    return r


def main() -> None:
    old = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    res = {}
    for market, coin, day in ITEMS:
        try:
            r = check_one(market, coin, day, old.get(f"{market}:{coin}:{day}"))
        except Exception as exc:  # noqa: BLE001  (a failed coin-day is recorded in the result file)
            r = {"status": f"error: {type(exc).__name__}: {exc}"[:200]}
        res[f"{market}:{coin}:{day}"] = r
        print(market, coin, day, {k: v for k, v in r.items() if k != "sha256"}, flush=True)
    with RESULT.open("w") as f:
        json.dump(res, f, indent=1)
    print("written", RESULT)


if __name__ == "__main__":
    main()
