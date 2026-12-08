"""Helpers shared by the analysis modules: loading the stored per-bar estimates, the accuracy
metrics of a set of bars, the coins and rows of the VPIN statistics, coin-bootstrap intervals, JSON
output and the run log.

Every analysis module is run as ``python -m orderflow.<module> [part ...]`` (default: all parts in
order). ``run_parts`` writes the results of each part to runs/orderflow/<module>.json under the part
name, merging with the parts already there, together with ``choices`` (how each part was computed),
``checks`` (the consistency checks of a part; if a check fails, the check values are written, the
part's results are removed from the file and the run stops with
runs/orderflow/<module>_check_failed.txt) and ``runtime_seconds``, and appends its
messages to runs/orderflow/<module>.log.
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd

from orderflow import bars as ob
from orderflow import evaluate as ev
from orderflow.run import DEV, OUT

# ------------------------------------------------------------------------- estimators and rows
CONSTANT = {"M0_const", "M0b_median"}
VPIN_SET = [
    "y",
    "M4_bvc_t",
    "M5_bvc_cal",
    "M6_gbm",
    "M9_mamba",
    "M10_bvc1m",
    "M12_bvc1m_cal",
    "M15_gbm_bvc1m",
]
MIN_DAYS = 30
KEY_ROWS = [
    "M0b_median",
    "M3_bvc_normal",
    "M4_bvc_t",
    "M4c_bvc_tfine",
    "M5_bvc_cal",
    "M1c_tick_cal",
    "M11_bvc1m_normal",
    "M10_bvc1m",
    "M12_bvc1m_cal",
    "M14_ols_bvc1m",
    "M15_gbm_bvc1m",
    "M6_gbm",
    "M9_mamba",
]
MECH_SET = ["y", "M4_bvc_t", "M5_bvc_cal", "M10_bvc1m", "M12_bvc1m_cal", "M15_gbm_bvc1m"]
VBAR_WINDOW = {"5min": 288, "15min": 96, "1h": 24, "1d": 30}
EASLEY_COINS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT"]
EASLEY_END = "2023-07-31 23:59"
BOOT = 1000
TOL = 1e-9


# Repository root. Kept as os.path, as orderflow.bars.ROOT: abspath (unlike Path.resolve) leaves
# symlinks in the path unresolved.
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # noqa: PTH100, PTH120


# archive spot klines with taker volume (str, as ob.load_minutes takes pq_dir: str)
SPOT_PQ_DIR = str(Path(REPO) / "data" / "minute_spot" / "parquet")
BYBIT_SAMPLE = Path(OUT) / "bybit_sample.json"
TERCILES = ("T1", "T2", "T3")


# ------------------------------------------------------------------------------------ loading


def load_first_stage(rule: str) -> pd.DataFrame:
    # glob.glob kept: unlike Path.glob it skips dotfiles (e.g. macOS "._*.parquet" metadata files)
    files = sorted(glob.glob(os.path.join(OUT, f"pred_{rule}", "*.parquet")))  # noqa: PTH118, PTH207
    return pd.concat([pd.read_parquet(f) for f in files])


def load_all(rule: str) -> pd.DataFrame:
    # glob.glob kept: unlike Path.glob it skips dotfiles (e.g. macOS "._*.parquet" metadata files)
    pattern = os.path.join(OUT, f"pred2_{rule}", "*.parquet")  # noqa: PTH118
    return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(pattern))])  # noqa: PTH207


def load(rule: str, cols: list[str] | None = None) -> pd.DataFrame:
    # glob.glob kept: unlike Path.glob it skips dotfiles (e.g. macOS "._*.parquet" metadata files)
    files = sorted(glob.glob(os.path.join(OUT, f"pred2_{rule}", "*.parquet")))  # noqa: PTH118, PTH207
    return pd.concat([pd.read_parquet(f, columns=cols) for f in files])


def load_key_rows() -> dict[str, pd.DataFrame]:
    """The stored second-stage estimates of every bar size, restricted to the key columns, with
    open_time as a column."""
    preds: dict[str, pd.DataFrame] = {}
    cols = ["open_time", "date", "symbol", "y", "volume", "set", "z", "bucket", *KEY_ROWS]
    for rule in ob.RULES:
        p = load(rule)
        p = p[[c for c in cols if c in p.columns]]
        if "open_time" not in p.columns:
            p = p.reset_index()
        preds[rule] = p
    return preds


def load_vpin_set() -> dict[str, pd.DataFrame]:
    """The stored second-stage estimates of 5-minute and hourly bars, restricted to the true share
    and the estimators of the VPIN tables, with open_time as a column."""
    preds: dict[str, pd.DataFrame] = {}
    cols = ["open_time", "date", "symbol", "y", "volume", "set", "bucket", *VPIN_SET[1:]]
    for rule in ("5min", "1h"):
        p = load(rule)
        if "open_time" not in p.columns:
            p = p.reset_index()
        preds[rule] = p[[c for c in cols if c in p.columns]]
    return preds


def pred_path(rule: str, symbol: str) -> str:
    return str(Path(OUT, f"pred2_{rule}", f"{symbol}.parquet"))


def coin_lists() -> tuple[list[str], list[str]]:
    # glob.glob kept: unlike Path.glob it skips dotfiles (e.g. macOS "._*.parquet" metadata files)
    files = sorted(glob.glob(os.path.join(OUT, "pred2_5min", "*.parquet")))  # noqa: PTH118, PTH207
    coins = [Path(f).name[: -len(".parquet")] for f in files]
    return [c for c in coins if c not in DEV], [c for c in coins if c in DEV]


def main_sample_days(symbol: str) -> set[str]:
    """Main-sample days of a test coin: dates of pred2_5min rows with set == "main"."""
    p = pd.read_parquet(pred_path("5min", symbol), columns=["date", "set"])
    return {str(d.date()) for d in pd.DatetimeIndex(p.loc[p["set"] == "main", "date"].unique())}


# ------------------------------------------------------------------------------------ metrics


def metric_row(g: pd.DataFrame, m: str) -> dict[str, Any]:
    p, y = g[m].to_numpy(float), g["y"].to_numpy(float)
    mse = float(((p - y) ** 2).mean())
    row: dict[str, Any] = {
        "mae": float(np.abs(p - y).mean()),
        "mse": mse,
        "r2": 1 - mse / float(y.var()),
        "corr": float(np.corrcoef(p, y)[0, 1]) if p.std() > 0 else None,
        "vw_mae": ev.weighted_mae(p, y, g["volume"]),
        "bias": float((p - y).mean()),
        "sd": float(p.std()),
    }
    if m not in CONSTANT:
        side = y != 0.5
        row["dir_acc"] = float(((p[side] > 0.5) == (y[side] > 0.5)).mean())
    return row


def _vbar(g: pd.DataFrame, rule: str) -> pd.Series:
    w = VBAR_WINDOW[rule]
    return g.groupby("symbol")["volume"].transform(
        lambda v: v.rolling(w, min_periods=w // 2).mean().shift(1)
    )


def _boot_ci(values: npt.NDArray[Any], stat: Callable[..., Any], seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    out = np.array([stat(values[rng.integers(0, n, n)]) for _ in range(BOOT)])
    return [float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))]


# --------------------------------------------------------------- coins and statistics of VPIN


def vpin_rows(g5: pd.DataFrame) -> Iterator[tuple[str, pd.DataFrame]]:
    days = g5.groupby("symbol")["date"].nunique()
    for s, x in g5.groupby("symbol"):
        if days[s] < MIN_DAYS:
            continue
        x = x.sort_index()
        x = x[x["bucket"].notna() & (x["bucket"] > 0)]
        if len(x) < 2000:
            continue
        yield cast(str, s), x


def vpin_stats(roll: pd.DataFrame, keys: Sequence[str], prefix: str = "") -> dict[str, float]:
    t, vc = roll["y"], roll["vc"]
    resid_t = t - np.polyval(np.polyfit(vc, t, 1), vc)
    r = {f"{prefix}corr_vc_true": float(t.corr(vc)), f"{prefix}level_y": float(t.mean())}
    for m in keys:
        e = roll[m]
        resid_e = e - np.polyval(np.polyfit(vc, e, 1), vc)
        r[f"{prefix}corr_{m}"] = float(t.corr(e))
        r[f"{prefix}pcorr_{m}"] = float(np.corrcoef(resid_t, resid_e)[0, 1])
        r[f"{prefix}corr_vc_{m}"] = float(e.corr(vc))
        r[f"{prefix}level_{m}"] = float(e.mean())
    return r


# ------------------------------------------------------------------------------- output, log


def clean(o: Any) -> Any:
    """JSON-safe copy: numpy scalars to python, NaN/inf to None."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(o) else None
    return o


_LOG = [Path(OUT) / "orderflow.log"]


def use_log(module: str) -> None:
    """Send the messages of ``log`` to runs/orderflow/<module>.log."""
    _LOG[0] = Path(OUT) / f"{module}.log"


def log(*args: object) -> None:
    msg = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + " ".join(str(a) for a in args)
    print(msg, flush=True)
    with _LOG[0].open("a") as fh:
        fh.write(msg + "\n")


# A part returns its result, or its result and its checks.
PartResult = dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]


def check_failed(module: str, part: str, check: Mapping[str, Any]) -> None:
    """Write runs/orderflow/<module>_check_failed.txt and stop."""
    path = Path(OUT) / f"{module}_check_failed.txt"
    with path.open("w") as fh:
        fh.write(f"{module}: the checks of part {part} failed; its results were not written\n")
        fh.write(json.dumps(clean(check), indent=1) + "\n")
    log(part, "CHECK FAILED; wrote", path)
    sys.exit(1)


def run_parts(
    module: str,
    parts: Mapping[str, Callable[[], PartResult]],
    requested: Sequence[str],
    choices: Mapping[str, Any],
    cleaned: Sequence[str] = (),
) -> None:
    """Run the requested parts in the order of ``parts`` and write runs/orderflow/<module>.json
    after each. Results of the parts in ``cleaned`` are passed through ``clean`` (NaN and infinity
    become null); checks always are."""
    unknown = [p for p in requested if p not in parts]
    if unknown:
        sys.exit(f"{module}: no such part {unknown}; parts: {list(parts)}")
    use_log(module)
    path = Path(OUT) / f"{module}.json"
    res: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    if "common" in choices:
        res.setdefault("choices", {})["common"] = choices["common"]
    res.setdefault("runtime_seconds", {})
    t_start = time.time()
    log(module, "start", list(requested))
    for part, fn in parts.items():
        if part not in requested:
            continue
        t0 = time.time()
        got = fn()
        out, check = got if isinstance(got, tuple) else (got, None)
        if part in choices:
            res.setdefault("choices", {})[part] = choices[part]
        if check is not None:
            res.setdefault("checks", {})[part] = clean(check)
            if not check.get("passed", True):
                res.pop(part, None)
                with path.open("w") as fh:
                    json.dump(res, fh, indent=1)
                check_failed(module, part, check)
        res[part] = clean(out) if part in cleaned else out
        res["runtime_seconds"][part] = time.time() - t0
        res["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with path.open("w") as fh:
            json.dump(res, fh, indent=1)
        log(part, "written", f"{time.time() - t0:.0f}s")
    log(module, "done", list(requested), f"{time.time() - t_start:.0f}s")
