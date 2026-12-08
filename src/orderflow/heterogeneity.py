"""Section 8 (heterogeneity) and Appendix C.

groups          Tables hetero and hetero1h: R2 of the main estimators and the MAE reductions of
                comparisons C-a to C-d (Newey-West t) by terciles of five coin characteristics, by
                year and on the training coins in the test period; the bars at the eight-hourly
                funding times against the others; and whether C-c holds in every group.
funding_times   the same split with the actual funding settlement times of each coin
                (data/broad_universe/funding).

Both parts first check the stored estimates against runs/orderflow/accuracy.json
(panel.check_predictions and panel.check_collected_mae) and share one pass of panel.collect.

    python -m orderflow.heterogeneity [groups funding_times]   # writes heterogeneity.json
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from orderflow import bars as ob
from orderflow.common import PartResult, clean, log, run_parts
from orderflow.panel import (
    PANEL_CHOICES,
    RULES2,
    check_collected_mae,
    collect_checked,
    group_stats,
    tertiles,
)
from orderflow.run import OUT, ROOT

RESULT = Path(OUT) / "heterogeneity.json"
REPO = ob.ROOT
RANKS_PATH = Path(REPO, "data", "broad_universe", "volume_ranks.csv")
FUNDING_TOD = (
    23 * 60 + 55,
    0,
    7 * 60 + 55,
    8 * 60,
    15 * 60 + 55,
    16 * 60,
)  # minutes after midnight UTC


# ROOT (= orderflow.bars.ROOT) is the repository root computed from a module in this directory
FUNDING_DIR = Path(ROOT, "data", "broad_universe", "funding")


def coin_characteristics(g5: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    days = g5[["symbol", "date"]].drop_duplicates()
    days["symbol"] = days["symbol"].astype(str)
    dd = daily.reindex(pd.MultiIndex.from_frame(days[["symbol", "date"]]))
    by = dd.groupby(level="symbol")
    ranks = pd.read_csv(RANKS_PATH, index_col=0, parse_dates=True)
    first_rank = ranks.apply(lambda s: s.first_valid_index())
    first_test = days.groupby("symbol")["date"].min()
    ch = pd.DataFrame(
        {
            "liquidity_median_daily_quote_volume": by["qv_day"].median(),
            "volatility_mean_daily_rv": by["rv_day"].mean(),
            "trades_median_per_5min_bar": g5.groupby(g5["symbol"].astype(str))["n"].median(),
            "discreteness_mean_x4": by["x4"].mean(),
        }
    )
    ch["first_rank_date"] = first_rank.reindex(ch.index)
    ch["listing_date"] = ch["first_rank_date"] - pd.Timedelta(days=LISTING_AGE_DAYS)
    ch["listing_age_days"] = (first_test.reindex(ch.index) - ch["listing_date"]).dt.days.astype(
        float
    )
    ch["listing_censored"] = ch["listing_date"] <= pd.Timestamp(ARCHIVE_FIRST_DAY)
    return ch


LISTING_AGE_DAYS = 90
ARCHIVE_FIRST_DAY = "2020-12-01"
GROUP_VARS = {
    "liquidity": "liquidity_median_daily_quote_volume",
    "volatility": "volatility_mean_daily_rv",
    "trades_per_bar": "trades_median_per_5min_bar",
    "price_discreteness": "discreteness_mean_x4",
    "listing_age": "listing_age_days",
}


def group_results(data: dict[str, Any]) -> dict[str, Any]:
    ch = coin_characteristics(data["main"]["5min"], data["daily"])
    groups: dict[str, dict[str, Any]] = {}
    for gname, var in GROUP_VARS.items():
        lab = tertiles(ch[var])
        groups[gname] = {
            "variable": var,
            "labels": lab,
            "ranges": {
                t: [float(ch.loc[lab == t, var].min()), float(ch.loc[lab == t, var].max())]
                for t in ("T1", "T2", "T3")
            },
            "n_coins": {t: int((lab == t).sum()) for t in ("T1", "T2", "T3")},
        }
    res: dict[str, Any] = {
        "coin_groups": {
            k: {kk: vv for kk, vv in v.items() if kk != "labels"} for k, v in groups.items()
        },
        "coin_characteristics": {
            s: {k: (str(v.date()) if isinstance(v, pd.Timestamp) else v) for k, v in row.items()}
            for s, row in ch.iterrows()
        },
        "listing_censored_coins": int(ch["listing_censored"].sum()),
        "results": {},
    }
    for rule in RULES2:
        g = data["main"][rule]
        sym = g["symbol"].astype(str)
        out: dict[str, Any] = {"all_test": group_stats(g)}
        for gname, info in groups.items():
            lab = sym.map(info["labels"]).to_numpy()
            out[gname] = {t: group_stats(g[lab == t]) for t in ("T1", "T2", "T3")}
        yr = pd.DatetimeIndex(g["date"]).year
        out["year"] = {str(y): group_stats(g[yr == y]) for y in (2023, 2024, 2025, 2026)}
        out["training_coins_test_period"] = group_stats(data["dev"][rule])
        res["results"][rule] = out
        log("groups", rule, "done")
    g = data["main"]["5min"]
    ot = pd.DatetimeIndex(g["open_time"])
    tod = ot.hour * 60 + ot.minute
    fmask = np.isin(tod, FUNDING_TOD)
    res["funding_split_5min"] = {
        "funding_times_utc": ["23:55", "00:00", "07:55", "08:00", "15:55", "16:00"],
        "funding_bars": group_stats(g[fmask], with_test=False),
        "other_bars": group_stats(g[~fmask], with_test=False),
    }
    verdict: dict[str, Any] = {}
    for rule in RULES2:
        R = res["results"][rule]
        cells = {f"{gn}:{t}": R[gn][t]["C-c"] for gn in GROUP_VARS for t in ("T1", "T2", "T3")}
        cells.update({f"year:{y}": R["year"][y]["C-c"] for y in R["year"]})
        fail = [k for k, v in cells.items() if not (v["pct_reduction"] > 0 and v["t_nw7"] < -2)]
        dv = R["training_coins_test_period"]["C-c"]
        verdict[rule] = {
            "groups_checked": len(cells),
            "failing_groups": fail,
            "holds_in_all_groups": not fail,
            "training_coins_row_holds": bool(dv["pct_reduction"] > 0 and dv["t_nw7"] < -2),
        }
    verdict["holds_in_all_groups_both_scales"] = all(
        verdict[r]["holds_in_all_groups"] for r in RULES2
    )
    res["C-c_all_groups"] = verdict
    return res


def funding_results(data: dict[str, Any]) -> dict[str, Any]:
    g = data["main"]["5min"]
    ot = pd.DatetimeIndex(g["open_time"])
    sym = g["symbol"].astype(str).to_numpy()
    fmask = np.zeros(len(g), bool)
    no_file, n_settle, n_off_grid = [], 0, 0
    gap_counts = {1: 0, 2: 0, 4: 0, 8: 0, "other": 0}
    t1, t2 = pd.Timestamp("2023-01-01"), pd.Timestamp("2026-08-31 23:59")
    for s in np.unique(sym):
        f = FUNDING_DIR / f"{s}.csv"
        idx = np.flatnonzero(sym == s)
        if not f.exists():
            no_file.append(s)
            fmask[idx] = False
            continue
        ts = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(f)["timestamp"])).floor("min")
        tt = ts[(ts >= t1) & (ts <= t2)]
        n_settle += len(tt)
        n_off_grid += int(((tt.hour % 8 != 0) | (tt.minute != 0)).sum())
        # pandas-stubs lack DatetimeIndex.asi8; numpy stubs then mis-resolve the np.round overload
        gaps = np.round(np.diff(np.sort(tt.asi8)) / 3.6e12).astype(int)  # type: ignore[attr-defined, arg-type]
        for h in (1, 2, 4, 8):
            gap_counts[h] += int((gaps == h).sum())
        gap_counts["other"] += int((~np.isin(gaps, (1, 2, 4, 8))).sum())
        S = set(ts.asi8)  # type: ignore[attr-defined]  # pandas-stubs lack DatetimeIndex.asi8
        o = ot[idx]
        fmask[idx] = np.isin(o.asi8, list(S)) | np.isin((o + pd.Timedelta(minutes=5)).asi8, list(S))  # type: ignore[attr-defined]  # pandas-stubs lack DatetimeIndex.asi8
    has = ~np.isin(sym, no_file)
    return {
        "coins_without_funding_file": sorted(no_file),
        "n_coins_without_file": len(no_file),
        "settlements_in_test_period": n_settle,
        "share_off_8h_grid": n_off_grid / max(n_settle, 1),
        "interval_share_hours": {
            str(k): v / max(sum(gap_counts.values()), 1) for k, v in gap_counts.items()
        },
        "funding_bars": group_stats(g[fmask & has], with_test=False),
        "other_bars": group_stats(g[~fmask & has], with_test=False),
        "rule": "funding bar = 5-minute bar whose open time equals a settlement time or the "
        "settlement time minus 5 minutes; settlement times from "
        "data/broad_universe/funding/<coin>.csv, floored to the minute; coins without a file are "
        "left out of both groups.",
    }


_DATA: dict[str, Any] = {}


def collected() -> dict[str, Any]:
    """The 5-minute and hourly bars of panel.collect with the training coins, after
    panel.check_predictions and panel.check_collected_mae (one pass per run; the checks are logged,
    they are stored in descriptive.json and mechanism.json)."""
    if not _DATA:
        _DATA.update(collect_checked("heterogeneity", list(RULES2), with_dev=True)[0])
        log("check_collected_mae", json.dumps(clean(check_collected_mae(_DATA))))
    return _DATA


def groups() -> dict[str, Any]:
    return group_results(collected())


def funding_times() -> dict[str, Any]:
    return funding_results(collected())


CHOICES = {
    "common": PANEL_CHOICES["common"],
    "groups": {
        "coin_characteristics": (
            "computed on each test coin's evaluated days/bars (pred2 main, 5-minute sample): "
            "median daily quote volume (minute files), mean daily realized volatility (level, as "
            "x2 before the log), median trades per 5-minute bar, mean of x4 over the days; "
            "descriptive, uses the whole test period (look-ahead), same coin groups for both "
            "scales."
        ),
        "listing_age": (
            "source volume_ranks.csv: listing date = first non-empty date of the coin's column "
            "minus 90 days, because that table ranks a coin only once its daily klines are >= 90 "
            "days old (scripts/broad_universe_data.py volume_ranks, LISTING_AGE_DAYS = 90), so "
            "its first non-empty date is the first daily kline + 90 days. The shift is the same "
            "for every coin and does not change the tertiles. Age = days from that listing date to "
            "the coin's first evaluated test day. Coins whose daily klines start in the first "
            "archive month (2020-12-01) are left-censored (listing_censored_coins); their age is a "
            "lower bound."
        ),
        "tertiles": (
            "coins ranked (ties by order) and cut into three equal-count groups T1 (low) .. T3 "
            "(high)."
        ),
        "r2": "1 - MSE / Var(y), Var with ddof=0 over the group's bars (as common.metric_row).",
        "test": (
            "daily differential within the group (orderflow.evaluate.daily_differential over the "
            "group's bars), Newey-West t with 7 lags; one-sided p for mean < 0 also stored."
        ),
        "C-c_all_groups": (
            "whether C-c has reduction > 0 and t < -2 in every group is recorded per "
            "scale over the 15 coin tertile groups and the 4 years; the training-coin row is "
            "reported separately."
        ),
        "funding": (
            "5-minute test bars whose open time is 23:55, 00:00, 07:55, 08:00, 15:55 or 16:00 UTC "
            "vs all other 5-minute test bars; R2 and reductions only, no test."
        ),
    },
}
PARTS: dict[str, Callable[[], PartResult]] = {"groups": groups, "funding_times": funding_times}


def main(parts: list[str]) -> None:
    run_parts("heterogeneity", PARTS, parts, CHOICES, cleaned=("groups", "funding_times"))


if __name__ == "__main__":
    main(sys.argv[1:] or list(PARTS))
