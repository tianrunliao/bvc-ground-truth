"""Later analyses for the Journal of Futures Markets version after referee report 1, following
docs/plans/ANALYSIS_ADDENDUM.md, supplement C (written 2026-12-04T10:03:58Z, before
these computations). C1: VPIN partial correlations minus that of the strongest placebo.
C3: funding-time split with actual settlement times. C4: C-c moderation regression with the
coin-day log ratio of MAEs. C5: uncalibrated BVC with close-to-close returns and with a 7-day
sigma window. Reads predictions and minute klines only; trains nothing.

    python3 -m orderflow.report6 C1 C3 C4   # writes / updates runs/orderflow/report6.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from orderflow import downstream as ds
from orderflow import report5 as r5
from orderflow.report3 import _boot_ci, load
from orderflow.report4 import _a1_rows, _stats
from orderflow.run import OUT, ROOT

# ROOT (= orderflow.bars.ROOT) is the repository root computed from a module in this directory
FUNDING_DIR = Path(ROOT, "data", "broad_universe", "funding")

R3, R4 = (json.loads(Path(OUT, f).read_text()) for f in ("report3.json", "report4.json"))
C1_EST = [
    "M3_bvc_normal",
    "M4_bvc_t",
    "M5_bvc_cal",
    "M10_bvc1m",
    "M12_bvc1m_cal",
    "M6_gbm",
    "M9_mamba",
    "M15_gbm_bvc1m",
]
PLACEBO = "plc_y_day"


def c1_placebo_diff() -> dict[str, Any]:
    d3 = pd.read_csv(Path(OUT, "vpin3_by_symbol.csv")).set_index("symbol")
    A1, A20 = R3["A1_vpin_equal"], R4["A20_normal_row"]
    gate = {m: abs(d3[f"pcorr_{m}"].mean() - A1[m]["pcorr"]) for m in [*C1_EST[1:], PLACEBO]}
    g = load("5min", ["date", "symbol", "y", "volume", "set", "bucket", "M3_bvc_normal"])
    g = g[g["set"] == "main"]
    rows = []
    for s, x in _a1_rows(g):
        sh = {m: x[m].to_numpy() for m in ("y", "M3_bvc_normal")}
        roll, _b = ds.vpin_equal(x["volume"].to_numpy(), sh, x["bucket"].to_numpy())
        if len(roll) < 100:
            continue
        rows.append({"symbol": s, **_stats(roll, ["M3_bvc_normal"])})
    d20 = pd.DataFrame(rows).set_index("symbol")
    gate["M3_bvc_normal"] = abs(d20["pcorr_M3_bvc_normal"].mean() - A20["M3_bvc_normal"]["pcorr"])
    if max(gate.values()) > 1e-9 or set(d20.index) != set(d3.index):
        raise SystemExit(f"gate failed: {gate}, coins {len(d20)} vs {len(d3)}")
    d = d3.join(d20[["pcorr_M3_bvc_normal"]])
    out: dict[str, Any] = {
        "n_symbols": len(d),
        "placebo": PLACEBO,
        "placebo_pcorr_mean": float(d[f"pcorr_{PLACEBO}"].mean()),
        "gate_max_abs_diff": float(max(gate.values())),
        "diff": {},
    }
    for m in C1_EST:
        diff = (d[f"pcorr_{m}"] - d[f"pcorr_{PLACEBO}"]).to_numpy()
        out["diff"][m] = {
            "mean": float(np.nanmean(diff)),
            "ci95": _boot_ci(diff, np.nanmean),
            "share_positive": float((diff > 0).mean()),
        }
    return out


def gate_mae(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Pooled MAE of M4_bvc_t and M10_bvc1m over the collected rows must equal report2.json
    (formatted %.4g)."""
    R2 = json.loads(Path(OUT, "report2.json").read_text())["metrics"]
    out: dict[str, dict[str, Any]] = {}
    for rule in r5.RULES2:
        g = data["main"][rule]
        for m in ("M4_bvc_t", "M10_bvc1m"):
            if m not in g.columns:
                continue
            v = float(np.abs(g[m].to_numpy(float) - g["y"].to_numpy(float)).mean())
            out[f"{rule}_{m}"] = {
                "mae": v,
                "report2": R2[rule][m]["mae"],
                "ok": f"{v:.4g}" == f"{R2[rule][m]['mae']:.4g}",
            }
        out[f"{rule}_n_rows"] = {
            "n": len(g),
            "report2": R2[rule]["n_rows"],
            "ok": len(g) == R2[rule]["n_rows"],
        }
    if not all(v["ok"] for v in out.values()):
        raise SystemExit(f"gate failed: {out}")
    return out


def c3_funding(data: dict[str, Any]) -> dict[str, Any]:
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
        "funding_bars": r5.group_stats(g[fmask & has], with_test=False),
        "other_bars": r5.group_stats(g[~fmask & has], with_test=False),
        "rule": "funding bar = 5-minute bar whose open time equals a settlement time or the "
        "settlement time minus 5 minutes; settlement times from "
        "data/broad_universe/funding/<coin>.csv, floored to the minute; coins without a file are "
        "left out of both groups.",
    }


def c4_logratio(data: dict[str, Any]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for rule in r5.RULES2:
        g = data["main"][rule]
        p = r5.coin_day_panel(g, data["daily"])
        y = g["y"].to_numpy(float)
        e = pd.DataFrame(
            {
                "symbol": g["symbol"].astype(str).to_numpy(),
                "date": g["date"].to_numpy(),
                "a": np.abs(g["M12_bvc1m_cal"].to_numpy(float) - y),
                "b": np.abs(g["M5_bvc_cal"].to_numpy(float) - y),
            }
        )
        m = e.groupby(["symbol", "date"]).agg(mae_a=("a", "mean"), mae_b=("b", "mean"))
        p = p.join(m)
        p["lr"] = 100.0 * np.log(p["mae_a"] / p["mae_b"])
        p = p.replace([np.inf, -np.inf], np.nan)
        p = p[p["n_bars"] >= r5.MIN_BARS_DAY[rule]].dropna(
            subset=r5.XVARS + list(r5.COMPS) + ["lr"]
        )
        raw = {x: {"mean": float(p[x].mean()), "sd": float(p[x].std(ddof=0))} for x in r5.XVARS}
        Z = np.column_stack([(p[x] - raw[x]["mean"]) / raw[x]["sd"] for x in r5.XVARS])
        ent = p.index.get_level_values("symbol").to_numpy()
        day = p.index.get_level_values("date").to_numpy()
        fe = r5.driscoll_kraay(p["lr"].to_numpy(float), Z, day, entity=ent)
        res[rule] = {
            "n_coin_days": len(p),
            "n_coins": len(np.unique(ent)),
            "n_days": len(np.unique(day)),
            "mean_lr": float(p["lr"].mean()),
            "share_lr_negative": float((p["lr"] < 0).mean()),
            "fe_dk": {
                "coef": r5._coef_table(fe, r5.XVARS),
                "r2_within": fe["r2"],
                "n_obs": fe["n"],
            },
        }
    return res


# ---------------------------- C5: return and sigma definitions (uncalibrated BVC only)
W7 = {"5min": 2016, "15min": 672, "1h": 168, "1d": 30}
C5_KEYS = [
    "M0b_median",
    "M3_bvc_normal",
    "M4_bvc_t",
    "M11_bvc1m_normal",
    "M10_bvc1m",
    "M3_cc",
    "M4_cc",
    "M11_cc",
    "M10_cc",
    "M3_7d",
    "M4_7d",
]


def _minute_bvc_cc(minutes: pd.DataFrame) -> pd.DataFrame:
    """As orderflow.bars.minute_features, but with the close-to-close minute return
    log(close_t / close_{t-1})."""
    from scipy.stats import norm
    from scipy.stats import t as tdist

    from orderflow import bars as ob
    from orderflow.estimators import T_DF

    # numpy stubs type np.log(Series) as ndarray; at runtime the ufunc returns a Series
    r = cast(pd.Series, np.log(minutes["close"] / minutes["close"].shift(1)))
    sig = r.rolling(ob.MINUTE_WINDOW, min_periods=ob.MINUTE_MIN_PERIODS).std().shift(1)
    z = (r / sig).replace([np.inf, -np.inf], np.nan)
    m = pd.DataFrame(
        {"bvc_t": tdist.cdf(z, T_DF), "bvc_n": norm.cdf(z), "volume": minutes["volume"]},
        index=minutes.index,
    )
    m.loc[z.isna(), ["bvc_t", "bvc_n"]] = np.nan
    return m


def _zsig(r: pd.Series, w: int) -> pd.Series:
    s = r.rolling(w, min_periods=w // 2).std().shift(1)
    return (r / s).replace([np.inf, -np.inf], np.nan)


def c5_returns() -> dict[str, Any]:
    from scipy.stats import norm
    from scipy.stats import t as tdist

    from orderflow import bars as ob
    from orderflow.estimators import T_DF

    main_coins, _dev = r5.coin_lists()
    acc: dict[str, dict[str, Any]] = {
        rule: {"n": 0, "n_main": 0, "sy": 0.0, "syy": 0.0, **{k: [0.0, 0.0] for k in C5_KEYS}}
        for rule in ob.RULES
    }
    gate = {rule: {"max_abs_z_diff": 0.0, "max_abs_M10_diff": 0.0} for rule in ob.RULES}
    for k_, c in enumerate(main_coins):
        minutes = ob.load_minutes(c)
        mf = ob.minute_features(minutes)
        mcc = _minute_bvc_cc(minutes)
        for rule in ob.RULES:
            p = pd.read_parquet(r5.pred_path(rule, c), columns=["y", "set", "z", *C5_KEYS[:5]])
            p = p[p["set"] == "main"]
            if not len(p):
                continue
            b = ob.aggregate(minutes, rule)
            # numpy stubs type np.log(Series) as ndarray; at runtime the ufunc returns a Series
            r_oc = cast(pd.Series, np.log(b["close"] / b["open"]))
            r_cc = cast(pd.Series, np.log(b["close"] / b["close"].shift(1)))
            z0 = _zsig(r_oc, ob.WINDOW[rule]).reindex(p.index)
            zc = _zsig(r_cc, ob.WINDOW[rule]).reindex(p.index)
            z7 = _zsig(r_oc, W7[rule]).reindex(p.index)
            m0 = ob.minute_bvc(mf, rule).reindex(p.index)
            m1 = ob.minute_bvc(mcc, rule).reindex(p.index)
            g = gate[rule]
            g["max_abs_z_diff"] = max(
                g["max_abs_z_diff"],
                float(
                    np.nanmax(
                        np.abs(z0.clip(-ob.CLIP, ob.CLIP).to_numpy() - p["z"].to_numpy(float))
                    )
                ),
            )
            g["max_abs_M10_diff"] = max(
                g["max_abs_M10_diff"],
                float(np.nanmax(np.abs(m0["bvc1m_t"].to_numpy() - p["M10_bvc1m"].to_numpy(float)))),
            )
            est = {k: p[k].to_numpy(float) for k in C5_KEYS[:5]}
            est.update(
                {
                    "M3_cc": norm.cdf(zc.to_numpy()),
                    "M4_cc": tdist.cdf(zc.to_numpy(), T_DF),
                    "M11_cc": m1["bvc1m_n"].to_numpy(),
                    "M10_cc": m1["bvc1m_t"].to_numpy(),
                    "M3_7d": norm.cdf(z7.to_numpy()),
                    "M4_7d": tdist.cdf(z7.to_numpy(), T_DF),
                }
            )
            for kk, zs in (("M3_cc", zc), ("M4_cc", zc), ("M3_7d", z7), ("M4_7d", z7)):
                est[kk][zs.isna().to_numpy()] = np.nan
            y = p["y"].to_numpy(float)
            ok = np.isfinite(y) & np.all([np.isfinite(v) for v in est.values()], axis=0)
            a = acc[rule]
            a["n_main"] += len(y)
            a["n"] += int(ok.sum())
            a["sy"] += float(y[ok].sum())
            a["syy"] += float((y[ok] ** 2).sum())
            for kk, v in est.items():
                e = v[ok] - y[ok]
                a[kk][0] += float((e**2).sum())
                a[kk][1] += float(np.abs(e).sum())
        if k_ % 20 == 0:
            r5.log("C5", k_, c)
    out: dict[str, Any] = {"gate": gate, "sigma_window_7d_bars": W7, "results": {}}
    for rule, a in acc.items():
        n = a["n"]
        var = a["syy"] / n - (a["sy"] / n) ** 2
        out["results"][rule] = {
            "n_main_rows": a["n_main"],
            "n_common_rows": n,
            **{k: {"r2": 1.0 - a[k][0] / n / var, "mae": a[k][1] / n} for k in C5_KEYS},
        }
    if max(max(v.values()) for v in gate.values()) > 1e-4:
        raise SystemExit(f"C5 gate failed: {gate}")
    return out


def main(parts: list[str]) -> None:
    path = Path(OUT, "report6.json")
    res = json.loads(path.read_text()) if path.exists() else {}
    if "C1" in parts:
        res["C1_placebo_diff"] = c1_placebo_diff()
    if "C3" in parts or "C4" in parts:
        data = r5.collect(list(r5.RULES2), with_dev=False)
        res["gate_C3_C4"] = gate_mae(data)
        if "C3" in parts:
            res["C3_funding_actual"] = r5.clean(c3_funding(data))
        if "C4" in parts:
            res["C4_logratio"] = r5.clean(c4_logratio(data))
    if "C5" in parts:
        res["C5_returns"] = r5.clean(c5_returns())
    with path.open("w") as fh:
        json.dump(res, fh, indent=1)
    print("written", path, sorted(res))


if __name__ == "__main__":
    main(sys.argv[1:] or ["C1"])
