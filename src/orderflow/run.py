"""Pipeline: python -m orderflow.run train | predict | evaluate (research plan 06)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch

from orderflow import bars as ob
from orderflow import downstream as ds
from orderflow import estimators as est
from orderflow import learned as lr

ROOT = ob.ROOT
OUT = str(Path(ROOT) / "runs" / "orderflow")  # str: other modules join and format OUT
DEV = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "LINKUSDT",
    "AVAXUSDT",
    "LTCUSDT",
    "BNBUSDT",
]
TRAIN = ("2021-03-01", "2022-12-31")
TEST = ("2023-01-01", "2026-08-31")
NN_RULES = ("5min", "1h")
NN_KINDS = ("mlp", "lstm", "mamba")
METHODS = [
    "M0_const",
    "M1_tick",
    "M2_clv",
    "M3_bvc_normal",
    "M4_bvc_t",
    "M4b_bvc_tfit",
    "M5_bvc_cal",
    "M6_gbm",
    "M7_mlp",
    "M8_lstm",
    "M9_mamba",
]


def nn_flat(f: pd.DataFrame) -> np.ndarray:
    return np.nan_to_num(f[ob.FEATURES].to_numpy(dtype=np.float32), nan=0.0).clip(-ob.CLIP, ob.CLIP)


def test_coins() -> list[str]:
    from selectivity.data import load_membership

    m = load_membership().loc[TEST[0] : TEST[1]]
    coins = [c for c in m.columns[m.any(axis=0)] if c not in DEV and Path(ob.PQ_DIR, c).is_dir()]
    return sorted(coins)


def frames(symbol: str) -> dict:
    minutes = ob.load_minutes(symbol)
    return {rule: ob.features(ob.aggregate(minutes, rule), rule) for rule in ob.RULES}


def train() -> None:
    Path(OUT).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    data: dict[str, list[tuple[str, pd.DataFrame, np.ndarray]]] = {rule: [] for rule in ob.RULES}
    for s in DEV:
        for rule, f in frames(s).items():
            sel = f["usable"] & (f["date"] >= TRAIN[0]) & (f["date"] <= TRAIN[1])
            data[rule].append((s, f, sel.to_numpy()))
        print("features", s, flush=True)
    log = {}
    for rule in ob.RULES:
        F = pd.concat([f[sel] for _, f, sel in data[rule]])
        coef = est.fit_calibration(est.classic(F)["M4_bvc_t"].to_numpy(), F["y"].to_numpy())
        t0 = time.time()
        gbm = lr.fit_gbm(F[ob.FEATURES].to_numpy(), F["y"].to_numpy())
        gbm.save_model(Path(OUT, f"gbm_{rule}.txt"))
        log[rule] = {"n_train": len(F), "calibration": coef, "gbm_seconds": time.time() - t0}
        if rule in NN_RULES:
            # global subsample of training rows, the same for every network and seed
            counts = [int(sel.sum()) for _, _, sel in data[rule]]
            total = sum(counts)
            take = np.sort(rng.choice(total, size=min(lr.NN_SAMPLE, total), replace=False))
            flat, seq, ys, offset = [], [], [], 0
            # counts has one entry per element of data[rule] (built from it above)
            for (_, f, sel), c in zip(data[rule], counts, strict=True):
                local = take[(take >= offset) & (take < offset + c)] - offset
                offset += c
                rows = np.flatnonzero(sel)[local]
                flat.append(nn_flat(f.iloc[rows]))
                seq.append(ob.windows(ob.seq_matrix(f), f["pos"].to_numpy()[rows]))
                ys.append(f["y"].to_numpy(dtype=np.float32)[rows])
            Xf, Xs, Y = np.concatenate(flat), np.concatenate(seq), np.concatenate(ys)
            log[rule]["n_nn"] = len(Y)
            for kind in NN_KINDS:
                for seed in lr.NN_SEEDS:
                    t0 = time.time()
                    model = lr.train_nn(kind, Xf if kind == "mlp" else Xs, Y, seed)
                    torch.save(model.state_dict(), Path(OUT, f"nn_{kind}_{rule}_s{seed}.pt"))
                    log[rule][f"{kind}_s{seed}_seconds"] = time.time() - t0
                    print(rule, kind, seed, round(time.time() - t0, 1), "s", flush=True)
        with Path(OUT, "train_log.json").open("w") as fh:
            json.dump(log, fh, indent=1)
        print(rule, log[rule], flush=True)


def select_df_stage() -> None:
    """M4b (plan revision 2026-12-02 ~05:53Z): choose the BVC t degrees of freedom on the training
    rows."""
    rows: dict[str, list[pd.DataFrame]] = {rule: [] for rule in ob.RULES}
    for s in DEV:
        for rule, f in frames(s).items():
            sel = f["usable"] & (f["date"] >= TRAIN[0]) & (f["date"] <= TRAIN[1])
            rows[rule].append(f.loc[sel, ["z", "y"]])
    out = {}
    for rule in ob.RULES:
        F = pd.concat(rows[rule])
        df, maes = est.select_df(F["z"].to_numpy(), F["y"].to_numpy())
        out[rule] = {"df": df, "train_mae": maes}
        print(rule, df, flush=True)
    with Path(OUT, "df_select.json").open("w") as fh:
        json.dump(out, fh, indent=1)


def load_models() -> dict[str, dict[str, Any]]:
    import lightgbm as lgb

    with Path(OUT, "train_log.json").open() as fh:
        log = json.load(fh)
    with Path(OUT, "df_select.json").open() as fh:
        dfs = json.load(fh)
    models: dict[str, dict[str, Any]] = {}
    for rule in ob.RULES:
        models[rule] = {
            "cal": tuple(log[rule]["calibration"]),
            "df": dfs[rule]["df"],
            "gbm": lgb.Booster(model_file=Path(OUT, f"gbm_{rule}.txt")),
        }
        if rule in NN_RULES:
            for kind in NN_KINDS:
                nets = []
                for seed in lr.NN_SEEDS:
                    m = lr.make_model(
                        kind, len(ob.FEATURES) if kind == "mlp" else len(ob.SEQ_FEATURES)
                    )
                    m.load_state_dict(
                        torch.load(Path(OUT, f"nn_{kind}_{rule}_s{seed}.pt"), map_location="cpu")
                    )
                    nets.append(m.to(lr.device()).eval())
                models[rule][kind] = nets
    return models


def predict(symbols: list[str] | None = None) -> None:
    from selectivity.data import load_membership

    member = load_membership()
    models = load_models()
    coins = symbols or (DEV + test_coins())
    for rule in ob.RULES:
        Path(OUT, f"pred_{rule}").mkdir(parents=True, exist_ok=True)
    for s in coins:
        paths = {rule: Path(OUT, f"pred_{rule}", f"{s}.parquet") for rule in ob.RULES}
        if all(p.exists() for p in paths.values()):
            continue
        t0 = time.time()
        fr = frames(s)
        daily_vol = fr["1d"]["volume"]
        bucket = daily_vol.rolling(30, min_periods=15).mean().shift(1) / ds.VPIN_BUCKETS
        inu = member[s] if s in member.columns else pd.Series(False, index=member.index)
        for rule, f in fr.items():
            sel = f["usable"] & (f["date"] >= TEST[0]) & (f["date"] <= TEST[1])
            if s not in DEV:
                sel &= f["date"].map(inu).fillna(False).astype(bool)
            g = f[sel]
            out = pd.DataFrame(
                {
                    "date": g["date"],
                    "symbol": s,
                    "y": g["y"].astype("float32"),
                    "volume": g["volume"],
                    "set": "dev" if s in DEV else "main",
                },
                index=g.index,
            )
            if len(g):
                c = est.classic(g)
                for k in c.columns:
                    out[k] = c[k].astype("float32")
                out["M4b_bvc_tfit"] = est.bvc_df(g["z"], models[rule]["df"]).astype("float32")
                out["M5_bvc_cal"] = est.apply_calibration(
                    c["M4_bvc_t"], models[rule]["cal"]
                ).astype("float32")
                out["M6_gbm"] = np.clip(
                    models[rule]["gbm"].predict(g[ob.FEATURES].to_numpy()), 0, 1
                ).astype("float32")
                if rule in NN_RULES:
                    flat = nn_flat(g)
                    seq = ob.windows(ob.seq_matrix(f), g["pos"].to_numpy())
                    for kind, col in (
                        ("mlp", "M7_mlp"),
                        ("lstm", "M8_lstm"),
                        ("mamba", "M9_mamba"),
                    ):
                        X = flat if kind == "mlp" else seq
                        out[col] = np.mean(
                            [lr.predict_nn(m, X) for m in models[rule][kind]], axis=0
                        ).astype("float32")
                out["bucket"] = out["date"].map(bucket).astype("float32")
            out.to_parquet(paths[rule])
        print(s, int(fr["5min"]["usable"].sum()), round(time.time() - t0, 1), "s", flush=True)


# ---------------------------------------------------------------------------------------------
# Post-review analyses (plan section "审稿后的修订计划", 2026-12-02 07:08Z): R1-R4 models.
# ---------------------------------------------------------------------------------------------
INTRA_KINDS = ("lstm", "mamba")
CAL_SOURCES = {
    "M1c_tick_cal": "M1_tick",
    "M2c_clv_cal": "M2_clv",
    "M3c_bvcn_cal": "M3_bvc_normal",
    "M12_bvc1m_cal": "bvc1m_t",
}


def frames2(symbol: str) -> dict:
    minutes = ob.load_minutes(symbol)
    mf = ob.minute_features(minutes)
    out: dict[str, Any] = {}
    for rule in ob.RULES:
        f = ob.features(ob.aggregate(minutes, rule), rule, ob.minute_bvc(mf, rule))
        if rule == "1h":
            X, full = ob.intrabar_windows(mf, cast(pd.DatetimeIndex, f.index))
            f["full60"] = full
            out["intra"] = X
        out[rule] = f
    return out


def _cal_inputs(f: pd.DataFrame) -> pd.DataFrame:
    c = est.classic(f)
    c["bvc1m_t"] = f["bvc1m_t"]
    return c


def _x13(f: pd.DataFrame) -> np.ndarray:
    return np.column_stack([nn_flat(f), est.classic(f)["M4_bvc_t"].to_numpy()])


def _x14(f: pd.DataFrame) -> np.ndarray:
    return np.column_stack([nn_flat(f), f["bvc1m_t"].to_numpy()])


def _x15(f: pd.DataFrame) -> np.ndarray:
    return np.column_stack([f[ob.FEATURES].to_numpy(), f["bvc1m_t"].to_numpy()])


def train2() -> None:
    rows: dict[str, list[pd.DataFrame]] = {rule: [] for rule in ob.RULES}
    intra_X, intra_y = [], []
    for s in DEV:
        fr = frames2(s)
        for rule in ob.RULES:
            f = fr[rule]
            sel = f["usable2"] & (f["date"] >= TRAIN[0]) & (f["date"] <= TRAIN[1])
            rows[rule].append(f[sel])
            if rule == "1h":
                pick = (sel & f["full60"]).to_numpy()
                intra_X.append(fr["intra"][pick])
                intra_y.append(f["y"].to_numpy(dtype=np.float32)[pick])
        print("features2", s, flush=True)
    log = {}
    for rule in ob.RULES:
        F = pd.concat(rows[rule])
        y = F["y"].to_numpy()
        c = _cal_inputs(F)
        df_fine, maes = est.select_df(F["z"].to_numpy(), y, est.DF_GRID_FINE)
        log[rule] = {
            "n_train": len(F),
            "median": float(np.median(y)),
            "df_fine": df_fine,
            "df_fine_train_mae": maes,
            "cal": {k: est.fit_calibration(c[src].to_numpy(), y) for k, src in CAL_SOURCES.items()},
            "ols13": est.fit_ols(_x13(F), y).tolist(),
            "ols14": est.fit_ols(_x14(F), y).tolist(),
        }
        lr.fit_gbm(_x15(F), y).save_model(Path(OUT, f"gbm15_{rule}.txt"))
        print(rule, {k: log[rule][k] for k in ("n_train", "median", "df_fine")}, flush=True)
    X, Y = np.concatenate(intra_X), np.concatenate(intra_y)
    if len(Y) > lr.NN_SAMPLE:
        take = np.sort(np.random.default_rng(0).choice(len(Y), lr.NN_SAMPLE, replace=False))
        X, Y = X[take], Y[take]
    log["1h"]["n_intra"] = len(Y)
    for kind in INTRA_KINDS:
        for seed in lr.NN_SEEDS:
            t0 = time.time()
            m = lr.train_nn(kind, X, Y, seed)
            torch.save(m.state_dict(), Path(OUT, f"nn_intra_{kind}_1h_s{seed}.pt"))
            log["1h"][f"intra_{kind}_s{seed}_seconds"] = time.time() - t0
            print("intra", kind, seed, round(time.time() - t0, 1), "s", flush=True)
    with Path(OUT, "train2_log.json").open("w") as fh:
        json.dump(log, fh, indent=1)


def predict2(symbols: list[str] | None = None) -> None:
    import lightgbm as lgb

    from selectivity.data import load_membership

    member = load_membership()
    old = load_models()
    with Path(OUT, "train2_log.json").open() as fh:
        log2 = json.load(fh)
    gbm15 = {rule: lgb.Booster(model_file=Path(OUT, f"gbm15_{rule}.txt")) for rule in ob.RULES}
    intra = {}
    for kind in INTRA_KINDS:
        nets = []
        for seed in lr.NN_SEEDS:
            m = lr.make_model(kind, len(ob.INTRABAR_FEATURES))
            m.load_state_dict(
                torch.load(Path(OUT, f"nn_intra_{kind}_1h_s{seed}.pt"), map_location="cpu")
            )
            nets.append(m.to(lr.device()).eval())
        intra[kind] = nets
    coins = symbols or (DEV + test_coins())
    for rule in ob.RULES:
        Path(OUT, f"pred2_{rule}").mkdir(parents=True, exist_ok=True)
    for s in coins:
        paths = {rule: Path(OUT, f"pred2_{rule}", f"{s}.parquet") for rule in ob.RULES}
        if all(p.exists() for p in paths.values()):
            continue
        t0 = time.time()
        fr = frames2(s)
        bucket = fr["1d"]["volume"].rolling(30, min_periods=15).mean().shift(1) / ds.VPIN_BUCKETS
        inu = member[s] if s in member.columns else pd.Series(False, index=member.index)
        for rule in ob.RULES:
            f = fr[rule]
            sel = f["usable2"] & (f["date"] >= TEST[0]) & (f["date"] <= TEST[1])
            if s not in DEV:
                sel &= f["date"].map(inu).fillna(False).astype(bool)
            g = f[sel]
            L = log2[rule]
            out = pd.DataFrame(
                {
                    "date": g["date"],
                    "symbol": s,
                    "y": g["y"].astype("float32"),
                    "volume": g["volume"],
                    "set": "dev" if s in DEV else "main",
                    "z": g["z"].clip(-ob.CLIP, ob.CLIP).astype("float32"),
                },
                index=g.index,
            )
            if len(g):
                c = _cal_inputs(g)
                for k in ("M0_const", "M1_tick", "M2_clv", "M3_bvc_normal", "M4_bvc_t"):
                    out[k] = c[k].astype("float32")
                out["M0b_median"] = np.float32(L["median"])
                for k, src in CAL_SOURCES.items():
                    out[k] = est.apply_calibration(c[src], L["cal"][k]).astype("float32")
                out["M4b_bvc_tfit"] = est.bvc_df(g["z"], old[rule]["df"]).astype("float32")
                out["M4c_bvc_tfine"] = est.bvc_df(g["z"], L["df_fine"]).astype("float32")
                out["M5_bvc_cal"] = est.apply_calibration(c["M4_bvc_t"], old[rule]["cal"]).astype(
                    "float32"
                )
                out["M6_gbm"] = np.clip(
                    old[rule]["gbm"].predict(g[ob.FEATURES].to_numpy()), 0, 1
                ).astype("float32")
                out["M10_bvc1m"] = g["bvc1m_t"].astype("float32")
                out["M11_bvc1m_normal"] = g["bvc1m_n"].astype("float32")
                out["M13_ols"] = est.predict_ols(_x13(g), np.array(L["ols13"])).astype("float32")
                out["M14_ols_bvc1m"] = est.predict_ols(_x14(g), np.array(L["ols14"])).astype(
                    "float32"
                )
                out["M15_gbm_bvc1m"] = np.clip(gbm15[rule].predict(_x15(g)), 0, 1).astype("float32")
                if rule in NN_RULES:
                    flat = nn_flat(g)
                    seq = ob.windows(ob.seq_matrix(f), g["pos"].to_numpy())
                    for kind, col in (
                        ("mlp", "M7_mlp"),
                        ("lstm", "M8_lstm"),
                        ("mamba", "M9_mamba"),
                    ):
                        X = flat if kind == "mlp" else seq
                        ps = [lr.predict_nn(m, X) for m in old[rule][kind]]
                        # load_models builds one network per seed in lr.NN_SEEDS
                        for seed, p in zip(lr.NN_SEEDS, ps, strict=True):
                            out[f"{col}_s{seed}"] = p.astype("float32")
                        out[col] = np.mean(ps, axis=0).astype("float32")
                if rule == "1h":
                    out["full60"] = g["full60"].to_numpy()
                    Xi = fr["intra"][sel.to_numpy()]
                    for kind, col in (("lstm", "M16_intra_lstm"), ("mamba", "M17_intra_mamba")):
                        ps = [lr.predict_nn(m, Xi) for m in intra[kind]]
                        # intra[kind] holds one network per seed in lr.NN_SEEDS
                        for seed, p in zip(lr.NN_SEEDS, ps, strict=True):
                            out[f"{col}_s{seed}"] = p.astype("float32")
                        out[col] = np.mean(ps, axis=0).astype("float32")
                out["bucket"] = out["date"].map(bucket).astype("float32")
            out.to_parquet(paths[rule])
        print(s, round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "select_df", "predict", "train2", "predict2"])
    ap.add_argument("--symbols", nargs="*")
    a = ap.parse_args()
    {
        "train": train,
        "select_df": select_df_stage,
        "train2": train2,
        "predict2": lambda: predict2(a.symbols),
    }.get(a.stage, lambda: predict(a.symbols))()
