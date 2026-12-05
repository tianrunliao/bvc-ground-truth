from typing import cast

import numpy as np
import pandas as pd
import pytest
import torch

from orderflow import bars as ob
from orderflow import downstream as ds
from orderflow import estimators as est
from orderflow import evaluate as ev
from orderflow import learned as lr


def _minutes(n: int = 3 * 1440, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="1min")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    open_ = np.r_[100.0, close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 5e-4, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 5e-4, n))
    vol = rng.uniform(1, 10, n)
    tb = vol * rng.uniform(0.2, 0.8, n)
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "taker_buy_volume": tb,
        },
        index=idx,
    )


def test_aggregate_sums_and_ohlc() -> None:
    m = _minutes()
    b = ob.aggregate(m, "1h")
    first = m.iloc[:60]
    assert b["open"].iloc[0] == first["open"].iloc[0]
    assert b["close"].iloc[0] == first["close"].iloc[-1]
    assert b["high"].iloc[0] == first["high"].max() and b["low"].iloc[0] == first["low"].min()
    assert b["volume"].iloc[0] == pytest.approx(first["volume"].sum())
    assert b["taker_buy_volume"].iloc[0] == pytest.approx(first["taker_buy_volume"].sum())


def test_features_use_only_current_and_past_bars() -> None:
    m = _minutes()
    b = ob.aggregate(m, "5min")
    f = ob.features(b, "5min")
    k = 500
    b2 = b.copy()
    b2.iloc[k + 1 :, :] = b2.iloc[k + 1 :, :] * np.array([1.3, 1.5, 0.7, 1.2, 9.0, 0.1])
    f2 = ob.features(b2, "5min")
    cols = [*ob.FEATURES, "y"]
    pd.testing.assert_frame_equal(f[cols].iloc[: k + 1], f2[cols].iloc[: k + 1])
    assert f["usable"].iloc[: ob.SEQ_LEN - 1].sum() == 0


def test_target_is_taker_share() -> None:
    m = _minutes()
    b = ob.aggregate(m, "1h")
    f = ob.features(b, "1h")
    assert np.allclose(f["y"], b["taker_buy_volume"] / b["volume"])


def test_classic_estimators() -> None:
    f = pd.DataFrame({"r": [0.01, -0.01, 0.0], "z": [1.0, -1.0, 0.0], "clv": [0.9, 0.1, 0.5]})
    c = est.classic(f)
    assert list(c["M1_tick"]) == [1.0, 0.0, 0.5]
    assert c["M3_bvc_normal"].iloc[2] == pytest.approx(0.5) and c["M4_bvc_t"].iloc[
        2
    ] == pytest.approx(0.5)
    assert c["M4_bvc_t"].iloc[0] > 0.5 > c["M4_bvc_t"].iloc[1]
    assert (c["M0_const"] == 0.5).all()


def test_calibration_recovers_linear_map() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 5000)
    y = 0.3 + 0.4 * x + rng.normal(0, 0.01, 5000)
    a, b = est.fit_calibration(x, y)
    assert a == pytest.approx(0.3, abs=0.01) and b == pytest.approx(0.4, abs=0.01)
    assert est.apply_calibration([5.0], (0.3, 0.4))[0] == 1.0


def test_windows_end_at_the_bar_itself() -> None:
    mat = np.arange(40 * 2, dtype=np.float32).reshape(40, 2)
    w = ob.windows(mat, np.array([31, 39]))
    assert w.shape == (2, ob.SEQ_LEN, 2)
    assert np.array_equal(w[0, -1], mat[31]) and np.array_equal(w[0, 0], mat[0])
    with pytest.raises(ValueError):
        ob.windows(mat, np.array([30]))


def test_vpin_extremes_and_shared_buckets() -> None:
    vol = np.ones(400)
    size = np.full(400, 4.0)
    ids = ds.bucket_ids(vol, size)
    assert ids[3] == 0 and ids[4] == 1 and ids.max() == 99 + (400 % 4 != 0)
    out = ds.vpin(vol, {"buy": np.ones(400), "half": np.full(400, 0.5)}, size, n=10)
    assert np.allclose(out["buy"], 1.0) and np.allclose(out["half"], 0.0)


def test_daily_oi() -> None:
    oi = ds.daily_oi([1.0, 0.0, 0.75], [1.0, 1.0, 2.0], ["d1", "d1", "d2"], ["A", "A", "A"])
    assert oi.loc[("d1", "A")] == pytest.approx(0.0) and oi.loc[("d2", "A")] == pytest.approx(0.5)


def test_daily_differential_and_one_sided_test() -> None:
    rng = np.random.default_rng(0)
    n = 4000
    date = np.repeat(pd.date_range("2023-01-01", periods=200), 20)
    sym = np.tile(np.repeat(["A", "B"], 10), 200)
    a = rng.uniform(0, 0.1, n)
    b = a + 0.01 + rng.normal(0, 0.005, n)
    d = ev.daily_differential(a, b, date, sym)
    assert len(d) == 200 and d.mean() == pytest.approx(-0.01, abs=1e-3)
    r = ev.one_sided_less(d)
    assert r["t"] < -10 and r["p_one_sided"] < 1e-6
    assert ev.symbol_win_share(a, b, sym) == 1.0


def test_networks_output_shares_and_learn() -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (4000, ob.SEQ_LEN, len(ob.SEQ_FEATURES))).astype(np.float32)
    y = (1 / (1 + np.exp(-X[:, -1, 0]))).astype(np.float32)  # depends on the last bar's z only
    for kind in ("lstm", "mamba"):
        untrained = lr.make_model(kind, X.shape[-1]).eval()
        with torch.no_grad():
            p0 = untrained(torch.from_numpy(X[:256])).numpy()
        assert p0.shape == (256,) and ((p0 > 0) & (p0 < 1)).all()
        m = lr.train_nn(kind, X, y, seed=0, dev=torch.device("cpu"), epochs=8, batch=256)
        p = lr.predict_nn(m, X[:1000], dev=torch.device("cpu"))
        assert np.abs(p - y[:1000]).mean() < 0.5 * np.abs(p0[:256] - y[:256]).mean() + 0.02
    flat = X[:, -1, :]
    m = lr.train_nn(
        "mlp",
        np.concatenate([flat, flat[:, :2]], axis=1),
        y,
        seed=0,
        dev=torch.device("cpu"),
        epochs=5,
        batch=256,
    )
    assert lr.predict_nn(
        m, np.concatenate([flat, flat[:, :2]], axis=1)[:10], dev=torch.device("cpu")
    ).shape == (10,)


def test_select_df_picks_the_generating_distribution() -> None:
    from scipy.stats import t as tdist

    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 20000)
    y = tdist.cdf(z, 1.0)
    df, maes = est.select_df(z, y)
    assert df == 1.0 and maes[1.0] < 1e-12
    assert est.bvc_df([0.0], None)[0] == pytest.approx(0.5)


def test_minute_bvc_is_volume_weighted_and_causal() -> None:
    m = _minutes(n=2 * 1440)
    mf = ob.minute_features(m)
    assert mf["z"].iloc[:719].isna().all()  # needs 720 earlier minutes
    mb = ob.minute_bvc(mf, "1h")
    hour = mf.loc["2022-01-02 05:00":"2022-01-02 05:59"]
    expect = (hour["volume"] * hour["bvc_t"]).sum() / hour["volume"].sum()
    assert mb.loc["2022-01-02 05:00", "bvc1m_t"] == pytest.approx(expect)
    m2 = m.copy()
    m2.loc["2022-01-02 06:00":, ["open", "close", "high", "low"]] *= 1.7
    mb2 = ob.minute_bvc(ob.minute_features(m2), "1h")
    assert mb2.loc[:"2022-01-02 05:00", "bvc1m_t"].equals(mb.loc[:"2022-01-02 05:00", "bvc1m_t"])


def test_intrabar_windows_align_minutes_with_hours() -> None:
    m = _minutes(n=2 * 1440)
    mf = ob.minute_features(m)
    b = ob.aggregate(m, "1h")
    X, full = ob.intrabar_windows(mf, cast(pd.DatetimeIndex, b.index))
    assert X.shape == (len(b), ob.INTRABAR_LEN, len(ob.INTRABAR_FEATURES))
    k = b.index.get_loc(pd.Timestamp("2022-01-02 05:00"))
    assert full[k] and not full[:11].any()  # first 12 hours lack sigma
    t = (
        mf.loc["2022-01-02 05:17", ob.INTRABAR_FEATURES]  # type: ignore[index]  # stubs reject str row + column list
        .to_numpy(dtype=np.float32)
        .clip(-ob.CLIP, ob.CLIP)
    )
    assert np.allclose(X[k, 17], t)


def test_block_bootstrap_and_weighted_mae() -> None:
    rng = np.random.default_rng(0)
    date = np.repeat(pd.date_range("2023-01-01", periods=300), 10)
    b = rng.uniform(0.05, 0.15, 3000)
    a = 0.8 * b
    lo, hi = ev.block_bootstrap_reduction(a, b, date, reps=200)
    assert lo == pytest.approx(0.2, abs=1e-9) and hi == pytest.approx(0.2, abs=1e-9)
    assert ev.weighted_mae([0.5, 0.7], [0.5, 0.5], [3.0, 1.0]) == pytest.approx(0.05)


def test_vpin_detail_concentration_index() -> None:
    vol = np.ones(400)
    roll, bucket = ds.vpin_detail(vol, {"buy": np.ones(400)}, np.full(400, 4.0), n=10)
    assert np.allclose(roll["vc"], 0.5)  # four equal bars per bucket: sqrt(4)/4
    assert np.allclose(roll["buy"], 1.0) and np.allclose(bucket["buy"], 1.0)


def test_equal_buckets_split_bars_by_volume() -> None:
    vol = np.array(
        [0.5, 0.5, 1.0, 0.25, 0.75, 0.3]
    )  # bucket size 1: buckets {0,1}, {2}, {3,4}; last 0.3 dropped
    s = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 1.0])
    b = ds.equal_buckets(vol, np.ones(6), {"y": s})
    assert len(b) == 3
    assert np.allclose(b["y"], [0.0, 1.0, 0.5])
    assert np.allclose(b["vc"], [np.sqrt(0.5), 1.0, np.sqrt(0.25**2 + 0.75**2)])
    # one bar spanning 2.5 buckets is split; bucket size varies with the bar
    b2 = ds.equal_buckets(np.array([2.5, 1.0]), np.array([1.0, 2.0]), {"y": np.array([1.0, 0.0])})
    # units: 2.5 then 0.5 -> buckets [0,1), [1,2), [2,3) = 0.5 of bar 0 and 0.5 of bar 1
    assert len(b2) == 3
    assert np.allclose(b2["y"], [1.0, 1.0, 0.0])
    r, _ = ds.vpin_equal(np.ones(60), {"y": np.ones(60)}, np.ones(60))
    assert len(r) == 11 and np.allclose(r["y"], 1.0)


# ------------------------------------------------- report5 (analysis addendum B): DK and elasticity
def _nw_ols(y: np.ndarray, X: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray]:
    """Plain time-series OLS with Newey-West (Bartlett) covariance, written out independently."""
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    u = X * (y - X @ b)[:, None]
    S = u.T @ u
    for lag in range(1, lags + 1):
        G = u[lag:].T @ u[:-lag]
        S += (1 - lag / (lags + 1)) * (G + G.T)
    return b, np.sqrt(np.diag(XtXi @ S @ XtXi))


def test_driscoll_kraay_one_unit_equals_newey_west_ols() -> None:
    from orderflow import report5 as r5
    from selectivity.stats import newey_west_t

    rng = np.random.default_rng(0)
    T = 600
    x = np.zeros(T)
    e = np.zeros(T)
    for t in range(1, T):  # serially correlated regressor and error
        x[t] = 0.6 * x[t - 1] + rng.normal()
        e[t] = 0.5 * e[t - 1] + rng.normal()
    y = 1.0 + 0.3 * x + e
    X = np.column_stack([np.ones(T), x])
    days = pd.date_range("2023-01-01", periods=T)
    dk = r5.driscoll_kraay(y, X, days, lags=7)
    b, se = _nw_ols(y, X, 7)
    assert np.allclose(dk["beta"], b) and np.allclose(dk["se"], se)
    # constant only: the t of the mean equals selectivity.stats.newey_west_t with the same lags
    dk0 = r5.driscoll_kraay(y, np.ones((T, 1)), days, lags=7)
    assert dk0["t"][0] == pytest.approx(newey_west_t(pd.Series(y), lags=7)[0], rel=1e-10)
    # fixed effects with one unit = Newey-West OLS of the demeaned variables without a constant
    fe = r5.driscoll_kraay(y, x[:, None], days, entity=np.zeros(T, dtype=int), lags=7)
    b2, se2 = _nw_ols(y - y.mean(), (x - x.mean())[:, None], 7)
    assert np.allclose(fe["beta"], b2) and np.allclose(fe["se"], se2)
    # row order does not matter
    perm = rng.permutation(T)
    dkp = r5.driscoll_kraay(y[perm], X[perm], days[perm], lags=7)
    assert np.allclose(dkp["se"], dk["se"])


def test_driscoll_kraay_iid_close_to_white() -> None:
    from orderflow import report5 as r5

    rng = np.random.default_rng(1)
    N, T = 30, 2000
    ent = np.repeat(np.arange(N), T)
    day = np.tile(np.arange(T), N)
    x = rng.normal(size=N * T)
    y = 0.2 * x + rng.normal(size=N * T)
    X = np.column_stack([np.ones(N * T), x])
    dk = r5.driscoll_kraay(y, X, day, lags=7)
    w = r5.white_ols(y, X)
    assert np.allclose(dk["beta"], w["beta"])
    assert dk["se"][1] / w["se"][1] == pytest.approx(1.0, abs=0.1)
    fe = r5.driscoll_kraay(y, x[:, None], day, entity=ent, lags=7)
    assert fe["se"][0] / w["se"][1] == pytest.approx(1.0, abs=0.1)


def test_fe_ols_cluster_recovers_slope_with_coin_effects() -> None:
    from orderflow import report5 as r5

    rng = np.random.default_rng(2)
    coin = np.repeat(np.arange(50), 40)
    x = rng.normal(size=2000) + coin * 0.1
    y = (
        5.0 * coin + 0.7 * x + rng.normal(scale=0.1, size=2000)
    )  # large coin effects correlated with x
    f = r5.fe_ols_cluster(y, x, coin)
    assert f["beta"][0] == pytest.approx(0.7, abs=0.02) and f["clusters"] == 50 and f["se"][0] > 0


def test_elasticity_of_averaged_independent_signs_is_minus_half() -> None:
    from orderflow import report5 as r5

    rng = np.random.default_rng(3)
    coins, bars = 15, 6000
    n = np.round(np.exp(rng.uniform(np.log(5), np.log(5000), coins * bars))).astype(int)
    share = rng.binomial(n, 0.5) / n  # mean of n independent buy (1) / sell (0) signs
    flat = rng.uniform(0.2, 0.8, coins * bars)  # an "estimate" that does not shrink with n
    coin = np.repeat(np.arange(coins), bars)
    fits, cells = r5.elasticity(n, coin, {"y": share, "flat": flat})
    assert len(cells) == coins * 20 and cells["n"].min() >= 30
    assert fits["y"]["gamma"] == pytest.approx(-0.5, abs=0.03)
    assert fits["y"]["ci95"][0] < fits["y"]["gamma"] < fits["y"]["ci95"][1]
    assert fits["flat"]["gamma"] == pytest.approx(0.0, abs=0.03)
    # cells below the minimum size are dropped
    small = r5.elasticity_cells(
        n[:500], coin[:500], {"y": share[:500]}
    )  # 500 bars -> cells of 25 < 30
    assert len(small) == 0
