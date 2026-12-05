"""Daily features from 1-minute bars and the point-in-time universe.

Day t is the UTC calendar day [00:00, 24:00). Every feature dated t uses only
bars inside day t, so a model deciding at the end of day t (executing at the
open of day t+1, as in the thesis backtester) may use features up to t.

Features per (date, symbol):
  rv        realized variance, sum of squared 5-minute log returns
  rs_pos    upside semivariance (5-minute returns > 0)
  rs_neg    downside semivariance
  bv        bipower variation, (pi/2) * sum |r_i||r_{i-1}| (Barndorff-Nielsen & Shephard 2004)
  jump      max(rv - bv, 0)
  rq        realized quarticity, (M/3) * sum r_i^4 (used by HARQ)
  open      price at 00:00 (first 1-minute open of the day)
  ret_oc    log(close / open) within the day
  qvol      quote volume (USDT)
  trades    number of trades (Binance "count")
  taker_buy taker-buy share of quote volume
  minutes   number of 1-minute bars present (1440 for a complete day)

Funding (added in ``panel``):
  funding   summed funding rate of the snapshots settled during day t (00:00,
            08:00, 16:00 UTC), i.e. known at the close of t; positive = longs
            pay. From data/broad_universe/funding (experiments/broad_universe_data.py
            build), grouped by portfolio_system.data_bundle.load_funding_known.

Target and holding returns are built in ``panel``: ret_oo[t] is the
open-to-open simple return from the open of t+1 to the open of t+2, i.e. the
return earned by a position decided at the end of day t.
"""

from __future__ import annotations

import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MINUTE_DIR = os.path.join(ROOT, 'data', 'minute_um')
PQ_DIR = os.path.join(MINUTE_DIR, 'parquet')
FEATURES_PATH = os.path.join(MINUTE_DIR, 'daily_features.parquet')
MEMBERSHIP_PATH = os.path.join(MINUTE_DIR, 'membership_top30.csv')
FUNDING_DIR = os.path.join(ROOT, 'data', 'broad_universe', 'funding')
LAST_DAY = pd.Timestamp('2026-08-31')
MIN_MINUTES = 1300  # days with fewer bars are marked incomplete (rv set to NaN)


def daily_features_from_minutes(bars: pd.DataFrame) -> pd.DataFrame:
    """Aggregate one symbol's 1-minute bars (any span of whole days) to daily features."""
    bars = bars.set_index('open_time').sort_index()
    day = bars.index.floor('D')
    close5 = bars['close'].resample('5min').last().dropna()
    r5 = np.log(close5).diff()
    # keep only returns whose both endpoints fall in the same UTC day
    r5 = r5[r5.index.floor('D') == (r5.index - pd.Timedelta('5min')).floor('D')].dropna()
    d5 = r5.index.floor('D')
    abs_r = r5.abs()
    lag_abs = abs_r.groupby(d5).shift(1)
    parts = pd.DataFrame({
        'r2': r5 ** 2,
        'r2_pos': (r5 ** 2).where(r5 > 0, 0.0),
        'r2_neg': (r5 ** 2).where(r5 < 0, 0.0),
        'r4': r5 ** 4,
        'bp': abs_r * lag_abs,
    }).groupby(d5)
    sums = parts.sum(min_count=1)
    n5 = parts['r2'].count()
    out = pd.DataFrame({
        'rv': sums['r2'],
        'rs_pos': sums['r2_pos'],
        'rs_neg': sums['r2_neg'],
        'bv': (np.pi / 2.0) * sums['bp'],
        'rq': sums['r4'] * n5 / 3.0,
    })
    out['jump'] = (out['rv'] - out['bv']).clip(lower=0.0)
    grouped = bars.groupby(day)
    out['open'] = grouped['open'].first()
    out['ret_oc'] = np.log(grouped['close'].last() / grouped['open'].first())
    out['qvol'] = grouped['quote_volume'].sum()
    out['trades'] = grouped['count'].sum().astype(float)
    out['taker_buy'] = grouped['taker_buy_quote_volume'].sum() / out['qvol'].replace(0.0, np.nan)
    out['minutes'] = grouped['close'].count()
    incomplete = out['minutes'] < MIN_MINUTES
    out.loc[incomplete, ['rv', 'rs_pos', 'rs_neg', 'bv', 'rq', 'jump']] = np.nan
    out.index = out.index.tz_localize(None) if out.index.tz is not None else out.index
    out.index.name = 'date'
    return out


def _symbol_features(symbol: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(PQ_DIR, symbol, '*.parquet')))
    frames = [pd.read_parquet(f) for f in files]
    bars = pd.concat(frames, ignore_index=True).drop_duplicates('open_time')
    feats = daily_features_from_minutes(bars)
    feats = feats.loc[:LAST_DAY]
    feats.insert(0, 'symbol', symbol)
    return feats.reset_index()


def build_daily_features(workers: int = 6, out_path: str = FEATURES_PATH) -> pd.DataFrame:
    symbols = sorted(os.path.basename(d) for d in glob.glob(os.path.join(PQ_DIR, '*')) if os.path.isdir(d))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        frames = list(pool.map(_symbol_features, symbols))
    feats = pd.concat(frames, ignore_index=True).sort_values(['date', 'symbol'])
    feats.to_parquet(out_path, compression='zstd', index=False)
    print(f'{len(symbols)} symbols, {len(feats)} symbol-days -> {out_path}', flush=True)
    return feats


def load_membership(path: str = MEMBERSHIP_PATH) -> pd.DataFrame:
    """Boolean date x symbol frame: in the point-in-time top-30 universe that day
    (ranked on trailing 30-day quote volume including that day, so known only at that
    day's close; see broad_universe_data.volume_ranks and minute_universe_data)."""
    member = pd.read_csv(path, index_col=0, parse_dates=True)
    member.index = member.index.tz_localize(None) if member.index.tz is not None else member.index
    return member.astype(bool).loc[:LAST_DAY]


def funding_known(index: pd.MultiIndex, funding_dir: str = FUNDING_DIR) -> pd.Series:
    """Funding settled by the close of each (date, symbol) in ``index``. Every symbol must
    have a funding file: a missing file would otherwise read as zero funding. A calendar
    month without any snapshot in the archive is missing data, not zero funding, and is
    returned as NaN (2026-11-30: 22 of the 3,809 symbol-months the top-30 panel needs, for
    ICPUSDT 2021-06..2022-04, TLMUSDT 2021-09..2022-02, BNXUSDT 2022-10..2023-01,
    LITUSDT 2025-11; the archive has no fundingRate file for them)."""
    import sys
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from portfolio_system.data_bundle import load_funding_known

    symbols = sorted(index.get_level_values('symbol').unique())
    missing = [s for s in symbols if not os.path.exists(os.path.join(funding_dir, f'{s}.csv'))]
    if missing:
        raise FileNotFoundError(f'no funding file for {len(missing)} symbols (e.g. {missing[:5]}) in {funding_dir}; '
                                'run python experiments/broad_universe_data.py build')
    dates = index.get_level_values('date')
    wide = load_funding_known(funding_dir, pd.date_range(dates.min(), dates.max(), freq='D'), symbols)
    long = wide.stack()
    long.index.names = ['date', 'symbol']
    long = long.reindex(index)
    covered = set()
    for symbol in symbols:
        stamps = pd.read_csv(os.path.join(funding_dir, f'{symbol}.csv'), usecols=['timestamp'])['timestamp']
        stamps = pd.to_datetime(stamps.astype(str).str.split('.').str[0], format='ISO8601')
        covered.update((symbol, m) for m in stamps.dt.to_period('M').unique())
    months = index.get_level_values('date').to_period('M')
    has_month = [(s, m) in covered for s, m in zip(index.get_level_values('symbol'), months)]
    return long.where(np.array(has_month))


def panel(features: pd.DataFrame | None = None, membership: pd.DataFrame | None = None,
          funding: pd.Series | None = None) -> pd.DataFrame:
    """Long panel indexed by (date, symbol) with features, the next-day target and
    the holding return, restricted to symbol-days in the universe.

    target_rv  rv of day t+1 (the variance the model forecasts at the end of day t)
    ret_oo     open(t+2) / open(t+1) - 1, the return of a position decided at end of t
    in_univ    membership on day t: the ranking uses trailing volume known at the
               close of day t, so it is available when the day-t decision is made.
               (Using day t+1 membership would be look-ahead.)
    """
    feats = pd.read_parquet(FEATURES_PATH) if features is None else features
    member = load_membership() if membership is None else membership
    feats = feats.sort_values(['symbol', 'date']).set_index(['symbol', 'date'])
    g = feats.groupby(level='symbol')
    feats['target_rv'] = g['rv'].shift(-1)
    open_next = g['open'].shift(-1)
    open_next2 = g['open'].shift(-2)
    feats['ret_oo'] = open_next2 / open_next - 1.0
    stacked = member.stack()
    stacked.index.names = ['date', 'symbol']
    feats = feats.swaplevel().sort_index()
    feats['in_univ'] = stacked.reindex(feats.index).fillna(False).astype(bool)
    feats['funding'] = funding_known(feats.index) if funding is None else funding.reindex(feats.index)
    return feats
