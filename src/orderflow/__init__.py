"""Recovering taker (buyer-initiated) volume shares from OHLCV bars.

Research plan (internal, not externally registered): docs/plans/RESEARCH_PLAN_anonymized.md.
Binance kline files report taker-buy volume, which is the ground truth y = taker_buy_volume / volume
of each bar. The estimators only use the bar's own OHLCV and earlier bars; nothing is forecast.
"""

__version__ = "1.0.0"
