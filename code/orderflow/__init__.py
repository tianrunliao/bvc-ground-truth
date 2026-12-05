"""Recovering taker (buyer-initiated) volume shares from OHLCV bars.

Research plan (internal, not externally registered): RESEARCH_PLAN_anonymized.md in the package root.
Binance kline files report taker-buy volume, which is the ground truth y = taker_buy_volume / volume
of each bar. The estimators only use the bar's own OHLCV and earlier bars; nothing is forecast.
"""
