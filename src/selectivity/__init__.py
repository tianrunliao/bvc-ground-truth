"""Helpers taken from a related project on volatility forecasting with a nested state-space ladder.

Only the parts this repository uses are included: ``data.load_membership`` (point-in-time top-30
universe), ``stats.newey_west_t`` (HAC t-test of a mean) and ``ssm.LadderNet`` (the sequence core of the
Mamba-style and LSTM estimators in ``orderflow.learned``).
"""
