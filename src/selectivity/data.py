"""Point-in-time universe of the related project (only the part this repository uses).

The membership file is built by scripts/minute_universe_data.py (plan) from the volume ranks of
scripts/broad_universe_data.py.
"""

from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MINUTE_DIR = os.path.join(ROOT, 'data', 'minute_um')
MEMBERSHIP_PATH = os.path.join(MINUTE_DIR, 'membership_top30.csv')
LAST_DAY = pd.Timestamp('2026-08-31')


def load_membership(path: str = MEMBERSHIP_PATH) -> pd.DataFrame:
    """Boolean date x symbol frame: in the point-in-time top-30 universe that day
    (ranked on trailing 30-day quote volume including that day, so known only at that
    day's close; see broad_universe_data.volume_ranks and minute_universe_data)."""
    member = pd.read_csv(path, index_col=0, parse_dates=True)
    member.index = member.index.tz_localize(None) if member.index.tz is not None else member.index
    return member.astype(bool).loc[:LAST_DAY]
