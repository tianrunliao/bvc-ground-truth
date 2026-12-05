"""Point-in-time universe of the related project (only the part this repository uses).

The membership file is built by scripts/minute_universe_data.py (plan) from the volume ranks of
scripts/broad_universe_data.py.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import cast

import pandas as pd

# Kept as os.path: ROOT stays a str, and abspath (unlike Path.resolve) leaves symlinks unresolved.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # noqa: PTH100, PTH120
MINUTE_DIR = str(Path(ROOT) / "data" / "minute_um")
MEMBERSHIP_PATH = str(Path(MINUTE_DIR) / "membership_top30.csv")
LAST_DAY = pd.Timestamp("2026-08-31")


def load_membership(path: str = MEMBERSHIP_PATH) -> pd.DataFrame:
    """Boolean date x symbol frame: in the point-in-time top-30 universe that day
    (ranked on trailing 30-day quote volume including that day, so known only at that
    day's close; see broad_universe_data.volume_ranks and minute_universe_data)."""
    member = pd.read_csv(path, index_col=0, parse_dates=True)
    idx = cast(pd.DatetimeIndex, member.index)
    member.index = idx.tz_localize(None) if idx.tz is not None else member.index
    return member.astype(bool).loc[:LAST_DAY]
