"""Pluggable data-source interface.

Price convention for stock frames (``STOCK_COLUMNS``):

* ``open/high/low/close/volume`` are split- and bonus-adjusted (never dividend-adjusted);
* ``raw_*`` are the values as printed that day;
* ``close = raw_close * adj_factor`` and ``volume = raw_volume / adj_factor``,
  so price x volume (turnover) is identical in both;
* ``split_ratio`` is the split/bonus ratio whose ex-date is that row
  (2.0 for a 1:1 bonus or a 2-for-1 split; 1.0 on ordinary days).

Frames are indexed 0..n-1 with a ``date`` column (``datetime64[ns]``, normalised,
no timezone), sorted ascending, one row per session.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

import pandas as pd

STOCK_COLUMNS = [
    "date", "open", "high", "low", "close", "volume",
    "raw_open", "raw_high", "raw_low", "raw_close", "raw_volume",
    "adj_factor", "split_ratio", "source",
]
INDEX_COLUMNS = ["date", "open", "high", "low", "close", "volume", "source"]


class DataSource(ABC):
    """A provider of daily OHLCV for NSE stocks and indices."""

    name: str = "abstract"

    @abstractmethod
    def fetch_ohlcv(self, symbols: list[str], start: date, end: date) -> dict[str, pd.DataFrame]:
        """Return ``{symbol: frame}`` with ``STOCK_COLUMNS`` for ``start..end`` inclusive.

        Symbols the source does not have are simply absent from the result.
        Raise only when the whole source is unavailable.
        """

    @abstractmethod
    def fetch_index(self, name: str, start: date, end: date) -> pd.DataFrame:
        """Return an index frame with ``INDEX_COLUMNS`` (empty if unavailable)."""


def empty_stock_frame() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in STOCK_COLUMNS}).astype(
        {"date": "datetime64[ns]", "source": "object"}
    )
