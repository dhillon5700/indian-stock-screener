"""Upstox API source — placeholder for a future broker-grade feed.

Implement :meth:`fetch_ohlcv` with the Upstox historical-candle API and return
``STOCK_COLUMNS`` frames (split/bonus adjusted + raw) to plug it in.
"""
from __future__ import annotations

from datetime import date

import pandas as pd

from swing.data.sources.base import DataSource


class UpstoxSource(DataSource):
    name = "upstox"

    def fetch_ohlcv(self, symbols: list[str], start: date, end: date) -> dict[str, pd.DataFrame]:
        raise NotImplementedError("Upstox source is a stub; set sources.upstox.enabled only once implemented")

    def fetch_index(self, name: str, start: date, end: date) -> pd.DataFrame:
        raise NotImplementedError("Upstox source is a stub")
