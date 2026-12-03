"""Yahoo Finance source (primary for stocks and indices).

Downloads with ``auto_adjust=False, actions=True``. For NSE stocks Yahoo's
``Close`` is already split- and bonus-adjusted (bonuses are recorded as
splits), and ``Adj Close`` additionally adjusts dividends, so it is ignored.
Raw prices are rebuilt from the ``Stock Splits`` column.

Because Yahoo adjusts as of the download date, a stock download must run
through the latest session for the raw reconstruction to be exact; the
updater always does this.
"""
from __future__ import annotations

import logging
import time
from datetime import date, timedelta
from typing import Callable, Optional

import numpy as np
import pandas as pd

from swing.common.config import Config
from swing.common.symbols import to_yahoo
from swing.data.corporate_actions import raw_from_adjusted
from swing.data.nse_http import SourceError
from swing.data.sources.base import DataSource, INDEX_COLUMNS, STOCK_COLUMNS

log = logging.getLogger("swing.data.yfinance")

_PRICE_FIELDS = {"Open", "High", "Low", "Close", "Volume"}


def _default_downloader(**kwargs) -> pd.DataFrame:
    import yfinance as yf

    return yf.download(**kwargs)


def _split_by_ticker(raw: pd.DataFrame, tickers: list[str]) -> dict[str, pd.DataFrame]:
    """Handle every column layout yfinance has used (flat, Ticker/Price, Price/Ticker)."""
    if raw is None or raw.empty:
        return {}
    if not isinstance(raw.columns, pd.MultiIndex):
        return {tickers[0]: raw} if len(tickers) == 1 else {}
    lvl0 = set(raw.columns.get_level_values(0))
    lvl1 = set(raw.columns.get_level_values(1))
    out: dict[str, pd.DataFrame] = {}
    for t in tickers:
        if t in lvl0:
            out[t] = raw[t]
        elif t in lvl1:
            out[t] = raw.xs(t, axis=1, level=1)
    return out


def normalize_yahoo_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Convert one ticker's yfinance frame into ``STOCK_COLUMNS`` (source='yfinance')."""
    if df is None or df.empty or not _PRICE_FIELDS <= set(df.columns):
        return pd.DataFrame(columns=STOCK_COLUMNS)
    df = df.dropna(subset=["Open", "High", "Low", "Close"], how="all")
    df = df.dropna(subset=["Close"])
    if df.empty:
        return pd.DataFrame(columns=STOCK_COLUMNS)
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    idx = idx.normalize()
    keep = ~idx.duplicated(keep="last")
    df, idx = df[keep], idx[keep]
    order = np.argsort(idx.to_numpy())
    df, idx = df.iloc[order], idx[order]
    out = pd.DataFrame({
        "date": idx,
        "open": df["Open"].to_numpy(float),
        "high": df["High"].to_numpy(float),
        "low": df["Low"].to_numpy(float),
        "close": df["Close"].to_numpy(float),
        "volume": df["Volume"].fillna(0).to_numpy(float),
    })
    splits = df["Stock Splits"] if "Stock Splits" in df.columns else pd.Series(0.0, index=df.index)
    split_ratio = pd.Series(splits.to_numpy(float)).replace(0.0, 1.0).fillna(1.0)
    out = raw_from_adjusted(out, split_ratio)
    out["source"] = "yfinance"
    return out[STOCK_COLUMNS]


class YFinanceSource(DataSource):
    name = "yfinance"

    def __init__(
        self,
        cfg: Config,
        downloader: Optional[Callable[..., pd.DataFrame]] = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        y = cfg["sources"]["yfinance"]
        self._suffix = y["suffix"]
        self._batch = int(y["batch_size"])
        self._retries = int(y["max_retries"])
        self._empty_retries = int(y["empty_response_retries"])
        self._backoff = [float(x) for x in y["backoff_seconds"]]
        self._timeout = float(y["timeout_seconds"])
        self._pause = float(y["pause_between_batches_seconds"])
        self._indices = dict(cfg["sources"]["indices"])
        self._download = downloader or _default_downloader
        self._sleep = sleep

    # ------------------------------------------------------------------
    def _download_with_retry(self, tickers: list[str], start: date, end: date) -> pd.DataFrame:
        """Empty data after retries returns an empty frame; only repeated exceptions set
        ``self._last_batch_error`` (a real outage)."""
        last_exc: Optional[Exception] = None
        self._last_batch_error = False
        empties = 0
        for attempt in range(self._retries + 1):
            try:
                raw = self._download(
                    tickers=tickers if len(tickers) > 1 else tickers[0],
                    start=start.isoformat(),
                    end=(end + timedelta(days=1)).isoformat(),  # yfinance end is exclusive
                    auto_adjust=False,
                    actions=True,
                    group_by="ticker",
                    progress=False,
                    threads=True,
                    timeout=self._timeout,
                )
                if raw is not None and not raw.empty:
                    return raw
                last_exc = SourceError("empty response")
                empties += 1
                if empties > self._empty_retries:
                    break
            except Exception as exc:  # network / parsing errors inside yfinance
                last_exc = exc
            if attempt < self._retries:
                wait = self._backoff[min(attempt, len(self._backoff) - 1)]
                log.info("yfinance batch of %d failed (%s); retry in %.0fs", len(tickers), last_exc, wait)
                self._sleep(wait)
        log.warning("yfinance batch failed after retries: %s", last_exc)
        self._last_batch_error = not isinstance(last_exc, SourceError)
        return pd.DataFrame()

    def fetch_ohlcv(self, symbols: list[str], start: date, end: date) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        if not symbols:
            return out
        batches, errored = 0, 0
        for i in range(0, len(symbols), self._batch):
            batch = symbols[i : i + self._batch]
            tickers = [to_yahoo(s, self._suffix) for s in batch]
            raw = self._download_with_retry(tickers, start, end)
            batches += 1
            errored += int(raw.empty and self._last_batch_error)
            per = _split_by_ticker(raw, tickers)
            for sym, t in zip(batch, tickers):
                frame = normalize_yahoo_frame(per.get(t))
                if not frame.empty:
                    out[sym] = frame
            if i + self._batch < len(symbols):
                self._sleep(self._pause)
        if batches and errored == batches:
            raise SourceError(f"yfinance failed (network/errors) for all {len(symbols)} symbols")
        return out

    def fetch_index(self, name: str, start: date, end: date) -> pd.DataFrame:
        ticker = self._indices[name]["yahoo"] if name in self._indices else name
        if not ticker:
            return pd.DataFrame(columns=INDEX_COLUMNS)
        raw = self._download_with_retry([ticker], start, end)
        per = _split_by_ticker(raw, [ticker])
        frame = normalize_yahoo_frame(per.get(ticker))
        if frame.empty:
            return pd.DataFrame(columns=INDEX_COLUMNS)
        frame["volume"] = frame["volume"].fillna(0.0)
        return frame[INDEX_COLUMNS].reset_index(drop=True)
