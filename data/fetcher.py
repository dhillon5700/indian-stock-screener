"""Central data access layer — all yfinance interactions go through here."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

from data.cache import CacheManager
from config.settings import Settings


# ---------------------------------------------------------------------------
@dataclass
class FundamentalData:
    symbol: str
    name: str
    sector: str
    industry: str
    market_cap: float             # in Crores (INR)
    current_price: float
    pe_ratio: Optional[float]
    pb_ratio: Optional[float]
    debt_equity: Optional[float]
    roe: Optional[float]
    revenue_growth_yoy: Optional[float]
    earnings_growth_yoy: Optional[float]
    peg_ratio: Optional[float]
    eps_ttm: Optional[float]
    eps_quarterly: list[float] = field(default_factory=list)    # newest first
    revenue_quarterly: list[float] = field(default_factory=list)
    week52_high: float = 0.0
    week52_low: float = 0.0
    avg_volume: float = 0.0
    promoter_holding: Optional[float] = None
    institutional_holding: Optional[float] = None
    analyst_target: Optional[float] = None
    beta: Optional[float] = None


@dataclass
class NewsItem:
    title: str
    summary: str
    published_at: datetime
    url: str
    sentiment_score: Optional[float] = None


# ---------------------------------------------------------------------------
class DataFetcher:
    def __init__(self, settings: Settings, cache: CacheManager) -> None:
        self.settings = settings
        self.cache = cache

    # ---- OHLCV --------------------------------------------------------
    def fetch_ohlcv_batch(
        self,
        symbols: list[str],
        period: str = "5y",
        interval: str = "1d",
        force_refresh: bool = False,
    ) -> dict[str, pd.DataFrame]:
        results: dict[str, pd.DataFrame] = {}
        pending: list[str] = []

        for sym in symbols:
            key = CacheManager.make_key(sym, "ohlcv", period, interval)
            if not force_refresh:
                cached = self.cache.get(key, self.settings.cache_ttl_price_hours)
                if cached is not None:
                    results[sym] = cached
                    continue
            pending.append(sym)

        if not pending:
            return results

        # Download in batches
        batch_size = self.settings.batch_size
        for i in range(0, len(pending), batch_size):
            batch = pending[i : i + batch_size]
            fetched = self._download_batch(batch, period, interval)
            for sym, df in fetched.items():
                if df is not None and not df.empty:
                    key = CacheManager.make_key(sym, "ohlcv", period, interval)
                    self.cache.set(key, df, self.settings.cache_ttl_price_hours)
                    results[sym] = df
            if i + batch_size < len(pending):
                time.sleep(self.settings.batch_delay_seconds)

        return results

    def fetch_ohlcv_single(
        self,
        symbol: str,
        period: str = "5y",
        interval: str = "1d",
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        key = CacheManager.make_key(symbol, "ohlcv", period, interval)
        if not force_refresh:
            cached = self.cache.get(key, self.settings.cache_ttl_price_hours)
            if cached is not None:
                return cached

        try:
            df = yf.download(
                symbol,
                period=period,
                interval=interval,
                auto_adjust=True,
                progress=False,
                timeout=30,
            )
            df = self._normalize_single(df)
        except Exception:
            df = pd.DataFrame()

        if not df.empty:
            self.cache.set(key, df, self.settings.cache_ttl_price_hours)
        return df

    def _download_batch(
        self, symbols: list[str], period: str, interval: str
    ) -> dict[str, pd.DataFrame]:
        if not symbols:
            return {}
        try:
            raw = yf.download(
                symbols,
                period=period,
                interval=interval,
                auto_adjust=True,
                group_by="ticker",
                progress=False,
                timeout=60,
            )
        except Exception:
            return {s: pd.DataFrame() for s in symbols}

        if len(symbols) == 1:
            df = self._normalize_single(raw)
            return {symbols[0]: df}

        out: dict[str, pd.DataFrame] = {}
        for sym in symbols:
            try:
                df = raw[sym].copy()
                df = self._normalize_single(df)
                out[sym] = df
            except Exception:
                out[sym] = pd.DataFrame()
        return out

    @staticmethod
    def _normalize_single(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        # Flatten MultiIndex columns if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna(how="all")
        df.index = pd.to_datetime(df.index)
        required = {"Open", "High", "Low", "Close", "Volume"}
        if not required.issubset(df.columns):
            return pd.DataFrame()
        return df[list(required)].copy()

    # ---- Fundamentals -------------------------------------------------
    def fetch_fundamentals(self, symbol: str) -> Optional[FundamentalData]:
        key = CacheManager.make_key(symbol, "fundamentals")
        cached = self.cache.get(key, self.settings.cache_ttl_fundamental_hours)
        if cached is not None:
            return cached

        fund = self._pull_fundamentals(symbol)
        if fund is not None:
            self.cache.set(key, fund, self.settings.cache_ttl_fundamental_hours)
        return fund

    def _pull_fundamentals(self, symbol: str) -> Optional[FundamentalData]:
        try:
            t = yf.Ticker(symbol)
            info = t.info or {}
        except Exception:
            return None

        # Market cap in Crores (1 Crore = 10M INR)
        mc_raw = info.get("marketCap") or 0
        mc_cr = mc_raw / 1e7   # rupees → crores (approximate; yfinance returns INR for .NS)

        # Quarterly EPS (newest first)
        eps_q: list[float] = []
        rev_q: list[float] = []
        try:
            qinc = t.quarterly_income_stmt
            if qinc is not None and not qinc.empty:
                if "Diluted EPS" in qinc.index:
                    eps_q = qinc.loc["Diluted EPS"].dropna().tolist()
                elif "Basic EPS" in qinc.index:
                    eps_q = qinc.loc["Basic EPS"].dropna().tolist()
                if "Total Revenue" in qinc.index:
                    rev_q = qinc.loc["Total Revenue"].dropna().tolist()
        except Exception:
            pass

        # Promoter proxy via major_holders
        promoter = None
        institutional = None
        try:
            mh = t.major_holders
            if mh is not None and not mh.empty:
                pct_col = mh.columns[0]
                for idx_val, label in zip(mh.index, mh[pct_col]):
                    if isinstance(label, str):
                        if "insiders" in label.lower():
                            promoter = _safe_float(mh.loc[idx_val, pct_col])
                        elif "institutions" in label.lower():
                            institutional = _safe_float(mh.loc[idx_val, pct_col])
        except Exception:
            pass

        # Analyst target
        analyst_target = None
        try:
            at = t.analyst_price_targets
            if at is not None:
                analyst_target = _safe_float(at.get("mean"))
        except Exception:
            pass

        return FundamentalData(
            symbol=symbol,
            name=info.get("longName") or info.get("shortName") or symbol,
            sector=info.get("sector") or "Unknown",
            industry=info.get("industry") or "Unknown",
            market_cap=mc_cr,
            current_price=_safe_float(info.get("currentPrice") or info.get("regularMarketPrice")) or 0.0,
            pe_ratio=_safe_float(info.get("trailingPE")),
            pb_ratio=_safe_float(info.get("priceToBook")),
            debt_equity=_safe_float(info.get("debtToEquity")),
            roe=_safe_float(info.get("returnOnEquity")),
            revenue_growth_yoy=_safe_float(info.get("revenueGrowth")),
            earnings_growth_yoy=_safe_float(info.get("earningsGrowth")),
            peg_ratio=_safe_float(info.get("pegRatio")),
            eps_ttm=_safe_float(info.get("trailingEps")),
            eps_quarterly=eps_q,
            revenue_quarterly=rev_q,
            week52_high=_safe_float(info.get("fiftyTwoWeekHigh")) or 0.0,
            week52_low=_safe_float(info.get("fiftyTwoWeekLow")) or 0.0,
            avg_volume=_safe_float(info.get("averageVolume")) or 0.0,
            promoter_holding=promoter,
            institutional_holding=institutional,
            analyst_target=analyst_target,
            beta=_safe_float(info.get("beta")),
        )

    # ---- News ---------------------------------------------------------
    def fetch_news(self, symbol: str, max_items: int = 20) -> list[NewsItem]:
        key = CacheManager.make_key(symbol, "news", str(max_items))
        cached = self.cache.get(key, self.settings.cache_ttl_news_hours)
        if cached is not None:
            return cached

        items = self._pull_news(symbol, max_items)
        self.cache.set(key, items, self.settings.cache_ttl_news_hours)
        return items

    def _pull_news(self, symbol: str, max_items: int) -> list[NewsItem]:
        try:
            t = yf.Ticker(symbol)
            raw_news = t.news or []
        except Exception:
            return []

        items: list[NewsItem] = []
        for n in raw_news[:max_items]:
            try:
                content = n.get("content") or {}
                title = content.get("title") or n.get("title") or ""
                summary = content.get("summary") or n.get("summary") or ""
                pub_raw = content.get("pubDate") or n.get("providerPublishTime")
                if isinstance(pub_raw, (int, float)):
                    published_at = datetime.fromtimestamp(pub_raw)
                elif isinstance(pub_raw, str):
                    published_at = datetime.fromisoformat(pub_raw.replace("Z", ""))
                else:
                    published_at = datetime.now()
                url = content.get("canonicalUrl", {}).get("url") or n.get("link") or ""
                if title:
                    items.append(NewsItem(title=title, summary=summary, published_at=published_at, url=url))
            except Exception:
                continue
        return items

    # ---- Benchmark ----------------------------------------------------
    def fetch_benchmark(self, period: str = "5y") -> pd.DataFrame:
        return self.fetch_ohlcv_single("^NSEI", period=period)


# ---------------------------------------------------------------------------
def _safe_float(val) -> Optional[float]:
    try:
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else f
    except Exception:
        return None
