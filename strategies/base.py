"""Base strategy ABC and shared data classes."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from analysis.fundamental import FundamentalAnalyzer
from analysis.patterns import PatternDetector, PatternResult
from analysis.technical import TechnicalAnalyzer
from config.settings import Settings
from data.fetcher import FundamentalData


@dataclass
class ScreenerResult:
    symbol: str
    name: str
    strategy: str
    score: float                         # 0-100 composite
    signals: dict[str, bool] = field(default_factory=dict)
    pattern_detected: str = "None"
    pattern_confidence: float = 0.0
    weinstein_stage: int = 0
    buy_price: float = 0.0
    target1: float = 0.0
    target2: float = 0.0
    stop_loss: float = 0.0
    current_price: float = 0.0
    upside_pct: float = 0.0
    sentiment_score: float = 0.0
    fundamental_score: float = 0.0
    technical_score: float = 0.0
    fii_dii_trend: str = "Neutral"
    sector: str = ""
    market_cap_cr: float = 0.0
    rationale: str = ""


class BaseStrategy(ABC):
    name: str = "Base"

    def __init__(
        self,
        settings: Settings,
        tech: TechnicalAnalyzer,
        fund_analyzer: FundamentalAnalyzer,
        pattern_detector: PatternDetector,
    ) -> None:
        self.s = settings
        self.tech = tech
        self.fund = fund_analyzer
        self.patterns = pattern_detector

    @abstractmethod
    def score(
        self,
        symbol: str,
        ohlcv: pd.DataFrame,
        fundamental: FundamentalData,
        benchmark: pd.DataFrame,
        sector_median_pe: float = 25.0,
    ) -> Optional[ScreenerResult]:
        """Return ScreenerResult if stock qualifies, else None."""

    # ------------------------------------------------------------------
    def compute_buy_target_sl(
        self, df: pd.DataFrame, current_price: float, pattern: Optional[PatternResult] = None
    ) -> tuple[float, float, float, float]:
        """Returns (buy_price, target1, target2, stop_loss)."""
        if df.empty:
            return current_price, current_price, current_price, current_price

        atr = float(df["atr"].iloc[-1]) if "atr" in df.columns else 0.0
        support, _ = self.tech.get_support_resistance(df)

        # Buy at pattern breakout price if available, else current price
        if pattern and pattern.detected and pattern.breakout_price > 0:
            buy_price = pattern.breakout_price
        else:
            buy_price = current_price

        target1 = round(buy_price * (1 + self.s.target1_pct), 2)
        target2 = round(buy_price * (1 + self.s.target2_pct), 2)

        # Stop loss: ATR-based or below pattern low, whichever is tighter
        sl_atr = buy_price - self.s.atr_stop_loss_multiplier * atr
        sl_support = support * 0.97   # 3% below support
        stop_loss = round(max(sl_atr, sl_support), 2) if atr > 0 else round(sl_support, 2)

        return round(buy_price, 2), target1, target2, stop_loss

    def _technical_score(self, df: pd.DataFrame, patterns: list[PatternResult]) -> float:
        """Generic technical score 0-100."""
        if df.empty:
            return 0.0
        score = 0.0
        close = df["Close"].iloc[-1]

        # Trend alignment (40 pts)
        sma50 = df["sma50"].iloc[-1] if "sma50" in df.columns else None
        sma200 = df["sma200"].iloc[-1] if "sma200" in df.columns else None
        if sma50 and close > sma50:
            score += 20
        if sma200 and close > sma200:
            score += 20

        # Momentum (30 pts)
        rsi = df["rsi"].iloc[-1] if "rsi" in df.columns else None
        if rsi and 50 <= rsi <= 75:
            score += 15
        macd_hist = df["macd_hist"].iloc[-1] if "macd_hist" in df.columns else None
        if macd_hist and macd_hist > 0:
            score += 15

        # Volume (15 pts)
        rvol = df["rvol"].iloc[-1] if "rvol" in df.columns else None
        if rvol and rvol >= 1.3:
            score += 15

        # Pattern bonus (15 pts)
        if patterns:
            best_conf = max(p.confidence for p in patterns)
            score += best_conf * 15

        return min(round(score, 1), 100.0)

    @staticmethod
    def _signals_to_rationale(signals: dict[str, bool]) -> str:
        passed = [k for k, v in signals.items() if v]
        failed = [k for k, v in signals.items() if not v]
        parts = []
        if passed:
            parts.append("Pass: " + ", ".join(passed))
        if failed:
            parts.append("Fail: " + ", ".join(failed))
        return " | ".join(parts)
