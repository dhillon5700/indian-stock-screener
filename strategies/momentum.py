"""Momentum / Trend Following strategy (Livermore + Weinstein Stage 2)."""
from __future__ import annotations

from typing import Optional

import pandas as pd

from strategies.base import BaseStrategy, ScreenerResult
from data.fetcher import FundamentalData


class MomentumStrategy(BaseStrategy):
    name = "Momentum"

    def score(
        self,
        symbol: str,
        ohlcv: pd.DataFrame,
        fundamental: FundamentalData,
        benchmark: pd.DataFrame,
        sector_median_pe: float = 25.0,
    ) -> Optional[ScreenerResult]:
        if ohlcv.empty or len(ohlcv) < 60:
            return None

        cfg = self.s.momentum
        close = ohlcv["Close"]
        current = float(close.iloc[-1])

        pos52 = self.tech.get_52w_position(ohlcv)

        # Near 52-week high (momentum continuation)
        sig_near_high = pos52["pct_from_52w_high"] <= cfg.pct_from_52w_high

        # Price above 50d and 200d SMA
        sma50 = ohlcv["sma50"].iloc[-1] if "sma50" in ohlcv.columns else None
        sma200 = ohlcv["sma200"].iloc[-1] if "sma200" in ohlcv.columns else None
        sig_above_50 = bool(sma50 and current > sma50)
        sig_above_200 = bool(sma200 and current > sma200)

        # RSI in healthy momentum zone (not overbought extreme)
        rsi = ohlcv["rsi"].iloc[-1] if "rsi" in ohlcv.columns else None
        sig_rsi = bool(rsi and cfg.rsi_min <= rsi <= cfg.rsi_max)

        # Volume confirmation (RVOL > threshold on up days)
        rvol = ohlcv["rvol"].iloc[-1] if "rvol" in ohlcv.columns else None
        sig_vol = bool(rvol and rvol >= cfg.min_volume_ratio)

        # RS line vs Nifty trending up
        if not benchmark.empty:
            rs = self.tech.compute_relative_strength(close, benchmark["Close"])
            rs_sma20 = rs.rolling(20).mean()
            sig_rs = float(rs.iloc[-1]) > float(rs_sma20.iloc[-1]) if (
                not pd.isna(rs.iloc[-1]) and not pd.isna(rs_sma20.iloc[-1])
            ) else False
        else:
            sig_rs = False

        # ADX trending (> 25 = strong trend)
        adx = ohlcv["adx"].iloc[-1] if "adx" in ohlcv.columns else None
        sig_adx = bool(adx and adx >= 25)

        # Supertrend bullish
        sup = ohlcv["supertrend"].iloc[-1] if "supertrend" in ohlcv.columns else None
        sig_supertrend = bool(sup and current > sup)

        signals = {
            "near_52w_high": sig_near_high,
            "above_50sma": sig_above_50,
            "above_200sma": sig_above_200,
            "rsi_healthy": sig_rsi,
            "volume_confirmation": sig_vol,
            "rs_leading": sig_rs,
            "adx_trending": sig_adx,
            "supertrend_bullish": sig_supertrend,
        }

        # Hard gates: must be in uptrend
        if not (sig_above_50 and sig_above_200):
            return None

        passed = sum(1 for v in signals.values() if v)
        if passed < 5:
            return None

        weights = {
            "near_52w_high": 15, "above_50sma": 15, "above_200sma": 15,
            "rsi_healthy": 10, "volume_confirmation": 10,
            "rs_leading": 15, "adx_trending": 10, "supertrend_bullish": 10,
        }
        raw_score = sum(weights[k] for k, v in signals.items() if v)

        detected_patterns = self.patterns.detect_all(ohlcv)
        best_pattern = max(detected_patterns, key=lambda p: p.confidence) if detected_patterns else None
        pattern_name = best_pattern.pattern_name if best_pattern else "None"
        pattern_conf = best_pattern.confidence if best_pattern else 0.0

        buy, t1, t2, sl = self.compute_buy_target_sl(ohlcv, current, best_pattern)
        upside = (t1 - current) / current if current > 0 else 0.0
        tech_score = self._technical_score(ohlcv, detected_patterns)
        fund_score = self.fund.score(fundamental, sector_median_pe)

        return ScreenerResult(
            symbol=symbol,
            name=fundamental.name,
            strategy=self.name,
            score=round(raw_score, 1),
            signals=signals,
            pattern_detected=pattern_name,
            pattern_confidence=pattern_conf,
            weinstein_stage=int(ohlcv["weinstein_stage"].iloc[-1]) if "weinstein_stage" in ohlcv.columns else 0,
            buy_price=buy,
            target1=t1,
            target2=t2,
            stop_loss=sl,
            current_price=current,
            upside_pct=round(upside * 100, 1),
            fundamental_score=fund_score,
            technical_score=tech_score,
            sector=fundamental.sector,
            market_cap_cr=fundamental.market_cap,
            rationale=self._signals_to_rationale(signals),
        )
