"""Minervini SEPA — Specific Entry Point Analysis strategy."""
from __future__ import annotations

from typing import Optional

import pandas as pd

from strategies.base import BaseStrategy, ScreenerResult
from data.fetcher import FundamentalData


class SEPAStrategy(BaseStrategy):
    name = "SEPA"

    def score(
        self,
        symbol: str,
        ohlcv: pd.DataFrame,
        fundamental: FundamentalData,
        benchmark: pd.DataFrame,
        sector_median_pe: float = 25.0,
    ) -> Optional[ScreenerResult]:
        if ohlcv.empty or len(ohlcv) < 220:
            return None

        close = ohlcv["Close"]
        current = float(close.iloc[-1])

        sma50 = ohlcv["sma50"].iloc[-1] if "sma50" in ohlcv.columns else None
        sma150 = ohlcv["sma150"].iloc[-1] if "sma150" in ohlcv.columns else None
        sma200 = ohlcv["sma200"].iloc[-1] if "sma200" in ohlcv.columns else None
        sma200_4w = ohlcv["sma200"].iloc[-21] if "sma200" in ohlcv.columns and len(ohlcv) > 21 else None

        pos52 = self.tech.get_52w_position(ohlcv)

        # RS vs benchmark
        if not benchmark.empty:
            rs = self.tech.compute_relative_strength(close, benchmark["Close"])
            rs_20d_avg = rs.rolling(20).mean().iloc[-1]
            rs_rising = float(rs.iloc[-1]) > float(rs_20d_avg) if (rs_20d_avg and not pd.isna(rs_20d_avg)) else False
        else:
            rs_rising = False

        signals: dict[str, bool] = {
            "price_above_150ma": bool(sma150 and current > sma150),
            "price_above_200ma": bool(sma200 and current > sma200),
            "150ma_above_200ma": bool(sma150 and sma200 and sma150 > sma200),
            "50ma_stack_aligned": bool(sma50 and sma150 and sma200 and sma50 > sma150 > sma200),
            "200ma_trending_up": bool(sma200 and sma200_4w and sma200 > sma200_4w),
            "within_25pct_52w_high": pos52["pct_from_52w_high"] <= self.s.sepa.pct_from_52w_high,
            "30pct_above_52w_low": pos52["pct_from_52w_low"] >= self.s.sepa.pct_above_52w_low,
            "rs_line_rising": rs_rising,
        }

        # ALL 8 SEPA conditions must pass (strict template)
        hard_gates = [
            "price_above_150ma", "price_above_200ma",
            "150ma_above_200ma", "200ma_trending_up",
        ]
        if not all(signals[g] for g in hard_gates):
            return None

        # Score = weighted signals
        weights = {
            "price_above_150ma": 10, "price_above_200ma": 10,
            "150ma_above_200ma": 15, "50ma_stack_aligned": 20,
            "200ma_trending_up": 15, "within_25pct_52w_high": 10,
            "30pct_above_52w_low": 10, "rs_line_rising": 10,
        }
        raw_score = sum(weights[k] for k, v in signals.items() if v)

        # Pattern boost (VCP is preferred for SEPA)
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
