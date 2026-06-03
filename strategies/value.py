"""Graham-inspired Value Investing strategy (refined for Indian markets)."""
from __future__ import annotations

from typing import Optional

import pandas as pd

from strategies.base import BaseStrategy, ScreenerResult
from data.fetcher import FundamentalData


class ValueStrategy(BaseStrategy):
    name = "Value"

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

        cfg = self.s.value
        current = fundamental.current_price or (float(ohlcv["Close"].iloc[-1]) if not ohlcv.empty else 0)

        # P/E vs sector median (relative valuation — not strict absolute cutoff)
        pe = fundamental.pe_ratio
        sig_pe = bool(pe and 0 < pe < sector_median_pe)

        # Debt/Equity
        de = fundamental.debt_equity
        de_norm = (de / 100) if de else None   # yfinance returns as percentage
        sig_de = bool(de_norm is not None and de_norm <= cfg.max_de_ratio)

        # Graham intrinsic value — margin of safety > 30%
        intrinsic = self.fund.compute_graham_intrinsic_value(fundamental)
        mos = self.fund.margin_of_safety(intrinsic or 0, current)
        sig_mos = mos >= cfg.margin_of_safety

        # Earnings consistency: at least N quarters positive EPS
        eps_q = fundamental.eps_quarterly
        positive_quarters = sum(1 for e in eps_q if e and e > 0)
        sig_eps_consistent = positive_quarters >= cfg.min_years_positive_eps

        # ROE > 12% (relaxed — good quality check)
        sig_roe = bool(fundamental.roe and fundamental.roe >= 0.12)

        # PB relative: sector-based or absolute max 4.0 (not 1.5 — too strict for India)
        pb = fundamental.pb_ratio
        sig_pb = bool(pb and pb <= 4.0)

        signals = {
            "pe_below_sector_median": sig_pe,
            "debt_equity_safe": sig_de,
            "graham_margin_of_safety": sig_mos,
            "eps_consistency": sig_eps_consistent,
            "roe_quality": sig_roe,
            "pb_reasonable": sig_pb,
        }

        # At least 4 of 6 must pass (value stocks can fail on growth metrics)
        passed = sum(1 for v in signals.values() if v)
        if passed < 4:
            return None

        weights = {
            "pe_below_sector_median": 20, "debt_equity_safe": 20,
            "graham_margin_of_safety": 25, "eps_consistency": 20,
            "roe_quality": 10, "pb_reasonable": 5,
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
