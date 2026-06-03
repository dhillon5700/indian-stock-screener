"""Lynch GARP — Growth At a Reasonable Price."""
from __future__ import annotations

from typing import Optional

import pandas as pd

from strategies.base import BaseStrategy, ScreenerResult
from data.fetcher import FundamentalData


class GARPStrategy(BaseStrategy):
    name = "GARP"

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

        cfg = self.s.garp
        current = fundamental.current_price or float(ohlcv["Close"].iloc[-1])

        # PEG ratio < max_peg
        peg = fundamental.peg_ratio
        sig_peg = bool(peg and 0 < peg <= cfg.max_peg)

        # Revenue growth YoY > threshold
        sig_rev = bool(fundamental.revenue_growth_yoy and fundamental.revenue_growth_yoy >= cfg.min_revenue_growth)

        # Earnings growth YoY > threshold
        sig_earn = bool(fundamental.earnings_growth_yoy and fundamental.earnings_growth_yoy >= cfg.min_revenue_growth * 0.8)

        # ROE > threshold
        sig_roe = bool(fundamental.roe and fundamental.roe >= cfg.min_roe)

        # EPS consistency: last N quarters all positive
        eps_q = fundamental.eps_quarterly
        sig_eps = sum(1 for e in eps_q[:cfg.min_eps_consistency_quarters] if e and e > 0) >= cfg.min_eps_consistency_quarters

        # Revenue CAGR (3y)
        rev_cagr = self.fund.compute_revenue_cagr(fundamental.revenue_quarterly, 3)
        sig_cagr = bool(rev_cagr and rev_cagr >= cfg.min_revenue_growth)

        signals = {
            "peg_attractive": sig_peg,
            "revenue_growth": sig_rev,
            "earnings_growth": sig_earn,
            "roe_quality": sig_roe,
            "eps_consistency": sig_eps,
            "revenue_cagr_3y": sig_cagr,
        }

        # ROE + revenue growth are hard gates
        if not (sig_roe and sig_rev):
            return None

        passed = sum(1 for v in signals.values() if v)
        if passed < 4:
            return None

        weights = {
            "peg_attractive": 20, "revenue_growth": 20, "earnings_growth": 20,
            "roe_quality": 15, "eps_consistency": 15, "revenue_cagr_3y": 10,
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
