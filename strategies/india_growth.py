"""India Growth strategy — Jhunjhunwala / Vijay Kedia style."""
from __future__ import annotations

from typing import Optional

import pandas as pd

from strategies.base import BaseStrategy, ScreenerResult
from data.fetcher import FundamentalData


class IndiaGrowthStrategy(BaseStrategy):
    name = "India Growth"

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

        cfg = self.s.india_growth
        current = fundamental.current_price or float(ohlcv["Close"].iloc[-1])

        # Mid-cap sweet spot
        mc = fundamental.market_cap
        sig_midcap = bool(mc and cfg.min_market_cap_cr <= mc <= cfg.max_market_cap_cr)

        # Promoter holding (insider confidence)
        promo = fundamental.promoter_holding
        sig_promoter = bool(promo and promo >= cfg.min_promoter_holding)

        # Revenue CAGR > 20% over 3 years
        rev_cagr = self.fund.compute_revenue_cagr(fundamental.revenue_quarterly, 3)
        sig_cagr = bool(rev_cagr and rev_cagr >= cfg.min_revenue_cagr_3y)

        # Earnings growth strong
        ann_eps_g = self.fund.compute_annual_eps_growth(fundamental.eps_quarterly)
        sig_earn = bool(ann_eps_g and ann_eps_g >= 0.20)

        # ROE > 15%
        sig_roe = bool(fundamental.roe and fundamental.roe >= 0.15)

        # Debt manageable
        de = fundamental.debt_equity
        de_norm = (de / 100) if de else None
        sig_debt = bool(de_norm is not None and de_norm <= 0.75)

        # Favoured sector (scalable Indian growth sectors)
        sig_sector = fundamental.sector in cfg.favoured_sectors

        # Recent revenue acceleration (latest quarter vs prior)
        rev_q = fundamental.revenue_quarterly
        if len(rev_q) >= 2 and rev_q[1] and rev_q[1] > 0:
            rev_accel = (rev_q[0] - rev_q[1]) / abs(rev_q[1])
            sig_accel = rev_accel > 0.05
        else:
            sig_accel = False

        signals = {
            "midcap_sweet_spot": sig_midcap,
            "promoter_confidence": sig_promoter,
            "revenue_cagr_20pct": sig_cagr,
            "earnings_growth_strong": sig_earn,
            "roe_quality": sig_roe,
            "debt_manageable": sig_debt,
            "favoured_sector": sig_sector,
            "revenue_accelerating": sig_accel,
        }

        # Hard gates: CAGR + ROE are essential
        if not (sig_cagr and sig_roe):
            return None

        passed = sum(1 for v in signals.values() if v)
        if passed < 5:
            return None

        weights = {
            "midcap_sweet_spot": 10, "promoter_confidence": 15,
            "revenue_cagr_20pct": 20, "earnings_growth_strong": 20,
            "roe_quality": 15, "debt_manageable": 10,
            "favoured_sector": 5, "revenue_accelerating": 5,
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
