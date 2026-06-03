"""O'Neil's CANSLIM strategy."""
from __future__ import annotations

from typing import Optional

import pandas as pd

from strategies.base import BaseStrategy, ScreenerResult
from data.fetcher import FundamentalData


class CANSLIMStrategy(BaseStrategy):
    name = "CANSLIM"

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

        cfg = self.s.canslim
        close = ohlcv["Close"]
        current = float(close.iloc[-1])

        # C — Current quarterly EPS growth
        qtr_growth = self.fund.compute_quarterly_eps_growth(fundamental.eps_quarterly)
        sig_c = (qtr_growth or 0) >= cfg.min_quarterly_eps_growth

        # A — Annual EPS growth
        annual_growth = self.fund.compute_annual_eps_growth(fundamental.eps_quarterly)
        sig_a = (annual_growth or 0) >= cfg.min_annual_eps_growth

        # N — Near 52-week high or pattern forming
        pos52 = self.tech.get_52w_position(ohlcv)
        detected_patterns = self.patterns.detect_all(ohlcv)
        has_pattern = len(detected_patterns) > 0
        sig_n = pos52["pct_from_52w_high"] <= cfg.pct_from_52w_high or has_pattern

        # S — Volume / Supply-demand
        rvol = float(ohlcv["rvol"].iloc[-1]) if "rvol" in ohlcv.columns else 0.0
        sig_s = rvol >= cfg.min_volume_ratio

        # L — Leader: RS line rising
        if not benchmark.empty:
            rs = self.tech.compute_relative_strength(close, benchmark["Close"])
            rs_sma20 = rs.rolling(20).mean()
            sig_l = float(rs.iloc[-1]) > float(rs_sma20.iloc[-1]) if (
                not pd.isna(rs.iloc[-1]) and not pd.isna(rs_sma20.iloc[-1])
            ) else False
        else:
            sig_l = False

        # I — Institutional support
        sig_i = (fundamental.institutional_holding or 0) >= cfg.min_institutional_holding

        # M — Market direction: Nifty above 200d SMA
        if not benchmark.empty and "sma200" in benchmark.columns:
            nifty_above_200 = float(benchmark["Close"].iloc[-1]) > float(benchmark["sma200"].iloc[-1])
            sig_m = nifty_above_200
        elif not benchmark.empty:
            sma200 = self.tech.sma(benchmark["Close"], 200)
            sig_m = float(benchmark["Close"].iloc[-1]) > float(sma200.iloc[-1])
        else:
            sig_m = True   # assume OK if no benchmark

        signals = {
            "C_qtr_eps_growth": sig_c,
            "A_annual_eps_growth": sig_a,
            "N_near_high_or_pattern": sig_n,
            "S_volume": sig_s,
            "L_rs_leader": sig_l,
            "I_institutional": sig_i,
            "M_market_direction": sig_m,
        }

        # Hard gate: C, A, M must all pass
        if not (sig_c and sig_a and sig_m):
            return None

        weights = {
            "C_qtr_eps_growth": 25, "A_annual_eps_growth": 25,
            "N_near_high_or_pattern": 10, "S_volume": 15,
            "L_rs_leader": 10, "I_institutional": 5, "M_market_direction": 10,
        }
        raw_score = sum(weights[k] for k, v in signals.items() if v)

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
