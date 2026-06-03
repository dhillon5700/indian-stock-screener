"""Fundamental ratio calculations and scoring."""
from __future__ import annotations

from typing import Optional

import numpy as np

from data.fetcher import FundamentalData
from config.settings import Settings


class FundamentalAnalyzer:
    def __init__(self, settings: Settings) -> None:
        self.s = settings

    # ------------------------------------------------------------------
    # Ratio helpers
    # ------------------------------------------------------------------
    def compute_quarterly_eps_growth(self, eps_list: list[float]) -> Optional[float]:
        """YoY quarterly growth: Q_recent vs Q_year_ago (requires 5 quarters)."""
        if len(eps_list) < 5:
            return None
        recent = eps_list[0]
        year_ago = eps_list[4]
        if year_ago == 0 or year_ago is None:
            return None
        return (recent - year_ago) / abs(year_ago)

    def compute_annual_eps_growth(self, eps_list: list[float]) -> Optional[float]:
        """TTM vs prior TTM using quarterly data (requires 8 quarters)."""
        if len(eps_list) < 8:
            return None
        ttm_recent = sum(eps_list[:4])
        ttm_prior = sum(eps_list[4:8])
        if ttm_prior == 0:
            return None
        return (ttm_recent - ttm_prior) / abs(ttm_prior)

    def compute_revenue_cagr(self, rev_list: list[float], years: int = 3) -> Optional[float]:
        """Annualised revenue CAGR over N years using quarterly data."""
        n_quarters = years * 4
        if len(rev_list) < n_quarters:
            return None
        recent_ttm = sum(rev_list[:4])
        old_ttm = sum(rev_list[n_quarters - 4 : n_quarters])
        if old_ttm <= 0 or recent_ttm <= 0:
            return None
        return (recent_ttm / old_ttm) ** (1 / years) - 1

    def compute_graham_intrinsic_value(self, fund: FundamentalData) -> Optional[float]:
        """
        Graham Formula: V* = EPS × (8.5 + 2g) × 4.4 / Y
        g  = expected growth rate (use earnings_growth_yoy)
        Y  = current Indian 10yr bond yield
        """
        eps = fund.eps_ttm
        g = fund.earnings_growth_yoy
        if not eps or eps <= 0 or g is None:
            return None
        g_pct = max(0.0, min(g * 100, 40.0))   # cap growth estimate at 40%
        Y = self.s.value.india_bond_yield * 100   # as percentage
        return eps * (8.5 + 2 * g_pct) * 4.4 / Y

    def margin_of_safety(self, intrinsic: float, current_price: float) -> float:
        if intrinsic <= 0 or current_price <= 0:
            return 0.0
        return (intrinsic - current_price) / intrinsic

    def compute_sector_median_pe(
        self, sector: str, all_funds: list[FundamentalData]
    ) -> float:
        pes = [
            f.pe_ratio for f in all_funds
            if f.sector == sector and f.pe_ratio and f.pe_ratio > 0
        ]
        if not pes:
            return 25.0   # fallback
        return float(np.median(pes))

    # ------------------------------------------------------------------
    # Composite fundamental score (0-100)
    # ------------------------------------------------------------------
    def score(self, fund: FundamentalData, sector_median_pe: float = 25.0) -> float:
        score = 0.0

        # Profitability (30 pts)
        if fund.roe:
            score += min(fund.roe / 0.25, 1.0) * 15   # full marks at 25% ROE
        if fund.earnings_growth_yoy:
            score += min(max(fund.earnings_growth_yoy, 0) / 0.30, 1.0) * 15

        # Growth (30 pts)
        if fund.revenue_growth_yoy:
            score += min(max(fund.revenue_growth_yoy, 0) / 0.25, 1.0) * 15
        rev_cagr = self.compute_revenue_cagr(fund.revenue_quarterly, 3)
        if rev_cagr:
            score += min(max(rev_cagr, 0) / 0.25, 1.0) * 15

        # Valuation (25 pts)
        if fund.pe_ratio and fund.pe_ratio > 0:
            pe_ratio_vs_sector = fund.pe_ratio / max(sector_median_pe, 1)
            score += max(0.0, (1.0 - pe_ratio_vs_sector + 0.5)) / 1.5 * 15
        if fund.peg_ratio and 0 < fund.peg_ratio < 3:
            score += max(0.0, (3 - fund.peg_ratio) / 3) * 10

        # Financial health (15 pts)
        if fund.debt_equity is not None:
            de = fund.debt_equity / 100   # yfinance returns percentage
            score += max(0.0, 1.0 - de / 1.0) * 15

        return min(round(score, 1), 100.0)
