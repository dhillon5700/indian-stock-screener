"""MasterScreener — orchestrates data fetching, analysis, and strategies."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
from joblib import Parallel, delayed

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis.fundamental import FundamentalAnalyzer
from analysis.patterns import PatternDetector
from analysis.sentiment import SentimentAnalyzer
from analysis.technical import TechnicalAnalyzer
from config.settings import Settings
from config.stock_universe import get_symbols
from data.cache import CacheManager
from data.fetcher import DataFetcher, FundamentalData
from data.nse_flows import NSEFlows
from strategies.base import ScreenerResult
from strategies.canslim import CANSLIMStrategy
from strategies.garp import GARPStrategy
from strategies.india_growth import IndiaGrowthStrategy
from strategies.momentum import MomentumStrategy
from strategies.sepa import SEPAStrategy
from strategies.value import ValueStrategy


_ALL_STRATEGIES = ["SEPA", "CANSLIM", "GARP", "Momentum", "Value", "India Growth"]


class MasterScreener:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.s = settings or Settings()
        self.cache = CacheManager(self.s.cache_db_path)
        self.fetcher = DataFetcher(self.s, self.cache)
        self.tech = TechnicalAnalyzer(self.s)
        self.fund_analyzer = FundamentalAnalyzer(self.s)
        self.pattern_detector = PatternDetector()
        self.sentiment = SentimentAnalyzer(self.s)
        self.flows = NSEFlows(self.cache, self.s.cache_ttl_flows_hours)

        args = (self.s, self.tech, self.fund_analyzer, self.pattern_detector)
        self._strategies = {
            "SEPA": SEPAStrategy(*args),
            "CANSLIM": CANSLIMStrategy(*args),
            "GARP": GARPStrategy(*args),
            "Momentum": MomentumStrategy(*args),
            "Value": ValueStrategy(*args),
            "India Growth": IndiaGrowthStrategy(*args),
        }

    # ------------------------------------------------------------------
    def run(
        self,
        universe: str = "nifty200",
        strategies: Optional[list[str]] = None,
        force_refresh: bool = False,
        progress_callback: Optional[Callable[[str, int, int], None]] = None,
    ) -> pd.DataFrame:
        """
        Full pipeline. Returns sorted DataFrame of ScreenerResult dicts.
        progress_callback(message, current, total)
        """
        if strategies is None:
            strategies = _ALL_STRATEGIES

        selected_strategies = [self._strategies[s] for s in strategies if s in self._strategies]
        if not selected_strategies:
            return pd.DataFrame()

        symbols = get_symbols(universe, self.s.market)

        if progress_callback:
            progress_callback("Fetching OHLCV data…", 0, len(symbols))

        # Step 1: Batch-fetch OHLCV
        ohlcv_map = self.fetcher.fetch_ohlcv_batch(
            symbols, period=self.s.history_period,
            interval=self.s.history_interval,
            force_refresh=force_refresh,
        )

        # Step 2: Fetch benchmark (Nifty 50)
        benchmark_raw = self.fetcher.fetch_benchmark()
        benchmark = self.tech.compute_all(benchmark_raw) if not benchmark_raw.empty else pd.DataFrame()

        # Step 3: Weinstein Stage 2 pre-filter (fast — pure numpy)
        if progress_callback:
            progress_callback("Applying Stage 2 filter…", 1, 4)

        stage2_symbols: list[str] = []
        ohlcv_with_ta: dict[str, pd.DataFrame] = {}
        for sym, raw_df in ohlcv_map.items():
            if raw_df.empty or len(raw_df) < 60:
                continue
            df_ta = self.tech.compute_all(raw_df)
            ohlcv_with_ta[sym] = df_ta
            stage = int(df_ta["weinstein_stage"].iloc[-1])
            if stage == 2:
                stage2_symbols.append(sym)

        if progress_callback:
            progress_callback(
                f"Stage 2 passed: {len(stage2_symbols)}/{len(ohlcv_map)} stocks",
                2, 4,
            )

        if not stage2_symbols:
            return pd.DataFrame()

        # Step 4: Parallel fundamental fetch + strategy scoring
        def _process_symbol(sym: str):
            df = ohlcv_with_ta.get(sym)
            if df is None or df.empty:
                return []
            fund = self.fetcher.fetch_fundamentals(sym)
            if fund is None:
                return []
            results = []
            for strat in selected_strategies:
                try:
                    result = strat.score(sym, df, fund, benchmark)
                    if result:
                        results.append(result)
                except Exception:
                    continue
            return results

        if progress_callback:
            progress_callback("Analyzing stocks…", 3, 4)

        all_results_nested = Parallel(n_jobs=self.s.parallel_jobs, backend="threading", verbose=0)(
            delayed(_process_symbol)(sym) for sym in stage2_symbols
        )

        raw_results: list[ScreenerResult] = []
        for group in all_results_nested:
            raw_results.extend(group)

        if not raw_results:
            return pd.DataFrame()

        # Step 5: Compute composite score and add sentiment for top 20
        fii_trend = self.flows.get_flow_trend()

        # Sort by strategy score to find top candidates
        raw_results.sort(key=lambda r: r.score, reverse=True)
        top_symbols = list({r.symbol for r in raw_results[:20]})

        sent_map: dict[str, float] = {}
        for sym in top_symbols:
            news = self.fetcher.fetch_news(sym, max_items=15)
            news = self.sentiment.analyze_news(news)
            sent_map[sym] = self.sentiment.aggregate_sentiment(news)

        if progress_callback:
            progress_callback("Computing composite scores…", 4, 4)

        records = []
        for r in raw_results:
            r.fii_dii_trend = fii_trend
            sent_score = sent_map.get(r.symbol, 0.0)
            r.sentiment_score = round(sent_score, 3)

            composite = (
                r.score * self.s.weight_strategy
                + r.technical_score * self.s.weight_technical
                + r.fundamental_score * self.s.weight_fundamental
                + (sent_score + 1) * 50 * self.s.weight_sentiment   # map [-1,1] → [0,100]
            )
            composite = round(composite, 1)

            if composite >= self.s.min_composite_score:
                records.append({
                    "Symbol": r.symbol,
                    "Name": r.name,
                    "Strategy": r.strategy,
                    "Composite Score": composite,
                    "Strategy Score": r.score,
                    "Technical Score": r.technical_score,
                    "Fundamental Score": r.fundamental_score,
                    "Sentiment": r.sentiment_score,
                    "Pattern": r.pattern_detected,
                    "Stage": r.weinstein_stage,
                    "Buy Price": r.buy_price,
                    "Target 1": r.target1,
                    "Target 2": r.target2,
                    "Stop Loss": r.stop_loss,
                    "Current Price": r.current_price,
                    "Upside %": r.upside_pct,
                    "Sector": r.sector,
                    "Market Cap (Cr)": round(r.market_cap_cr, 0),
                    "FII/DII Trend": r.fii_dii_trend,
                    "Rationale": r.rationale,
                })

        if not records:
            return pd.DataFrame()

        df_out = pd.DataFrame(records)
        df_out = df_out.sort_values("Composite Score", ascending=False).head(self.s.max_results_display)
        df_out = df_out.reset_index(drop=True)
        self.cache.clear_expired()
        return df_out

    # ------------------------------------------------------------------
    def run_single_stock(self, symbol: str) -> dict:
        """Full analysis for one stock (for stock detail page)."""
        raw_df = self.fetcher.fetch_ohlcv_single(symbol)
        if raw_df.empty:
            return {}
        df = self.tech.compute_all(raw_df)
        fund = self.fetcher.fetch_fundamentals(symbol)
        benchmark_raw = self.fetcher.fetch_benchmark()
        benchmark = self.tech.compute_all(benchmark_raw) if not benchmark_raw.empty else pd.DataFrame()

        patterns = self.pattern_detector.detect_all(df)
        news = self.fetcher.fetch_news(symbol)
        news = self.sentiment.analyze_news(news)
        sent_score = self.sentiment.aggregate_sentiment(news)
        sent_label = self.sentiment.get_label(sent_score)
        fii_trend = self.flows.get_flow_trend()

        strategy_scores: dict[str, dict] = {}
        for name, strat in self._strategies.items():
            try:
                result = strat.score(symbol, df, fund, benchmark)
                if result:
                    strategy_scores[name] = {
                        "score": result.score,
                        "signals": result.signals,
                        "rationale": result.rationale,
                    }
            except Exception:
                pass

        return {
            "symbol": symbol,
            "ohlcv": df,
            "fundamental": fund,
            "patterns": patterns,
            "news": news,
            "sentiment_score": sent_score,
            "sentiment_label": sent_label,
            "fii_dii_trend": fii_trend,
            "strategy_scores": strategy_scores,
            "benchmark": benchmark,
        }

    @property
    def available_strategies(self) -> list[str]:
        return list(self._strategies.keys())
