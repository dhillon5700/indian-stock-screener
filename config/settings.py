"""Central configuration — all tunable parameters live here."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).parent.parent


@dataclass
class CANSLIMConfig:
    min_quarterly_eps_growth: float = 0.25
    min_annual_eps_growth: float = 0.25
    min_volume_ratio: float = 1.5
    pct_from_52w_high: float = 0.25
    min_institutional_holding: float = 0.10


@dataclass
class ValueConfig:
    max_de_ratio: float = 0.5
    margin_of_safety: float = 0.30
    india_bond_yield: float = 0.072   # 10yr G-sec yield proxy
    min_years_positive_eps: int = 4


@dataclass
class GARPConfig:
    max_peg: float = 1.5
    min_revenue_growth: float = 0.20
    min_roe: float = 0.15
    min_eps_consistency_quarters: int = 4


@dataclass
class MomentumConfig:
    pct_from_52w_high: float = 0.15
    min_volume_ratio: float = 1.5
    rsi_min: float = 50.0
    rsi_max: float = 70.0


@dataclass
class IndiaGrowthConfig:
    min_promoter_holding: float = 0.50
    max_promoter_pledge_pct: float = 0.10
    min_revenue_cagr_3y: float = 0.20
    min_market_cap_cr: float = 1_000.0
    max_market_cap_cr: float = 50_000.0
    favoured_sectors: tuple = (
        "Healthcare", "Consumer Cyclical", "Consumer Defensive",
        "Technology", "Communication Services", "Financial Services",
    )


@dataclass
class SEPAConfig:
    """Mark Minervini's SEPA Trend Template criteria."""
    weeks_200ma_trending: int = 4
    pct_from_52w_high: float = 0.25
    pct_above_52w_low: float = 0.30
    min_rvol_breakout: float = 2.0


@dataclass
class Settings:
    # Universe
    universe: str = "nifty200"
    market: str = "NSE"
    suffix_map: dict = field(default_factory=lambda: {"NSE": ".NS", "BSE": ".BO"})

    # Cache
    cache_db_path: str = str(ROOT / "cache" / "stock_screener.db")
    cache_ttl_price_hours: float = 4.0
    cache_ttl_fundamental_hours: float = 24.0
    cache_ttl_news_hours: float = 2.0
    cache_ttl_flows_hours: float = 2.0

    # Historical data
    history_years: int = 5
    history_period: str = "5y"
    history_interval: str = "1d"

    # Batch fetching
    batch_size: int = 50
    batch_delay_seconds: float = 1.0
    parallel_jobs: int = 4

    # Technical indicator periods
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std: float = 2.0
    sma_short: int = 50
    sma_mid: int = 150
    sma_long: int = 200
    ema_fast: int = 21
    ema_slow: int = 55
    adx_period: int = 14
    atr_period: int = 14
    stoch_k: int = 14
    stoch_d: int = 3
    supertrend_period: int = 10
    supertrend_multiplier: float = 3.0
    rvol_period: int = 20

    # Strategy sub-configs
    canslim: CANSLIMConfig = field(default_factory=CANSLIMConfig)
    value: ValueConfig = field(default_factory=ValueConfig)
    garp: GARPConfig = field(default_factory=GARPConfig)
    momentum: MomentumConfig = field(default_factory=MomentumConfig)
    india_growth: IndiaGrowthConfig = field(default_factory=IndiaGrowthConfig)
    sepa: SEPAConfig = field(default_factory=SEPAConfig)

    # Buy/Target/Stop-loss
    target1_pct: float = 0.175
    target2_pct: float = 0.35
    atr_stop_loss_multiplier: float = 1.75

    # Composite score weights
    weight_strategy: float = 0.45
    weight_technical: float = 0.25
    weight_fundamental: float = 0.20
    weight_sentiment: float = 0.10

    # Minimum score to appear in results
    min_composite_score: float = 40.0

    # Sentiment
    sentiment_backend: str = "vader"   # "vader" | "finbert"
    finbert_model: str = "ProsusAI/finbert"
    finbert_cache_dir: str = str(ROOT / "cache" / "models")

    # API keys (optional)
    finnhub_api_key: str = ""

    # UI
    max_results_display: int = 50
    chart_theme: str = "plotly_dark"


# Module-level singleton
settings = Settings()
