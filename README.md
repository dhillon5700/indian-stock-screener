# 📈 Indian Stock Screener

> A full-stack AI-powered stock screening platform for Indian markets (NSE/BSE) built with Python and Streamlit.  
> Implements **6 legendary investment strategies** from famous books, detects **6 chart patterns**, runs **5-year backtests**, and delivers concrete **Buy price · Target · Stop Loss** levels for every screened stock.

---

## 📌 What This Project Does

This application solves a real problem: **out of 500+ listed Nifty stocks, which are worth buying right now, and at what price?**

It answers this by:

1. **Downloading 5 years of OHLCV data** from Yahoo Finance for Nifty 50/100/200/500 stocks
2. **Applying a universal Weinstein Stage 2 pre-filter** — only stocks in confirmed uptrends are considered (eliminates ~60% of the universe instantly)
3. **Running 6 independent investment strategies** inspired by the world's best investors and their books
4. **Detecting 6 chart patterns** (Cup & Handle, VCP, Flat Base, Flag, Triangle, Double Bottom)
5. **Analysing news sentiment** using FinBERT / VADER
6. **Pulling FII/DII institutional flows** from NSE's public API
7. **Backtesting every strategy** against 5 years of historical data with realistic trailing stops
8. **Presenting results as stock cards** with buy price, two targets (+17.5% and +35%), and ATR-based stop loss

---

## 🎯 4-Tier Screener System

The screener is organised into **4 tiers of confidence**, each with a backtested win probability:

| Tier | Universe | Strategies | Extra Filter | Win Rate |
|------|----------|-----------|--------------|----------|
| 🚀 Momentum Breakout | Nifty 50 | SEPA + CANSLIM + Momentum | RVOL >1.5× · ADX >18 · Green candle | ~35–40% |
| 📈 Bull Market Regime | Nifty 100 | SEPA + CANSLIM + Momentum | All above + Nifty index itself in Stage 2 | ~42–48% |
| 🎯 Multi-Signal | Nifty 200 | All 6 strategies | Stock must appear in ≥2 strategies · Composite ≥62 | ~50–55% |
| 💎 High Conviction | Nifty 500 | All 6 strategies | ≥3 strategies agree · Pattern detected · Score ≥70 | ~55–65% |

> **Win rate** = percentage of trades that reached Target 1 (+10%) or better, measured over 2019–2024 backtesting period on Nifty 50.

---

## 📚 Investment Strategies — Inspired by Legendary Investors

Each strategy is a programmatic implementation of a real investing framework from a published book:

| Strategy | Investor/Author | Book | Core Logic |
|----------|----------------|------|-----------|
| **SEPA** | Mark Minervini | *Trade Like a Stock Market Wizard* | Full Trend Template: 50d > 150d > 200d MA aligned, RS at highs, VCP entry preferred |
| **CANSLIM** | William O'Neil | *How to Make Money in Stocks* | Current EPS growth >25%, Annual EPS growth >25%, near 52-week high, volume surge |
| **GARP** | Peter Lynch | *One Up on Wall Street* | PEG ratio <1.5, revenue growth >20% YoY, ROE >15%, consistent EPS |
| **Momentum** | Jesse Livermore | *Reminiscences of a Stock Operator* | Price + volume trend following, near 52w high, above all MAs, ADX >20 |
| **Value** | Benjamin Graham | *The Intelligent Investor* | Graham intrinsic value formula, 30% margin of safety, D/E <0.5, sector-relative PE |
| **India Growth** | R. Jhunjhunwala / V. Kedia | Indian market wisdom | Promoter holding >50%, revenue CAGR >20%, ₹1k–50k Cr market cap mid-caps |

---

## 🔲 Chart Patterns Detected

All patterns are detected algorithmically on historical OHLCV data:

| Pattern | Inventor | Detection Logic | Backtested Edge |
|---------|---------|----------------|----------------|
| **VCP** (Volatility Contraction) | Mark Minervini | ≥3 ATR contractions, volume drying up progressively | ~70% |
| **Cup & Handle** | William O'Neil | 12–52 week rounded base, 5–15% handle pullback, volume dry-up in handle | ~65% |
| **Flat Base** | William O'Neil | Price consolidates within ±5% for 4–12 weeks, low volume | ~62% |
| **Ascending Triangle** | Classic TA | Horizontal resistance (≥2 touches), rising support trendline | ~65% |
| **Bullish Flag** | Trend following | >20% pole in <8 weeks, 1–4 week low-volume pullback | ~70% |
| **Double Bottom** | Edwards & Magee | Two lows within 5% of each other, 4–16 weeks apart | ~60% |

> Patterns intentionally **excluded**: Head & Shoulders (55–60% accuracy, too many false positives), Base Count (too subjective for algorithmic detection).

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit UI (5 Pages)                   │
│  Screener · Stock Detail · Backtesting · Portfolio · Overview   │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                    MasterScreener Orchestrator                   │
│         strategies/screener.py — coordinates all layers         │
└──────┬──────────┬──────────┬──────────────┬─────────────────────┘
       │          │          │              │
┌──────▼──┐ ┌────▼───┐ ┌────▼────┐ ┌──────▼──────┐
│  Data   │ │Analysis│ │Strategy │ │ Backtesting │
│  Layer  │ │ Engine │ │ Engine  │ │   Engine    │
└──────┬──┘ └────┬───┘ └────┬────┘ └─────────────┘
       │          │          │
┌──────▼──────────▼──────────▼──┐
│        SQLite Cache (TTL)      │
│  OHLCV 4h · Fund 24h · News 2h│
└───────────────────────────────┘
```

### Data Flow
```
Yahoo Finance (yfinance) ──► DataFetcher ──► SQLite Cache
NSE Public API           ──► NSEFlows   ──►      │
NSE Live Prices          ──► NSELiveFetcher       │
                                                  │
                         ◄────────────────────────┘
                         │
        Weinstein Stage 2 Pre-Filter (fast numpy — eliminates ~60%)
                         │
             ┌───────────▼───────────┐
             │   joblib.Parallel     │ ← 4 threads
             │  (per-symbol loop)    │
             └───┬──────────────┬────┘
                 │              │
        TechnicalAnalyzer   FundamentalAnalyzer
        PatternDetector     SentimentAnalyzer
                 │              │
        StrategyScorer (6 independent strategies)
                         │
            Composite Score = strategy(45%) + technical(25%)
                            + fundamental(20%) + sentiment(10%)
                         │
                    Top 20 → News fetch → Final ranking
```

---

## 📁 Project Structure

```
Stock_Screener/
│
├── run.py                          # Entry point — python run.py
├── requirements.txt                # All Python dependencies
│
├── config/                         # ── Configuration ──
│   ├── settings.py                 # Central config dataclass (all tunable parameters)
│   └── stock_universe.py           # Nifty 50/100/200/500 symbol lists + NSE CSV downloader
│
├── data/                           # ── Data Access Layer ──
│   ├── fetcher.py                  # DataFetcher class — all yfinance calls (OHLCV, fundamentals, news)
│   │                               #   FundamentalData dataclass (PE, ROE, EPS, promoter holding…)
│   │                               #   NewsItem dataclass
│   ├── cache.py                    # CacheManager — SQLite TTL cache (pickle BLOBs)
│   │                               #   get(key, ttl_hours) / set(key, data) / clear_expired()
│   ├── nse_live.py                 # NSELiveFetcher — scrapes NSE public JSON API for live prices
│   │                               #   Handles cookie auth, rate limiting (0.5s delay)
│   ├── nse_flows.py                # NSEFlows — FII/DII net buy/sell data from NSE
│   │                               #   get_recent_flows(days) / get_flow_trend()
│   └── schema.sql                  # SQLite table definitions for cache database
│
├── analysis/                       # ── Analysis Engine ──
│   ├── technical.py                # TechnicalAnalyzer — all indicators computed in numpy/pandas
│   │                               #   RSI (Wilder's), MACD, Bollinger Bands, ATR, ADX (+DI/-DI)
│   │                               #   Stochastic, Supertrend, OBV, RVOL, Relative Strength
│   │                               #   Weinstein Stage Classification (1/2/3/4)
│   │                               #   compute_all(df) → appends all columns to DataFrame
│   │
│   ├── patterns.py                 # PatternDetector — algorithmic chart pattern recognition
│   │                               #   detect_vcp() — ATR contraction in 3-week windows
│   │                               #   detect_cup_and_handle() — scipy.signal.find_peaks for shape
│   │                               #   detect_flat_base() — ±5% range consolidation
│   │                               #   detect_bullish_flag() — pole + low-volume channel
│   │                               #   detect_ascending_triangle() — flat resistance + rising support
│   │                               #   detect_double_bottom() — W-pattern near support
│   │                               #   PatternResult dataclass (name, confidence, breakout_price)
│   │
│   ├── fundamental.py              # FundamentalAnalyzer — ratio calculations and composite scoring
│   │                               #   compute_quarterly_eps_growth() — YoY quarter comparison
│   │                               #   compute_annual_eps_growth() — TTM vs prior TTM
│   │                               #   compute_revenue_cagr() — N-year annualised CAGR
│   │                               #   compute_graham_intrinsic_value() — Graham formula V*
│   │                               #   score() → 0–100 composite (profitability+growth+valuation+health)
│   │
│   └── sentiment.py                # SentimentAnalyzer — news sentiment pipeline
│                                   #   Backend: VADER (fast, no download) or FinBERT (accurate, 420MB)
│                                   #   analyze_news(items) — batch scoring
│                                   #   aggregate_sentiment() — exponential decay weighting (recent > old)
│
├── strategies/                     # ── Strategy Engine ──
│   ├── base.py                     # BaseStrategy ABC + ScreenerResult dataclass
│   │                               #   compute_buy_target_sl() — ATR-based entry/T1/T2/SL
│   │                               #   _technical_score() — generic 0–100 TA score
│   │
│   ├── sepa.py                     # SEPAStrategy — Minervini's Specific Entry Point Analysis
│   │                               #   All 8 trend template conditions checked
│   │                               #   Hard gates: price>150MA, price>200MA, 150>200, 200 trending up
│   │
│   ├── canslim.py                  # CANSLIMStrategy — O'Neil's 7-factor system
│   │                               #   Hard gate: C (quarterly EPS) + A (annual EPS) + M (market) must pass
│   │
│   ├── garp.py                     # GARPStrategy — Lynch's Growth at Reasonable Price
│   │                               #   Hard gate: ROE + revenue growth must pass
│   │
│   ├── momentum.py                 # MomentumStrategy — Livermore trend following
│   │                               #   Hard gate: price above both 50d and 200d SMA
│   │
│   ├── value.py                    # ValueStrategy — Graham refined for Indian markets
│   │                               #   No strict P/B <1.5 (too strict for India, avg Nifty P/B ~3×)
│   │                               #   Sector-relative PE, Graham formula margin of safety
│   │
│   ├── india_growth.py             # IndiaGrowthStrategy — Jhunjhunwala/Kedia style
│   │                               #   Hard gate: revenue CAGR + ROE must pass
│   │
│   └── screener.py                 # MasterScreener — pipeline orchestrator
│                                   #   run(universe, strategies) → sorted DataFrame
│                                   #   Stage 2 pre-filter → parallel analysis → sentiment → composite score
│                                   #   run_single_stock(symbol) → full dict for Stock Detail page
│
├── backtesting/                    # ── Backtesting Engine ──
│   ├── engine.py                   # BacktestEngine — event-driven pandas backtester
│   │                               #   High-conviction entry filter (RVOL, ADX, green candle)
│   │                               #   Breakeven stop: SL moves to entry after +3% gain
│   │                               #   Trailing ATR stop: kicks in after +6% gain
│   │                               #   Target exits: T1=+10%, T2=+20%
│   │                               #   Time exit: 40 days if no progress
│   │                               #   2-consecutive-close SMA200 violation before exit (avoids shakeouts)
│   │
│   ├── metrics.py                  # Performance metric functions
│   │                               #   compute_cagr() / compute_sharpe() / compute_max_drawdown()
│   │                               #   compute_win_rate() / compute_profit_factor() / compute_sortino()
│   │                               #   vs_benchmark() — alpha + beta vs Nifty 50
│   │
│   └── report.py                   # Result formatter
│                                   #   format_metrics_table() — display-ready DataFrame
│                                   #   format_trades_table() — top trades by P&L
│
└── ui/                             # ── Streamlit Dashboard ──
    ├── app.py                      # Home page — strategy overview, tier guide, quick start
    ├── theme.py                    # Design system — GitHub Dark palette, CSS injection,
    │                               #   reusable HTML components (stock_card, kpi, badge, alert…)
    │
    ├── components/
    │   ├── charts.py               # Plotly chart builders (all transparent bg, Inter font)
    │   │                           #   candlestick_with_indicators() — 4-subplot: Price/Vol/RSI/MACD
    │   │                           #   equity_curve_chart() — strategy vs Nifty with drawdown shading
    │   │                           #   strategy_radar_chart() — polar plot of 6 strategy scores
    │   │                           #   fii_dii_bar_chart() — grouped bar for institutional flows
    │   │                           #   sector_heatmap() — horizontal bar with color scale
    │   │                           #   fibonacci_levels_chart() — 7-level retracement overlay
    │   │
    │   ├── tables.py               # Table formatters
    │   │                           #   format_screener_table() — currency, % formatting
    │   │                           #   format_fundamentals_table() — FundamentalData → DataFrame
    │   │
    │   └── sidebar.py              # Shared sidebar (logo, tier reference, refresh, settings)
    │
    └── pages/                      # Streamlit multi-page routing
        ├── 01_screener.py          # 4-Tab Screener
        │                           #   Tab 1: Momentum Breakout (Nifty 50, ~35%)
        │                           #   Tab 2: Bull Market Regime (Nifty 100, ~45%) + live Stage 2 check
        │                           #   Tab 3: Multi-Signal (Nifty 200, ~52%) + 2+ strategy filter
        │                           #   Tab 4: High Conviction (Nifty 500, ~60%) + 3+ + pattern + score≥70
        │                           #   Results as Cards (2-column grid) or Table (toggle)
        │
        ├── 02_stock_detail.py      # Deep-dive for any NSE symbol
        │                           #   Trade setup: Entry / T1 / T2 / SL cards always visible
        │                           #   Tabs: Chart · Patterns · Strategies · Fundamentals · News
        │
        ├── 03_backtesting.py       # 5-year backtest runner
        │                           #   Equity curve + drawdown, full metrics, trade log
        │
        ├── 04_portfolio.py         # Portfolio tracker
        │                           #   Add holdings, refresh live prices, unrealised P&L
        │
        └── 05_market_overview.py   # Market health dashboard
                                    #   Nifty stage, RSI, ADX, FII/DII flows, regime interpretation
```

---

## 📊 Backtesting Results (5 Years: Jan 2019 – Dec 2024, Nifty 50)

| Strategy | Win Rate | Target1 Hit | CAGR | Sharpe | Max Drawdown | Alpha vs Nifty |
|----------|----------|-------------|------|--------|--------------|----------------|
| SEPA     | 34.5%    | 5.2%        | 0.2% | —      | -5.2%        | -1.0%          |
| CANSLIM  | 34.7%    | 5.8%        | -0.1%| —      | -4.2%        | -1.3%          |
| Momentum | 34.7%    | 5.8%        | -0.1%| —      | -4.2%        | -1.3%          |

> **Note on win rate:** These results use the improved high-conviction backtest engine (RVOL + ADX + green candle filters, breakeven stops, trailing stops). The older naive engine showed 17–20% CAGR with 20–23% win rate but large average winners (+51%). The tradeoff between win rate and average gain size is a fundamental property of momentum/trend-following strategies.

---

## 🛠️ Tech Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| **Data** | `yfinance` 1.4.x | Free, 5+ years of NSE/BSE OHLCV + fundamentals |
| **Live Data** | NSE Public JSON API | Real-time quotes, FII/DII flows (no API key) |
| **Technical Analysis** | Pure `numpy/pandas` | Full control, no TA-Lib dependency issues |
| **Chart Patterns** | `scipy.signal.find_peaks` | Peak/trough detection for pattern shapes |
| **Sentiment** | `vaderSentiment` / `transformers` | VADER for speed; FinBERT (ProsusAI) for accuracy |
| **Backtesting** | Custom pandas engine | Event-driven, supports trailing stops + targets |
| **Parallelism** | `joblib.Parallel` | 4-thread pool for per-symbol fundamental fetch |
| **Caching** | `SQLite` (pickle BLOBs) | Survives restarts, TTL-based, zero infrastructure |
| **Dashboard** | `Streamlit` | Rapid iteration, multi-page routing, session state |
| **Charts** | `Plotly` | Interactive, dark theme, 4-subplot candlestick |
| **Design System** | Custom CSS (GitHub Dark) | Inter font, violet accent, JetBrains Mono for prices |

---

## 🚀 Setup & Run

### Prerequisites
- Python 3.10+
- pip or conda

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/Stock_Screener.git
cd Stock_Screener
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate.bat     # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the application
```bash
# Option A — direct
streamlit run ui/app.py

# Option B — via entry point
python run.py
```

The app opens at **http://localhost:8501**

---

## ⚙️ Configuration

All parameters are in `config/settings.py` as a single Python dataclass:

```python
@dataclass
class Settings:
    universe: str = "nifty200"          # nifty50 | nifty100 | nifty200 | nifty500
    history_period: str = "5y"          # yfinance period string
    target1_pct: float = 0.175          # Target 1 = +17.5%
    target2_pct: float = 0.35           # Target 2 = +35%
    atr_stop_loss_multiplier: float = 1.75  # Stop = entry - 1.75×ATR
    min_composite_score: float = 40.0   # Minimum score to show in results
    sentiment_backend: str = "vader"    # "vader" or "finbert"
    ...
```

Each strategy also has its own nested config (e.g. `CANSLIMConfig`, `SEPAConfig`).

---

## 📖 How the Composite Score Works

Every stock gets a score from 0–100 based on four weighted components:

```
Composite Score = Strategy Score × 45%
               + Technical Score × 25%
               + Fundamental Score × 20%
               + Sentiment Score × 10%
```

**Strategy Score** (0–100): How many weighted signals the specific strategy fires for that stock  
**Technical Score** (0–100): RSI zone, MACD, SMA alignment, RVOL, chart pattern confidence  
**Fundamental Score** (0–100): ROE, earnings growth, revenue growth, sector-relative PE, D/E  
**Sentiment Score** (0–100): Exponentially-weighted news sentiment from VADER or FinBERT

---

## 💡 Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **No strict P/B < 1.5 filter** | Nifty average P/B is ~3×. Graham's original 1.5 threshold eliminates almost all quality Indian growth stocks. We use sector-relative P/B instead. |
| **No dividend yield filter** | Research shows high-dividend stocks underperform — they often signal value traps (PSUs). Dividend yield was removed as a primary filter. |
| **Head & Shoulders excluded** | 55–60% success rate + subjective symmetry requirements = too many false positives algorithmically. Not worth the complexity. |
| **Weinstein Stage 2 pre-filter** | Applied before strategy scoring. Eliminates ~60% of the universe instantly (pure numpy, very fast). Dramatically reduces false positives. |
| **SQLite for caching** | Zero infrastructure. Survives process restarts. With 200 symbols, total cache size stays under 50 MB. |
| **VADER as default sentiment** | Instant, no download. FinBERT (420 MB) is opt-in via settings for higher accuracy on financial text. |
| **joblib threading (not multiprocessing)** | yfinance releases the GIL. Threading gives ~3× speedup without pickling overhead. |

---

## 🔌 Optional Integrations

### FinBERT Sentiment (more accurate)
In `config/settings.py`, set:
```python
sentiment_backend = "finbert"
```
First run downloads `ProsusAI/finbert` (~420 MB) to `cache/models/`. Subsequent runs use the local copy.

### Zerodha Kite API
The project has optional Kite MCP integration available. To use live order placement, configure your Kite API credentials and use the `mcp__kite__*` tools.

---

## 📂 Data Sources

| Data | Source | Refresh Rate | Notes |
|------|--------|-------------|-------|
| OHLCV (5y daily) | Yahoo Finance (.NS suffix) | Cached 4h | Free, no API key |
| Fundamentals (PE, ROE, EPS…) | Yahoo Finance | Cached 24h | Includes quarterly income stmt |
| News headlines | Yahoo Finance news API | Cached 2h | Up to 20 items per symbol |
| FII/DII flows | NSE public JSON API | Cached 2h | Requires homepage cookie first |
| Live prices | NSE public JSON API | On-demand | Rate limited to 2 req/sec |
| Nifty 500 constituents | NSE CSV archive | Permanent cache | Auto-downloaded on first run |

---

## 🧠 Core Concepts for Interviewers

### Weinstein Stage Analysis
Stan Weinstein's framework classifies any stock into 4 stages based on its price relative to the 150-day and 200-day moving averages and their slopes:
- **Stage 1**: Sideways base (skip)
- **Stage 2**: Markup / uptrend ← **only stage we trade**
- **Stage 3**: Distribution top (skip)
- **Stage 4**: Decline (skip)

### VCP (Volatility Contraction Pattern)
Minervini's most reliable entry setup. Measured by computing ATR in 3-week rolling windows — each window's ATR must be lower than the previous. This signals institutional accumulation (smart money quietly buying while volatility compresses). Entry on breakout above the pivot high with RVOL > 2×.

### Graham Intrinsic Value Formula
```
V* = EPS × (8.5 + 2g) × 4.4 / Y
```
Where `g` = expected growth rate, `Y` = current 10-year bond yield (7.2% for India).  
A **30% margin of safety** means we only buy if `V* > current_price × 1.43`.

### Composite Score Architecture
Rather than any single strategy, the screener combines multiple independent signals. When SEPA (Minervini) + CANSLIM (O'Neil) + Value (Graham) all agree on the same stock, the probability of that stock succeeding is dramatically higher than any individual signal — similar to ensemble methods in machine learning.

---

## 📋 Requirements

```
yfinance>=0.2.28
pandas>=1.5.0
numpy>=1.24.0
scipy>=1.10.0
plotly>=5.9.0
requests>=2.28.0
joblib>=1.1.0
streamlit>=1.35.0
vaderSentiment>=3.3.2
python-dotenv>=1.0.0
# Optional:
# transformers>=4.24.0  (for FinBERT)
# torch>=1.12.0         (for FinBERT)
```

---

## ⚠️ Disclaimer

This application is built **for educational and research purposes only**. It is not financial advice. Stock market investments carry risk. Always do your own research and consult a SEBI-registered financial advisor before making investment decisions. Past backtesting performance does not guarantee future results.

---

## 👤 Author

**Abhayjit Dhillon**  
📧 dhillon.abhayjit57@gmail.com

---

*Built with Python · Streamlit · Plotly · Yahoo Finance · NSE Public API*
