# Swing module: NSE swing-trading research and signals

> **Educational research tool, not investment advice.** The module only generates signals. It never places orders.

This module lives inside Stock Screener. All of its code is in `swing/` and its data is in the git-ignored `swing/storage/`. The screener's own fetcher and cache are never touched.

| Phase | Status |
|---|---|
| 1. Data layer | built |
| 2. Indicators and setup scanner | built |
| 3. Rule-based backtest | built |
| 4. Momentum benchmark | built |
| 5. ML layer | built (verdict: not accepted) |
| 6. Daily pipeline, single-stock analysis | built |
| 7. Tracking and retraining | not started |

## Setup

This module needs Python 3.11 or newer. It is developed on 3.12.

```bash
conda create -n screener python=3.12
conda activate screener
pip install -r requirements.txt        # includes -r swing/requirements.txt
```

## Run

```bash
python -m swing.main serve             # Stock Screener UI + /swing API on one port (8501)
python -m swing.main update-data       # incremental update (first run is a full download)
python -m swing.main update-data --bhavcopy-full   # one-off NSE archive backfill (see below)
python -m swing.main universe --date 2023-06-30
python -m swing.main quality
python -m swing.main scan [--date 2024-03-15]      # setups on a date (default: latest session)
python -m swing.main backtest [--variant fixed_2r] [--stop atr] [--regime on]   # rule-based backtest grid
python -m swing.main backtest --experiment swing_cost_aware_v1                  # a pre-registered experiment
python -m swing.main momentum                                                   # momentum benchmark
python -m swing.main train                                                      # Phase 5 walk-forward + decision + final model
python -m swing.main models                                                     # model registry
python -m swing.main daily                                                      # the daily pipeline and report
python -m swing.main analyze TATAMOTORS                                         # single-stock analysis
```

`serve` uses Streamlit's ASGI `App` to mount the API at `/swing` next to the unchanged `ui/app.py`. `App` is experimental in Streamlit. If a future release drops it, run the two servers separately: `streamlit run ui/app.py` and `uvicorn swing.api:app --port 8502`.

### Endpoints

All endpoints return JSON. Add `?format=html` to get a mobile-friendly page. Every response includes the disclaimer.

| Method | Path | What it does |
|---|---|---|
| POST | `/swing/update-data?bhavcopy_full=false` | Starts a background job and returns a `job_id` |
| GET | `/swing/jobs/{id}` | Status of a job, with its result |
| GET | `/swing/quality` | Latest data-quality report |
| GET | `/swing/universe?date=YYYY-MM-DD` | Point-in-time Nifty 500, with cap bucket and sector |
| GET | `/swing/scan?date=YYYY-MM-DD` | Setups that pass the trend filter on that date, with stops, targets, RS rank and event notes |
| POST | `/swing/backtest?variant=&stop=&regime=&start=&end=` | Starts the backtest grid (or part of it) as a background job |
| POST | `/swing/train` | Runs Phase 5 as a job: walk-forward evaluation, the pre-registered decision, the final model and one holdout evaluation |
| POST | `/swing/daily?force=&skip_update=` | Runs the daily pipeline as a job |
| GET | `/swing/shortlist` | The latest daily report, JSON or `?format=html` |
| GET / PUT | `/swing/positions` | Reads your positions file, or replaces it (validated) |
| GET | `/swing/analyze/{symbol}?date=` | Single-stock analysis, JSON, `?format=html` or `?format=csv` |
| GET | `/swing/models` | Model registry: versions, status and metadata |
| POST / GET | `/swing/momentum` | Runs the momentum benchmark as a job (POST), or returns the latest result, JSON or `?format=html` (GET) |
| GET | `/swing/backtest`, `/swing/backtest/{run_id}` | Lists runs, or returns one run's summary (`?format=html` returns the full report) |
| GET | `/swing/` | Module home |

The Streamlit sidebar has a new **Swing** page (`ui/pages/06_swing.py`).

## Tests

```bash
pytest swing/tests                        # offline: network is blocked, fake sources are used
pytest -m live swing/tests/test_live.py   # live: yfinance and NSE
pytest swing/tests/test_host_app.py       # the existing Stock Screener still works
```

## Data layer (Phase 1)

### Sources

| Data | Source |
|---|---|
| **Stock OHLCV (primary)** | NSE bhavcopy in all three formats, detected from the columns, adjusted with NSE's split/bonus announcements (`sources.primary_ohlcv: nse`) |
| Stock OHLCV (cross-check) | yfinance (`auto_adjust=False, actions=True`), stored separately in `ohlcv_yahoo/` and compared bar by bar in the quality report |
| Indices | yfinance for Nifty 50, Nifty 500, VIX, Bank, IT and Pharma; NSE's daily `ind_close_all` file for the other sector indices (Yahoo returns about one bar a month for those). The two sources are cross-checked. |
| Delivery %, delisted stocks | NSE bhavcopy |
| Reference data | NSE constituent lists, symbol changes, holidays, board meetings (results dates, with the real announcement timestamp), corporate actions (split, bonus, demerger, arrangement, rights), F&O ban, FII/DII |

### Why NSE is the primary price source

The original design had yfinance as primary and bhavcopy for validation. On 2026-09-30, every Yahoo bar was compared with NSE's own prices: 1.22 million bars, 777 stocks, 2019 to 2026. **2.35% of the bars disagreed** by more than 0.5%. The problems were systematic, not noise:

- **Wrong split records** on days with a bonus and a split together, for example BAJFINANCE 2025-06-16 (NSE 10x, Yahoo 2x), CGCL, EASEMYTRIP and CUPID.
- **Adjustment breaks at year boundaries.** MOTILALOFS is unadjusted before 2024-01-01 even though its bonus was 2024-06-10, which puts a fake −75% day in the adjusted series. TRENT and CONCOR show the same pattern.
- **Inconsistent demerger handling.** Yahoo adjusted RELIANCE, ITC, SIEMENS and NMDC for their demergers but did not adjust Tata Motors.
- **Unadjusted Muhurat-session bars**, for example THYROCARE and INDIAMART in 2019 and 2020.
- **Late publication.** 309 stocks had no bar for 2026-09-29 more than 16 hours after the close.

The bhavcopy is the exchange's own record. It has every session, including weekend special sessions, delisted stocks and delivery %. Adjusting it with NSE's announcements passes every quality check. Setting `sources.primary_ohlcv: yfinance` restores the original design unchanged, including the split-repair step in `data/repair.py`.

### Price convention

Each stock file has these columns: `date, open, high, low, close, volume` (adjusted), `raw_open … raw_volume` (as traded), `adj_factor`, `split_ratio` and `source`. The relationships are:

- `close = raw_close × adj_factor`
- `volume = raw_volume / adj_factor`, so turnover is identical in both.

Prices are adjusted for splits and bonuses only, not dividends. Rupee thresholds for a past date, such as the ₹50 price floor, use the raw prices.

### Corporate actions

NSE's bhavcopy `PREV_CLOSE` is **not** adjusted on ex-dates. This was verified in all three formats, so it cannot be used to infer actions. Instead:

- **Splits and bonuses** are applied from NSE's announcements, combined when several fall on one day. Bonuses of preference shares (NCRPS) and debentures are excluded. Feed errors are fixed in `data/reference/corporate_action_overrides.csv`, where every row is cited. For example, HERITGFOOD's 1:1 bonus appears in NSE's feed as "Rights 1:1 @ Premium Rs 0".
- **Demergers, schemes of arrangement and rights issues** are recorded as events but **not** price-adjusted. A move on one of those dates is an info note in the quality report, and the backtest skips trades that span one (`events.skip_trades_spanning_events`).
- **Overnight gaps** that look like a split but have no announcement are flagged for review. They are never applied.

### Incremental updates

- Each run fetches from the last stored date, re-fetching that day as an overlap. If the overlap bar moved by more than 0.5%, or a new split appears, the symbol's full history is re-downloaded.
- Before 16:30 IST, the latest session is the previous one.
- Yahoo sometimes publishes the day's bar late. The summary lists `behind_latest`, and the next run picks those bars up.
- A failing step is logged and the run continues. Failures are listed in the summary and in `update_log`.
- A bhavcopy 404 more than 3 days old is recorded as a holiday and never requested again.
- Weekends are probed once for special sessions: Muhurat trading, Budget-day Saturdays and NSE's disaster-recovery drills. Nine were found since 2019. A file whose internal date doesn't match the requested date is rejected. NSE serves the previous session's file under Sunday URLs, and a couple of weekday archives are misfiled.
- Raw downloads are cached in `storage/raw/`.
- With NSE as primary, the bhavcopy history is always fetched in full on the first run. `--bhavcopy-full` additionally backfills the NSE sector-index history and the F&O-ban history since `history.start_date`. Normal runs fetch only what is missing.

### Measured timings (2026-09-30, M1, home connection, NSE throttle 0.5 s)

| Run | Time |
|---|---|
| Daily incremental update: all 829 stocks, Yahoo cross-check, quality | **39–53 s** |
| First run, Yahoo primary (the original design) | 98 s |
| First run, NSE primary (the bhavcopy history is required) | about 30 min, estimated from the measured per-day rate: roughly 1,900 bhavcopy days and about 800 weekend probes at the 0.5 s throttle. This is over the 20-minute target. Lowering `sources.nse.throttle_seconds` would shorten it, but NSE may block faster clients. |
| `--bhavcopy-full` sector-index and F&O-ban history | about 32 min, once |

### Survivorship bias

Point-in-time membership is rebuilt from `data/reference/index_changes.csv` by walking backwards from today's constituent lists. The file holds 2,685 changes extracted from 1,021 NSE Indices press releases, and it is **audited back to 2019-01-01**:

- All five indices have exactly the right size on every trading day.
- 25 of 25 archived constituent lists match the reconstruction.

See `data/reference/README.md` for how the file was sourced and checked. The price universe is every stock that was in the Nifty 500 at any point since 2019: 829 stocks, 329 of them no longer members. If `universe.change_log_audited_from` is unset or later than `history.start_date`, every run prints a survivorship-bias warning.

### Look-ahead guards in this phase

- A partial intraday bar is never stored.
- Membership intervals are `[start, end)` and use effective dates, not announcement dates.
- Results dates carry the time NSE broadcast the announcement.
- Everything here is stored as of its own date. The feature-level no-look-ahead tests come in Phase 2 and Phase 5.

## Indicators and scanner (Phase 2)

### Indicators (`features/indicators.py`)

- **Averages and oscillators:** EMA 20/50, SMA 50/150/200, RSI(14) and ATR(14), using Wilder smoothing.
- **Volume and turnover:** the 20-day average of volume and of turnover in ₹ crore. The **volume ratio** is today's volume divided by the average of the *prior* 20 sessions, so a surge day does not inflate its own baseline.
- **Range:** 52-week high and low (252 sessions), where in the day's range the close sits, and 10- and 50-day range contraction.
- **Relative strength vs Nifty 50** over 3 and 6 months: `(1 + r_stock) / (1 + r_nifty) − 1`. The RS score blends the two (`rs_rank_weights`). The RS rank is its percentile, 0–100, across that day's universe.

Every value at day *t* uses only rows up to *t*. Tests recompute everything on data cut off at *t* and require identical results.

### Trend filter (`scanner/trend.py`)

A stock passes when all of these hold:

- SMA50 > SMA150 > SMA200;
- SMA200 is above its level 20 sessions earlier;
- the close is within 25% of the 52-week high and at least 25% above the 52-week low;
- average turnover is at least ₹10 crore;
- the **raw** (as-traded) close is at least ₹50.

Missing history fails a rule, so nothing passes before SMA200 exists. That makes 2020 the first year with signals.

### Setups (`scanner/setups.py`): how the rules were interpreted

| Setup | Signal on day *t* | Structure stop |
|---|---|---|
| Breakout | Close above the prior 20-day high (today excluded); volume ratio ≥ 1.5; close in the top 40% of the day's range; close no more than 5% above the level | 10-day swing low |
| Pullback | In the last 3 sessions (today included), a low within 1% of EMA20 or EMA50, with no close more than 3% below that EMA; today is a bullish candle (close > open) closing above the prior day's high; RSI between 40 and 65 | Lowest low of those 3 sessions |
| Cup and handle | Left rim is a local high (±5 sessions). The cup lasts 6–26 weeks and is 12–35% deep, with its bottom in the middle 50% of the cup. The right rim is within 5% of the left, and no high inside the cup exceeds the rims. The handle lasts 1–5 weeks, is at most 12% deep, sits in the upper half of the cup, and has lower average volume than the cup's right side. Signal when the close breaks above the handle high (the right rim) on volume ≥ 1.3× | Handle low |
| Tight base / VCP | The base is measured through *t−1*, so the trigger day cannot widen it. The 10-day range is under 50% of the 50-day range and under 8%; the prior close is within 10% of the 52-week high; 10-day average volume is under 0.8× the 50-day average. Trigger: close above the prior 10-day high | 10-day base low |
| 52-week-high breakout (off by default) | Close above the prior 252-day high on volume ≥ 1.5× | 10-day swing low |

### Scan output (`scanner/scan.py`)

The scan covers the **point-in-time** members on the scan date. Each stock's data is cut off at that date before anything is computed.

- **Entry reference:** the signal-day close. The Phase 3 backtest enters at the next open.
- **Stops:** the ATR stop is entry − 2 × ATR, and the structure stop is the structure level less 0.5%. The default is the ATR stop.
- **Target** = entry + 2R.
- **`risk_ok`** flags stops closer than 1% or wider than 10%.
- **Notes:** sessions to the next results meeting, counting only meetings announced by the scan date, and F&O ban on the scan date.
- **Speed:** a single-date scan of 500 stocks takes about 25 s. Full history for all 829 stocks takes about 2 minutes.

**Census 2020–2026** (trend-passing signals on days the stock was an index member): 39,207 signals, about 20 a day. Pullbacks 26,229, breakouts 7,768, VCP 2,837, cup and handle 373. Pullbacks dominate because the rule is loose in a steady uptrend. Phase 5's model is what ranks them.

## Rule-based backtest (Phase 3)

### How the simulation works (`backtest/engine.py`)

Each session is processed in this order:

1. **At the open:**
   - Positions that gap through their stop exit at the open. So do fixed-target positions that gap through their target.
   - New entries fill at the open from the previous day's signals.
   - The entry rules are: regime filter, results blackout (using results dates known on the signal day), F&O ban, gap limit, stop distance between 1% and 10%, 6 positions, 2 per sector, 20% of equity per stock, and the monthly loss limit.
   - Sizing risks 1% of the previous close's equity per trade, halved while Nifty is below its 50-day average. There is no leverage.
2. **During the day:** if a bar touches both the stop and a profit level, the stop is assumed to have been hit first. Otherwise the order is stop, then partial profits, then the target.
3. **At the close:**
   - The time stop closes a trade after 20 sessions, counting the entry day as 1.
   - Trailing stops are tightened from the close.
   - **A position is closed at the close before any demerger, scheme-of-arrangement or rights ex-date.** These events are not price-adjusted, and their record dates are announced well in advance, so this rule could be followed live.
4. **At each financial-year end:** STCG is paid on the year's net realised gains, with losses offset only within that year (post-tax runs only).

When there are more signals than free slots, the rules-only baseline takes them in setup-priority order (`backtest.same_day_signal_priority`), then by RS rank. Phase 5 replaces this with ranking by expected value.

**The 20% cap usually binds.** With 2×ATR stops, a 1%-risk position is usually bigger than 20% of equity, so the cap decides its size. About five positions then use all the cash, so in practice the book holds about 5 positions, not 6.

### Results, 2020-01-01 to 2026-09-29 (run 20260930T094600-9ea3f6)

Starting capital is ₹10 lakh. Every leg pays charges and slippage.

| Variant | Trades | Win | PF | Exp. R | CAGR pre-tax | CAGR post-tax | Avg month post-tax | Max DD | Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_2r|atr|regime_on | 658 | 43% | 1.05 | 0.036 | 2.6% | 2.2% | 0.28% | -35.8% | -0.22 |
| fixed_2r|atr|regime_off | 814 | 44% | 1.06 | 0.058 | 4.8% | 2.7% | 0.38% | -35.7% | -0.12 |
| fixed_2r|structure|regime_on | 578 | 46% | 1.08 | 0.052 | 2.9% | 1.6% | 0.19% | -27.0% | -0.37 |
| fixed_2r|structure|regime_off | 725 | 45% | 1.02 | 0.028 | 1.1% | 0.2% | 0.15% | -36.4% | -0.33 |
| atr_trail|atr|regime_on | 550 | 42% | 1.09 | 0.044 | 4.0% | 2.7% | 0.30% | -30.6% | -0.18 |
| atr_trail|atr|regime_off | 666 | 42% | 1.11 | 0.095 | 7.8% | 5.1% | 0.61% | -41.6% | 0.02 |
| atr_trail|structure|regime_on | 516 | 43% | 1.07 | 0.008 | 2.5% | 1.5% | 0.19% | -30.0% | -0.32 |
| atr_trail|structure|regime_off | 669 | 40% | 0.93 | -0.019 | -3.1% | -4.0% | -0.17% | -40.4% | -0.53 |
| partial_1r_2r|atr|regime_on | 595 | 55% | 1.10 | 0.057 | 4.2% | 2.5% | 0.28% | -27.4% | -0.28 |
| partial_1r_2r|atr|regime_off | 743 | 55% | 1.07 | 0.047 | 4.2% | 2.0% | 0.29% | -30.3% | -0.23 |
| partial_1r_2r|structure|regime_on | 549 | 50% | 0.97 | -0.027 | -0.9% | -1.4% | -0.09% | -29.4% | -0.73 |
| partial_1r_2r|structure|regime_off | 723 | 51% | 0.93 | -0.022 | -3.3% | -4.1% | -0.26% | -36.5% | -0.72 |

| Benchmark | CAGR | Max DD |
|---|---:|---:|
| Nifty 50 buy and hold, post-tax | 8.8% | -38.4% |
| 13% fund, post-tax | 11.9% | n/a |

**No variant beats either benchmark**, and none comes close to the 3–4% a month goal. The best post-tax result is 0.6% a month.

**Signal study.** Every one of the 37,363 signals was traded on its own, net of costs:

| Setup | Signals | Target hit | Mean net R | 95% CI |
|---|---:|---:|---:|---:|
| breakout | 7541 | 23% | -0.036 | -0.065 to -0.007 |
| cup_handle | 334 | 23% | -0.053 | -0.189 to +0.083 |
| pullback | 26651 | 22% | -0.005 | -0.020 to +0.010 |
| vcp | 2837 | 24% | -0.040 | -0.088 to +0.008 |

**As specified, the setups have no edge after costs over this period** (all signals: mean -0.015R). They made money in the bull years 2020, 2021 and 2023, and lost in 2022 and 2024–26. The 2R target is hit about 22% of the time; breaking even needs about 33%, plus costs. Among signals, higher RS rank did not do better: the lowest quartile did best. No variant trips the leakage flags. Phase 5 will test whether a model can pick the profitable subset. The baseline to beat is this report.

## Momentum benchmark (Phase 4)

**Rules** (`momentum/strategy.py`):

- **Rebalance** monthly, at the open of the first session of each month.
- **Ranking** uses closes up to the previous session, over the point-in-time Nifty 500 members with at least ₹10 crore average turnover and 273 sessions of history. The score is the 6- and 12-month return, skipping the most recent month, divided by annualised volatility. Each is z-scored across that day's members and the two are averaged.
- **Holdings:** the top 25 at equal weight. A holding is sold when its rank drops below 50 or it leaves the index, and new positions are sized at equity ÷ 25.
- **Costs and events:** the same charges and slippage as the swing backtest, and the same forced exit before a demerger, arrangement or rights ex-date.
- **Tax** per financial year: 20% STCG on holdings kept under a year, and 12.5% LTCG above ₹1.25 lakh on longer ones. Short-term losses may offset long-term gains.

**Result, 2020-01-01 to 2026-09-29:** 24.0% CAGR pre-tax and **22.4% post-tax**, with a −33% maximum drawdown and a Sharpe of 0.73. It averaged 2.0% a month and 62% of months were positive. It made about 65 buys a year, and positions were held 137 days on average.

- **Against the swing strategy:** the best swing variant made 5.1% post-tax; Nifty 50 made 8.8% post-tax.
- **Sanity check:** its monthly returns correlate 0.82 with NSE's Nifty200 Momentum 30 and 0.92 with Nifty Alpha 50 (price indices, no costs: 15.7% and 23.1% CAGR). So the implementation behaves like real momentum.
- **Not a smooth ride:** it made 32.6% a year post-tax in 2020–2024, then **−20.4% annualised from 2025-01 to 2026-03**, when Nifty made −5.2%.

## Pre-registered swing experiment `swing_cost_aware_v1`

The variants, date splits and decision rule are in `config.yaml` under `experiments` and were committed before the run (commit e175b9e). The selection period is 2020–2024, validation is 2025-01 to 2026-03, and the holdout (2026-04 onwards) is reserved for Phase 5 and was not run.

| Variant (selection, post-tax) | Trades | CAGR | Sharpe | Max DD |
|---|---:|---:|---:|---:|
| baseline (fixed 2R, 2×ATR, regime on) | 544 | 5.5% | 0.01 | −35.8% |
| long_hold (ATR trail, 60 sessions) | 260 | **11.5%** | **0.36** | −25.7% |
| wide_3r (3×ATR, 3R, 40 sessions) | 229 | 4.6% | −0.10 | −20.2% |
| liquid_25cr | 520 | 5.3% | −0.01 | −25.6% |
| momentum_top50 | 490 | 4.3% | −0.09 | −22.3% |
| combo_trail (long hold + liquidity + momentum filter) | 261 | **13.0%** | **0.45** | −26.9% |
| combo_wide | 205 | 9.6% | 0.30 | −19.8% |
| Nifty 50 buy and hold | | 12.9% | 0.40 | −38.4% |

**Verdict: no variant qualified.** The rule chose `combo_trail`, the best post-tax CAGR among the variants whose Sharpe beat the baseline's. On validation it made −17.8%, against the baseline's −10.1% and Nifty's −5.2%.

*Correction:* the first run used a buggy membership mask that left out current index members, so the momentum ranks were wrong. The mask is fixed and tested, and the experiment was re-run exactly as pre-registered. That changed the pick from `long_hold` to `combo_trail`, but the verdict is the same.

## ML layer (Phase 5)

The plan was pre-registered in `ml.walk_forward` and `ml.decision_rule` and committed (5805d8d) before any model was trained.

- **Examples:** 36,951 scanner signals; 22.4% hit the 2R target before the stop.
- **Label:** triple barrier, using the ATR stop, a 2R target and 20 sessions. Signals whose label window runs past the data are dropped.
- **Features (42):** everything known at the signal close (`models/features.py`). Anything decided on the entry day is excluded. `tests/test_features.py` cuts every input at a date and proves earlier features don't change.
- **Validation:**
  - walk-forward with an expanding window and yearly test folds 2022–2026Q1;
  - a 40-session purge and embargo between training and test;
  - hyperparameters tuned only on the training part, with time-ordered inner folds;
  - probabilities calibrated on the last 20% of each training window;
  - LightGBM compared with logistic regression through the identical pipeline;
  - LightGBM quantile regressions for the maximum favourable and adverse excursions, in ATR.
- **Out-of-sample AUC:** LightGBM 0.481, logistic 0.494 (pooled). By fold, LightGBM ranged 0.48–0.61. **Neither model has usable skill.**
- **SHAP:** the top drivers are market-wide (breadth, VIX, Nifty's trend). The model mostly guesses *when* setups work, not *which* stocks.
- **Out-of-sample portfolios, 2022-01-01 to 2026-03-31, post-tax:**
  - rules-only: -5.5% CAGR (Sharpe -0.75);
  - rules + ML: 1.1% (Sharpe -1.40);
  - momentum: 7.8% (Sharpe 0.17).
- **Verdict (pre-registered rule): ML does not beat rules-only after costs.** All three conditions failed: AUC vs logistic, calibration, and the portfolio.
- **Holdout (2026-04 onward), evaluated once:** AUC 0.490. Nifty stayed below its 200-day average for the whole period, so the regime filter blocked every swing trade in both swing portfolios. Momentum made 29.4% annualised.
- **Registry:** the final model is registered as `v1_20260930` with status `candidate`, not champion, because of the verdict. `train` refuses to run again once the holdout has been used, unless `--force-holdout` is given.

## Pre-registered momentum experiment `momentum_drawdown_v1`

The variants and rule are in `config.yaml` under `experiments` and were committed (c0b2679) before the run. Figures are post-tax.

| Variant | 2020–24 CAGR | Sharpe | Max DD | 2025-01..2026-03 CAGR | Max DD |
|---|---:|---:|---:|---:|---:|
| plain momentum | 32.6% | 1.05 | −32.7% | −20.4% | −26.5% |
| regime_half: hold 12, not 25, when Nifty is below its SMA200 | 31.5% | **1.13** | **−23.2%** | −10.7% | −15.2% |
| regime_cash: hold nothing when Nifty is below its SMA200 | 25.3% | 0.92 | −33.0% | not selected | |
| abs_momentum: only buy stocks with a positive 12-month return | 31.9% | 1.02 | −32.7% | not selected | |
| lowvol_blend: 30% low-volatility z-score | 29.9% | 1.06 | −30.3% | not selected | |
| combo: regime_half + abs_momentum | 31.5% | 1.13 | −23.2% | **−10.7%** | **−15.2%** |

**Verdict: accepted.** The rule chose `combo`, which on validation had a better Sharpe and a smaller drawdown than plain momentum. Its trades were identical to `regime_half`, because the absolute-momentum filter never changed a trade (top-ranked stocks already have positive returns). So the accepted change is **half-invested when Nifty is below its 200-day average**.

**Holdout (2026-04 onward, evaluated once):** the variant made +13.9% annualised against plain momentum's +29.4%, with a max drawdown of −3.4% against −5.5%. Nifty was below its SMA200 for the whole period while momentum stocks rallied, so the protection cost return. It trades lower drawdowns for lower returns in that kind of market. It is not the default; that choice is for Phase 6.

## Daily pipeline (Phase 6)

**What the report contains.** The design follows the evidence from Phases 3–5:

- **Momentum is the core portfolio.** It uses the live variant in `momentum.live`, which holds 12 names instead of 25 while Nifty is below its 200-day average.
- **Swing setups are an unproven watchlist.** They are shown without probabilities, because no model was accepted. Each setup shows its historical hit rate and net R.

`python -m swing.main daily` (or `POST /swing/daily`) runs these steps:

1. **Skip non-trading days.** It exits on NSE holidays and weekends unless `--force` is given.
2. **Update the data.** If NSE has not published the day's files, or a core step fails, it retries `pipeline.source_retries` times, `source_retry_wait_minutes` apart. After that it continues with warnings and sends a failure notification.
3. **Quality and scan:** reads the latest quality report, then scans the latest session.
4. **Market regime:** Nifty against its 50- and 200-day averages, its 20-day return and India VIX. It also states which rules apply today.
5. **Momentum:** today's target list.
   - After the **last session of a month**, the report carries the rebalance **orders for the next open**. Sells are holdings below rank 50, out of the index, or beyond the risk-off count; buys fill the free slots at `account_capital × momentum_capital_frac ÷ 25` each.
   - On other days it shows a preview.
6. **Your positions** (`storage/positions.csv`, or `PUT /swing/positions`). It flags stops breached, targets hit, the time stop, results announced within 5 sessions, an F&O ban, and upcoming demerger, arrangement or rights ex-dates.
7. **Swing watchlist:** entry reference, stop, target, risk %, reward %, R:R, suggested quantity at 1% risk with the 20% cap, RS rank, sector, notes, the setup's history and a TradingView link. Each item is logged to the prediction store for Phase 7.
8. **Outputs:** in `storage/reports/daily/<date>/`, the files `report.html` (mobile-friendly), `watchlist.csv`, `momentum_orders.csv`, `momentum_ranks.csv`, `positions_status.csv` and `report.json`. It also writes `daily_latest.html` and optional Telegram or email notifications.

**Measured run time: 70 s**, including the data update.

**Notifications** (`notifications` in config; both off by default). Secrets come from environment variables only: `SWING_TELEGRAM_TOKEN` and `SWING_TELEGRAM_CHAT_ID`, or `SWING_SMTP_HOST`, `SWING_SMTP_USER`, `SWING_SMTP_PASSWORD` and `SWING_EMAIL_TO`.

**Scheduling** (`swing/scripts/`). Run at 18:30 IST on weekdays; the pipeline skips NSE holidays itself.

- **Mac/Linux cron:** add `CRON_TZ=Asia/Kolkata` and `30 18 * * 1-5 /path/to/Stock_Screener/swing/scripts/run_daily.sh`. macOS cron ignores `CRON_TZ`, so there use your local time for 18:30 IST.
- **Windows Task Scheduler:** `schtasks /Create /TN SwingDaily /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 18:30 /TR "powershell -ExecutionPolicy Bypass -File C:\path\to\swing\scripts\run_daily.ps1"`.
- **Cloud VM:** copy `swing-daily.service` and `swing-daily.timer` into `/etc/systemd/system/`, then run `systemctl enable --now swing-daily.timer`. The timer uses `OnCalendar=Mon..Fri 18:30 Asia/Kolkata`.
- **Logs** go to `storage/logs/daily_<date>.log`.

## Single-stock analysis (Phase 6b)

`python -m swing.main analyze TATAMOTORS` (or `GET /swing/analyze/{symbol}`, or the search box on the Swing page):

- **Symbol lookup.** `.NS` is optional. Old symbols resolve through NSE's renames, so TATAMOTORS becomes TMPV. A misspelt symbol gets close matches: RELAINCE suggests RELIANCE.
- **Any NSE stock.** A stock outside the tracked universe is built on the fly from the stored bhavcopy, with a warning.
- **Uses only data up to the analysis date.** It shows the price, the trend filter with the reason for each rule, the active setups (entry, stop, target, risk, reward, R:R, quantity), days to results, F&O ban status, momentum rank, the stock's own backtest history per setup, and a TradingView link.
- **No active setup:** the report says so and shows what would trigger each setup, clearly labelled "if it triggers".
- **Probabilities:** none are shown while no model is accepted, and the report says so. With a champion, each setup shows p with the model version, training cutoff and top SHAP drivers.
- **Warnings:** stocks outside the Nifty 500, below the turnover floor, with short history, or with an unadjusted demerger in the past year.
- **Logging:** every analysis with an active setup is logged to the prediction store.

## Tracking, drift, retraining and paper trading (Phase 7)

Every daily run, after the report is built:

1. **Outcomes.** Logged predictions (daily and analyze) are resolved with the backtest's rule: entry at the next open, and target before stop within the horizon (stop first on a same-bar tie). A prediction stays open until its window completes.
2. **Paper trading.** From `tracking.paper.start_date` (2026-09-30), two books are replayed with the backtest engines on point-in-time data: the live momentum variant, and the swing watchlist traded under the headline rules. No orders are placed.
3. **Dashboard and drift** (`python -m swing.main tracking`, `GET /swing/tracking`):
   - the live hit rate against the expected one (the model's p where logged, otherwise the setup's backtest hit rate);
   - rolling expectancy, cumulative R and max drawdown, per setup against the backtest;
   - paper books against backtest expectations.

   There are two alerts, both sent as warnings and as a `drift` notification:
   - **Performance:** at least 30 closed predictions, and the hit rate more than 10 points below expected.
   - **Features:** a signal-level feature's PSI against the pre-holdout signals is above 0.25, over the last 60 sessions. Market-wide features are excluded because a 60-session window of a slow-moving index statistic always shows high PSI.
4. **Retraining** (`tracking.retrain`):
   - **When:** weekly, on the first run of each ISO week, or early on a drift alert, at most every 3 days.
   - **Challenger:** trained on labelled signals ending a purge gap before the last 6 months.
   - **Comparison:** challenger and incumbent are compared on log loss over those 6 months. The incumbent is the champion if it was also trained before that window; otherwise it is a constant base-rate predictor, so any model must add information before it is ever deployed.
   - **Outcome:** a winning challenger is promoted automatically, and a losing one is kept as `challenger_rejected`. Every run is logged in `model_events`.
   - **First run (2026-09-30):** challenger log loss 0.536 against 0.523 for the base rate (AUC 0.50), so it was rejected. This is consistent with Phase 5.
5. **Scoring.** When a champion exists, watchlist rows and analyze setups show p(target before stop), EV, the model version and training cutoff, and the top SHAP drivers. Stocks outside the index are never scored.

Manual controls:

| Action | CLI | API |
|---|---|---|
| Retrain now | `python -m swing.main train --retrain` | `POST /swing/train?mode=retrain` |
| Promote a version | `python -m swing.main models --promote v3_20261005` | `POST /swing/models/{v}/promote` |
| Roll back to a previously deployed version | `python -m swing.main models --rollback v1_...` | `POST /swing/models/{v}/rollback` |
| Paper results | `python -m swing.main paper` | `GET /swing/paper` |

The daily run takes about 90 s, or about 4.5 min on a retrain day.

## Storage layout (git-ignored)

```
swing/storage/
  parquet/ohlcv/<SYMBOL>.parquet        (URL-encoded: M&M -> M%26M)
  parquet/indices/<NAME>.parquet
  parquet/bhavcopy/<YEAR>.parquet
  parquet/nse_index_daily/<YEAR>.parquet
  db.sqlite      universe_membership, symbols, symbol_changes, corporate_actions, data_quality_issues,
                 update_log, results_calendar, fno_ban, fii_dii, nse_holidays, bhavcopy_days, jobs, ...
  raw/           cached NSE downloads
  reports/       quality_<run>.md, quality_latest.md
  logs/swing.log
```
