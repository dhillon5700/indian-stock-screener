# Swing module: NSE swing-trading research and signals

> **Educational research tool, not investment advice.** The module only generates signals. It never places orders.

This module lives inside Stock Screener. All of its code is in `swing/` and its data is in the git-ignored `swing/storage/`. The screener's own fetcher and cache are never touched.

| Phase | Status |
|---|---|
| 1. Data layer | built |
| 2. Indicators and setup scanner | built |
| 3. Rule-based backtest | not started |
| 4. Momentum benchmark | not started |
| 5. ML layer | not started |
| 6. Daily pipeline, single-stock analysis | not started |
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
