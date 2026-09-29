# Swing module: NSE swing-trading research and signals

> **Educational research tool, not investment advice.** The module only generates signals. It never places orders.

This module lives inside Stock Screener. All of its code is in `swing/` and its data is in the git-ignored `swing/storage/`. The screener's own fetcher and cache are never touched.

| Phase | Status |
|---|---|
| 1. Data layer | built |
| 2. Indicators and setup scanner | not started |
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
| Stock OHLCV | yfinance (`auto_adjust=False, actions=True`). `Close` is split- and bonus-adjusted. `Adj Close` also adjusts dividends, so it is ignored. |
| Indices | yfinance for Nifty 50, Nifty 500, VIX, Bank, IT and Pharma. NSE's daily `ind_close_all` file for the other sector indices, because Yahoo returns about one bar a month for them. The two sources are cross-checked in the quality report. |
| Delivery %, validation, delisted stocks | NSE bhavcopy in all three formats (full, UDiFF, legacy), detected from the columns |
| Reference data | NSE constituent lists, symbol changes, holidays, board meetings (results dates, with the real announcement timestamp), split/bonus announcements, F&O ban, FII/DII |

### Price convention

Each stock file has these columns: `date, open, high, low, close, volume` (adjusted), `raw_open … raw_volume` (as traded), `adj_factor`, `split_ratio` and `source`. The relationships are:

- `close = raw_close × adj_factor`
- `volume = raw_volume / adj_factor`, so turnover is identical in both.

Prices are adjusted for splits and bonuses only, not dividends. Rupee thresholds for a past date, such as the ₹50 price floor, use the raw prices.

### Corporate actions

NSE's bhavcopy `PREV_CLOSE` is **not** adjusted on ex-dates. This was verified in all three formats, for example RELIANCE's bonus on 2024-10-28 and TATASTEEL's split on 2022-07-28. So:

- **Yahoo histories** are adjusted from Yahoo's split column.
- **Bhavcopy-built histories** (delisted stocks) are adjusted from NSE's split/bonus announcements. Bonuses of preference shares (NCRPS) are excluded.
- **Overnight gaps** that look like a split are only flagged in the quality report. They are never applied automatically.

Demergers, such as Tata Motors on 2025-10-14, are neither splits nor bonuses. They appear as `large_move` warnings, and Phase 3 must handle them.

### Incremental updates

- Each run fetches from the last stored date, re-fetching that day as an overlap. If the overlap bar moved by more than 0.5%, or a new split appears, the symbol's full history is re-downloaded.
- Before 16:30 IST, the latest session is the previous one.
- Yahoo sometimes publishes the day's bar late. The summary lists `behind_latest`, and the next run picks those bars up.
- A failing step is logged and the run continues. Failures are listed in the summary and in `update_log`.
- A bhavcopy 404 more than 3 days old is recorded as a holiday and never requested again.
- Raw downloads are cached in `storage/raw/`.
- `--bhavcopy-full` backfills every bhavcopy, all-indices and F&O-ban day since `history.start_date`. That is about 1,900 sessions × 3 files at 0.5 s per request. Run it once; normal runs fetch only the last 30 sessions.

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
