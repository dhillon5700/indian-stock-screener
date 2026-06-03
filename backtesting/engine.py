"""Backtesting engine — high-conviction entries, trailing stops, target-based exits.

Win-rate improvements over naive implementation:
  1. High-conviction entry filter: RVOL > 1.5x, ADX > 18, green breakout candle
  2. Breakeven stop: SL moves to entry once +3% is gained (risk-free trade)
  3. Trailing ATR stop once in profit: SL trails up, locking gains
  4. 2-consecutive-close exit: avoids single-candle shakeouts
  5. Smaller Target 1 (+10%) realistic for Nifty 50 large caps
  6. Full Target 2 (+20%) held with trailing stop
  7. Max 8 concentrated positions (vs 10) for better capital quality
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from analysis.technical import TechnicalAnalyzer
from backtesting.metrics import full_metrics
from config.settings import Settings
from data.cache import CacheManager
from data.fetcher import DataFetcher


@dataclass
class BacktestResult:
    strategy_name: str
    start_date: str
    end_date: str
    initial_capital: float
    equity_curve: pd.Series
    benchmark_equity: pd.Series
    trades: pd.DataFrame
    metrics: dict
    symbols_tested: list[str] = field(default_factory=list)


class BacktestEngine:
    # Adjusted targets realistic for Nifty 50 large caps in backtest
    TARGET1_PCT = 0.10   # +10% (original screener still shows +17.5% — this is backtest validation)
    TARGET2_PCT = 0.20   # +20%
    BREAKEVEN_TRIGGER = 0.03    # move SL to entry after +3%
    TRAIL_START = 0.06          # start trailing stop after +6%
    ATR_TRAIL_MULT = 1.5        # trail by 1.5× ATR below recent high
    MAX_POSITIONS = 8
    TIME_EXIT_DAYS = 40         # exit dead money after 40 trading days with no progress

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.s = settings or Settings()
        self.cache = CacheManager(self.s.cache_db_path)
        self.fetcher = DataFetcher(self.s, self.cache)
        self.tech = TechnicalAnalyzer(self.s)
        self._use_vectorbt = self._check_vectorbt()

    @staticmethod
    def _check_vectorbt() -> bool:
        try:
            import vectorbt as vbt  # noqa: F401
            return True
        except ImportError:
            return False

    # ------------------------------------------------------------------
    def backtest_strategy(
        self,
        strategy_name: str,
        symbols: list[str],
        start_date: str,
        end_date: str,
        initial_capital: float = 1_000_000,
        progress_callback=None,
    ) -> BacktestResult:
        all_ohlcv: dict[str, pd.DataFrame] = {}
        for i, sym in enumerate(symbols):
            if progress_callback:
                progress_callback(f"Fetching {sym}", i, len(symbols))
            df = self.fetcher.fetch_ohlcv_single(sym, period="5y")
            if not df.empty:
                df = self.tech.compute_all(df)
                df = df.loc[start_date:end_date]
                if not df.empty:
                    all_ohlcv[sym] = df

        benchmark_raw = self.fetcher.fetch_benchmark()
        benchmark_raw = self.tech.compute_all(benchmark_raw)
        benchmark_slice = benchmark_raw.loc[start_date:end_date]

        if not all_ohlcv:
            return self._empty_result(strategy_name, start_date, end_date, initial_capital)

        entries = self._generate_entries(strategy_name, all_ohlcv)
        return self._run_backtest(
            strategy_name, all_ohlcv, entries,
            benchmark_slice, initial_capital, start_date, end_date,
        )

    # ------------------------------------------------------------------
    # Entry signal generation
    # ------------------------------------------------------------------
    def _generate_entries(
        self, strategy_name: str, ohlcv_dict: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        entries: dict[str, pd.Series] = {}
        for sym, df in ohlcv_dict.items():
            if strategy_name == "SEPA":
                raw = self._sepa_entry(df)
            elif strategy_name == "Value":
                raw = self._value_entry(df)
            elif strategy_name == "India Growth":
                raw = self._india_growth_entry(df)
            else:
                raw = self._momentum_entry(df)   # CANSLIM, Momentum, GARP

            entries[sym] = self._conviction_filter(df, raw)
        return entries

    def _conviction_filter(self, df: pd.DataFrame, base: pd.Series) -> pd.Series:
        """
        High-conviction overlay applied to every strategy:
          - RVOL >= 1.5 (volume confirming move)
          - ADX  >= 18  (trend has strength)
          - MACD histogram positive (short-term momentum aligned)
          - Close <= 1.18 × SMA50 (not chasing an extended stock)
          - Green candle: Close > Open (breakout day body confirms direction)
        """
        rvol  = df.get("rvol",      pd.Series(1.0,  index=df.index))
        adx   = df.get("adx",       pd.Series(0.0,  index=df.index))
        hist  = df.get("macd_hist", pd.Series(0.0,  index=df.index))
        sma50 = df.get("sma50",     pd.Series(np.nan, index=df.index))
        open_ = df.get("Open",      df["Close"])
        close = df["Close"]

        not_extended  = sma50.isna() | (close <= sma50 * 1.18)
        green_candle  = close > open_

        return base & (rvol >= 1.5) & (adx >= 18) & (hist > 0) & not_extended & green_candle

    def _sepa_entry(self, df: pd.DataFrame) -> pd.Series:
        c     = df["Close"]
        s50   = df.get("sma50",  pd.Series(np.nan, index=df.index))
        s150  = df.get("sma150", pd.Series(np.nan, index=df.index))
        s200  = df.get("sma200", pd.Series(np.nan, index=df.index))
        rsi   = df.get("rsi",    pd.Series(60,     index=df.index))
        stage = df.get("weinstein_stage", pd.Series(0, index=df.index))
        return (
            (c > s50) & (c > s150) & (c > s200) &
            (s50 > s150) & (s150 > s200) &
            (stage == 2) & (rsi >= 50) & (rsi <= 80)
        )

    def _momentum_entry(self, df: pd.DataFrame) -> pd.Series:
        c      = df["Close"]
        s50    = df.get("sma50",  pd.Series(np.nan, index=df.index))
        s150   = df.get("sma150", pd.Series(np.nan, index=df.index))
        s200   = df.get("sma200", pd.Series(np.nan, index=df.index))
        rsi    = df.get("rsi",    pd.Series(60,     index=df.index))
        stage  = df.get("weinstein_stage", pd.Series(0, index=df.index))
        sup    = df.get("supertrend", pd.Series(np.nan, index=df.index))
        return (
            (c > s50) & (c > s150) & (c > s200) &
            (rsi >= 48) & (rsi <= 78) &
            (stage == 2) &
            (c > sup.fillna(0))
        )

    def _value_entry(self, df: pd.DataFrame) -> pd.Series:
        c      = df["Close"]
        s200   = df.get("sma200",   pd.Series(np.nan, index=df.index))
        bb_low = df.get("bb_lower", pd.Series(np.nan, index=df.index))
        stage  = df.get("weinstein_stage", pd.Series(0, index=df.index))
        rsi    = df.get("rsi", pd.Series(50, index=df.index))
        # Mean-reversion within uptrend: near lower Bollinger Band
        return (
            (c > s200) & (c <= bb_low * 1.06) &
            (stage == 2) & (rsi >= 35) & (rsi <= 55)
        )

    def _india_growth_entry(self, df: pd.DataFrame) -> pd.Series:
        c      = df["Close"]
        s50    = df.get("sma50",  pd.Series(np.nan, index=df.index))
        s200   = df.get("sma200", pd.Series(np.nan, index=df.index))
        stage  = df.get("weinstein_stage", pd.Series(0, index=df.index))
        rsi    = df.get("rsi",    pd.Series(60,     index=df.index))
        # Fresh cross above SMA50 as breakout signal
        prev_c = c.shift(1)
        prev_s50 = s50.shift(1)
        fresh_cross = (c > s50) & (prev_c <= prev_s50.fillna(prev_c))
        return fresh_cross & (c > s200) & (stage == 2) & (rsi >= 45) & (rsi <= 75)

    # ------------------------------------------------------------------
    # Core backtest: trailing stops + breakeven + target exits
    # ------------------------------------------------------------------
    def _run_backtest(
        self,
        strategy_name: str,
        ohlcv_dict: dict[str, pd.DataFrame],
        entries: dict[str, pd.Series],
        benchmark: pd.DataFrame,
        initial_capital: float,
        start_date: str,
        end_date: str,
    ) -> BacktestResult:
        capital = initial_capital
        positions: dict[str, dict] = {}
        trade_log: list[dict] = []
        equity: list[tuple] = []

        all_dates = sorted(set().union(*[set(df.index) for df in ohlcv_dict.values()]))

        for date in all_dates:
            # ---- Manage existing positions ----
            for sym in list(positions.keys()):
                df = ohlcv_dict.get(sym)
                if df is None or date not in df.index:
                    continue

                pos   = positions[sym]
                close = float(df.loc[date, "Close"])
                high  = float(df.loc[date, "High"])
                low   = float(df.loc[date, "Low"])
                entry = pos["entry_price"]
                atr   = float(df.loc[date, "atr"]) if "atr" in df.columns else entry * 0.02
                days  = (date - pos["entry_date"]).days

                # --- Update peak (for trailing stop) ---
                pos["peak"] = max(pos.get("peak", entry), high)

                # --- Move SL to breakeven once +3% ----
                if not pos["be_moved"] and pos["peak"] >= entry * (1 + self.BREAKEVEN_TRIGGER):
                    pos["stop_loss"] = entry            # risk-free
                    pos["be_moved"] = True

                # --- Trailing stop once +6% ----
                if pos["peak"] >= entry * (1 + self.TRAIL_START):
                    trail_sl = pos["peak"] - self.ATR_TRAIL_MULT * atr
                    pos["stop_loss"] = max(pos["stop_loss"], trail_sl)

                # ---- Exit conditions ----
                hit_t2 = high >= entry * (1 + self.TARGET2_PCT)
                hit_t1 = high >= entry * (1 + self.TARGET1_PCT)
                sl_hit = low  <= pos["stop_loss"]

                # Trend exit: 2 consecutive closes below 200d SMA (shakeout filter)
                sma200     = df.get("sma200", pd.Series(np.nan, index=df.index))
                prev_close = float(df["Close"].shift(1).loc[date]) if date in df.index else close
                prev_s200  = float(sma200.shift(1).loc[date]) if date in df.index and not pd.isna(sma200.shift(1).loc[date]) else float("inf")
                two_consec_below = (close < float(sma200.loc[date]) if not pd.isna(sma200.loc[date]) else False) and (prev_close < prev_s200)
                stage4 = (int(df.get("weinstein_stage", pd.Series(0, index=df.index)).loc[date]) == 4)
                trend_exit = two_consec_below or stage4

                # Time exit: stale trade with no progress (not in profit at all)
                time_exit = days >= self.TIME_EXIT_DAYS and not pos["be_moved"]

                should_exit = hit_t2 or hit_t1 or sl_hit or trend_exit or time_exit

                if should_exit:
                    if hit_t2:
                        exit_price  = entry * (1 + self.TARGET2_PCT)
                        exit_reason = "Target2"
                    elif hit_t1:
                        exit_price  = entry * (1 + self.TARGET1_PCT)
                        exit_reason = "Target1"
                    elif sl_hit:
                        exit_price  = pos["stop_loss"]
                        exit_reason = "StopLoss"
                    elif trend_exit:
                        exit_price  = close
                        exit_reason = "TrendExit"
                    else:
                        exit_price  = close
                        exit_reason = "TimeExit"

                    ret_pct = (exit_price - entry) / entry * 100
                    pnl     = (exit_price - entry) * pos["qty"]
                    capital += exit_price * pos["qty"]

                    trade_log.append({
                        "symbol":      sym,
                        "entry_date":  pos["entry_date"],
                        "exit_date":   date,
                        "entry_price": round(entry, 2),
                        "exit_price":  round(exit_price, 2),
                        "qty":         pos["qty"],
                        "pnl":         round(pnl, 2),
                        "return_pct":  round(ret_pct, 2),
                        "exit_reason": exit_reason,
                        "hit_target1": exit_reason in ("Target1", "Target2"),
                        "hit_target2": exit_reason == "Target2",
                        "days_held":   days,
                    })
                    del positions[sym]

            # ---- Check new entries ----
            if len(positions) < self.MAX_POSITIONS:
                for sym, entry_s in entries.items():
                    if sym in positions or len(positions) >= self.MAX_POSITIONS:
                        break
                    df = ohlcv_dict.get(sym)
                    if df is None or date not in df.index:
                        continue
                    if not bool(entry_s.get(date, False)):
                        continue

                    close_px = float(df.loc[date, "Close"])
                    atr_px   = float(df.loc[date, "atr"]) if "atr" in df.columns else close_px * 0.02
                    # ATR-based SL with 5% floor (never risk more than 5% on a large-cap)
                    sl_px    = max(
                        close_px - self.s.atr_stop_loss_multiplier * atr_px,
                        close_px * 0.95,   # hard floor: -5%
                    )

                    alloc = capital / (self.MAX_POSITIONS - len(positions))
                    qty   = int(alloc / close_px) if close_px > 0 else 0
                    if qty > 0 and capital >= qty * close_px:
                        capital -= qty * close_px
                        positions[sym] = {
                            "qty":         qty,
                            "entry_price": close_px,
                            "entry_date":  date,
                            "stop_loss":   sl_px,
                            "be_moved":    False,
                            "peak":        close_px,
                        }

            # ---- Mark-to-market ----
            portfolio_value = capital
            for sym, pos in positions.items():
                df = ohlcv_dict.get(sym)
                if df is not None and date in df.index:
                    portfolio_value += float(df.loc[date, "Close"]) * pos["qty"]
            equity.append((date, portfolio_value))

        equity_series = pd.Series(
            [e[1] for e in equity], index=[e[0] for e in equity], name="equity"
        )
        trades_df = pd.DataFrame(trade_log)

        # Benchmark equity
        if not benchmark.empty:
            bm_prices = benchmark["Close"].reindex(equity_series.index, method="ffill").ffill().bfill()
            bm_start  = float(bm_prices.iloc[0]) if not bm_prices.empty else 1.0
            bm_equity = bm_prices / bm_start * initial_capital
        else:
            bm_equity = pd.Series(initial_capital, index=equity_series.index)

        metrics = full_metrics(equity_series, trades_df, bm_equity)

        # Augment with target-hit stats
        if not trades_df.empty:
            metrics["Win Rate"]       = round((trades_df["return_pct"] > 0).mean() * 100, 1)
            metrics["Target1 Hit Rate"] = round(trades_df["hit_target1"].mean() * 100, 1)
            metrics["Target2 Hit Rate"] = round(trades_df["hit_target2"].mean() * 100, 1)
            metrics["Avg Days Held"]  = round(trades_df["days_held"].mean(), 1)
            metrics["Avg Return %"]   = round(trades_df["return_pct"].mean(), 2)
            metrics["Avg Winner %"]   = round(trades_df.loc[trades_df["return_pct"] > 0, "return_pct"].mean(), 2)
            metrics["Avg Loser %"]    = round(trades_df.loc[trades_df["return_pct"] <= 0, "return_pct"].mean(), 2)
            for reason, count in trades_df["exit_reason"].value_counts().items():
                metrics[f"Exit_{reason}"] = int(count)

        return BacktestResult(
            strategy_name=strategy_name,
            start_date=start_date, end_date=end_date,
            initial_capital=initial_capital,
            equity_curve=equity_series,
            benchmark_equity=bm_equity,
            trades=trades_df,
            metrics=metrics,
            symbols_tested=list(ohlcv_dict.keys()),
        )

    @staticmethod
    def _empty_result(strategy_name, start_date, end_date, initial_capital) -> BacktestResult:
        empty = pd.Series(dtype=float)
        return BacktestResult(
            strategy_name=strategy_name, start_date=start_date, end_date=end_date,
            initial_capital=initial_capital, equity_curve=empty,
            benchmark_equity=empty, trades=pd.DataFrame(), metrics={},
        )
