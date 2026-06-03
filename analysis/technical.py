"""All technical indicators computed purely with numpy/pandas."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config.settings import Settings


class TechnicalAnalyzer:
    def __init__(self, settings: Settings) -> None:
        self.s = settings

    # ------------------------------------------------------------------
    def compute_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """Append all indicator columns to a copy of the OHLCV DataFrame."""
        if df.empty or len(df) < 30:
            return df
        df = df.copy()
        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        vol = df["Volume"]

        df["sma50"] = self.sma(close, self.s.sma_short)
        df["sma150"] = self.sma(close, self.s.sma_mid)
        df["sma200"] = self.sma(close, self.s.sma_long)
        df["ema21"] = self.ema(close, self.s.ema_fast)
        df["ema55"] = self.ema(close, self.s.ema_slow)

        macd, signal, hist = self.compute_macd(close)
        df["macd"] = macd
        df["macd_signal"] = signal
        df["macd_hist"] = hist

        df["rsi"] = self.compute_rsi(close, self.s.rsi_period)

        bb_u, bb_m, bb_l = self.compute_bollinger_bands(close, self.s.bb_period, self.s.bb_std)
        df["bb_upper"] = bb_u
        df["bb_mid"] = bb_m
        df["bb_lower"] = bb_l

        df["atr"] = self.compute_atr(df, self.s.atr_period)

        adx, plus_di, minus_di = self.compute_adx(df, self.s.adx_period)
        df["adx"] = adx
        df["plus_di"] = plus_di
        df["minus_di"] = minus_di

        stoch_k, stoch_d = self.compute_stochastic(df, self.s.stoch_k, self.s.stoch_d)
        df["stoch_k"] = stoch_k
        df["stoch_d"] = stoch_d

        df["supertrend"] = self.compute_supertrend(df, self.s.supertrend_period, self.s.supertrend_multiplier)
        df["obv"] = self.compute_obv(df)
        df["rvol"] = self.compute_rvol(vol, self.s.rvol_period)
        df["weinstein_stage"] = self.compute_stage(df)

        return df

    # ------------------------------------------------------------------
    # Moving Averages
    # ------------------------------------------------------------------
    @staticmethod
    def sma(series: pd.Series, period: int) -> pd.Series:
        return series.rolling(period, min_periods=period).mean()

    @staticmethod
    def ema(series: pd.Series, period: int) -> pd.Series:
        return series.ewm(span=period, adjust=False).mean()

    # ------------------------------------------------------------------
    # MACD
    # ------------------------------------------------------------------
    def compute_macd(
        self, close: pd.Series
    ) -> tuple[pd.Series, pd.Series, pd.Series]:
        fast = self.ema(close, self.s.macd_fast)
        slow = self.ema(close, self.s.macd_slow)
        macd = fast - slow
        signal = self.ema(macd, self.s.macd_signal)
        hist = macd - signal
        return macd, signal, hist

    # ------------------------------------------------------------------
    # RSI (Wilder's smoothed)
    # ------------------------------------------------------------------
    @staticmethod
    def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    # ------------------------------------------------------------------
    # Bollinger Bands
    # ------------------------------------------------------------------
    @staticmethod
    def compute_bollinger_bands(
        close: pd.Series, period: int = 20, std_dev: float = 2.0
    ) -> tuple[pd.Series, pd.Series, pd.Series]:
        mid = close.rolling(period).mean()
        std = close.rolling(period).std()
        return mid + std_dev * std, mid, mid - std_dev * std

    # ------------------------------------------------------------------
    # ATR
    # ------------------------------------------------------------------
    @staticmethod
    def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        high, low, close = df["High"], df["Low"], df["Close"]
        prev_close = close.shift(1)
        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
        ).max(axis=1)
        return tr.ewm(alpha=1 / period, adjust=False).mean()

    # ------------------------------------------------------------------
    # ADX
    # ------------------------------------------------------------------
    @staticmethod
    def compute_adx(
        df: pd.DataFrame, period: int = 14
    ) -> tuple[pd.Series, pd.Series, pd.Series]:
        high, low, close = df["High"], df["Low"], df["Close"]
        prev_high = high.shift(1)
        prev_low = low.shift(1)
        prev_close = close.shift(1)

        up_move = high - prev_high
        down_move = prev_low - low

        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
        ).max(axis=1)

        atr_s = pd.Series(tr).ewm(alpha=1 / period, adjust=False).mean()
        plus_dm_s = pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean()
        minus_dm_s = pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean()

        plus_di = 100 * plus_dm_s / atr_s.replace(0, np.nan)
        minus_di = 100 * minus_dm_s / atr_s.replace(0, np.nan)
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
        adx = dx.ewm(alpha=1 / period, adjust=False).mean()
        return adx, plus_di, minus_di

    # ------------------------------------------------------------------
    # Stochastic
    # ------------------------------------------------------------------
    @staticmethod
    def compute_stochastic(
        df: pd.DataFrame, k_period: int = 14, d_period: int = 3
    ) -> tuple[pd.Series, pd.Series]:
        low_min = df["Low"].rolling(k_period).min()
        high_max = df["High"].rolling(k_period).max()
        pct_k = 100 * (df["Close"] - low_min) / (high_max - low_min).replace(0, np.nan)
        pct_d = pct_k.rolling(d_period).mean()
        return pct_k, pct_d

    # ------------------------------------------------------------------
    # Supertrend
    # ------------------------------------------------------------------
    @staticmethod
    def compute_supertrend(
        df: pd.DataFrame, period: int = 10, multiplier: float = 3.0
    ) -> pd.Series:
        high, low, close = df["High"].values, df["Low"].values, df["Close"].values
        n = len(close)

        # ATR via EMA
        tr = np.zeros(n)
        for i in range(1, n):
            hl = high[i] - low[i]
            hc = abs(high[i] - close[i - 1])
            lc = abs(low[i] - close[i - 1])
            tr[i] = max(hl, hc, lc)
        alpha = 1.0 / period
        atr = np.zeros(n)
        atr[period - 1] = tr[:period].mean()
        for i in range(period, n):
            atr[i] = alpha * tr[i] + (1 - alpha) * atr[i - 1]

        hl2 = (high + low) / 2.0
        raw_upper = hl2 + multiplier * atr
        raw_lower = hl2 - multiplier * atr

        upper = np.copy(raw_upper)
        lower = np.copy(raw_lower)
        supertrend = np.zeros(n)
        direction = np.ones(n)   # 1 = bullish, -1 = bearish

        for i in range(1, n):
            # Adjust upper band
            if raw_upper[i] < upper[i - 1] or close[i - 1] > upper[i - 1]:
                upper[i] = raw_upper[i]
            else:
                upper[i] = upper[i - 1]
            # Adjust lower band
            if raw_lower[i] > lower[i - 1] or close[i - 1] < lower[i - 1]:
                lower[i] = raw_lower[i]
            else:
                lower[i] = lower[i - 1]
            # Direction
            if close[i] > upper[i - 1]:
                direction[i] = 1
            elif close[i] < lower[i - 1]:
                direction[i] = -1
            else:
                direction[i] = direction[i - 1]

            supertrend[i] = lower[i] if direction[i] == 1 else upper[i]

        result = pd.Series(supertrend, index=df.index)
        result[result == 0] = np.nan
        return result

    # ------------------------------------------------------------------
    # OBV
    # ------------------------------------------------------------------
    @staticmethod
    def compute_obv(df: pd.DataFrame) -> pd.Series:
        close = df["Close"]
        vol = df["Volume"]
        direction = np.sign(close.diff().fillna(0))
        return (direction * vol).cumsum()

    # ------------------------------------------------------------------
    # Relative Volume
    # ------------------------------------------------------------------
    @staticmethod
    def compute_rvol(volume: pd.Series, period: int = 20) -> pd.Series:
        avg = volume.rolling(period).mean()
        return volume / avg.replace(0, np.nan)

    # ------------------------------------------------------------------
    # Relative Strength vs benchmark
    # ------------------------------------------------------------------
    @staticmethod
    def compute_relative_strength(
        stock_close: pd.Series, benchmark_close: pd.Series
    ) -> pd.Series:
        bench_aligned = benchmark_close.reindex(stock_close.index, method="ffill")
        return stock_close / bench_aligned.replace(0, np.nan)

    # ------------------------------------------------------------------
    # Weinstein Stage Classification (returns last stage: 1/2/3/4)
    # ------------------------------------------------------------------
    @staticmethod
    def compute_stage(df: pd.DataFrame) -> pd.Series:
        close = df["Close"]
        sma150 = close.rolling(150).mean()
        sma200 = close.rolling(200).mean()
        sma200_4w_ago = sma200.shift(20)

        stage = pd.Series(0, index=df.index, dtype=int)
        cond_stage2 = (close > sma150) & (sma150 > sma200) & (sma200 > sma200_4w_ago)
        cond_stage4 = (close < sma150) & (sma150 < sma200) & (sma200 < sma200_4w_ago)
        cond_stage1 = (close < sma150) & (sma200 > sma200_4w_ago)
        cond_stage3 = (close > sma150) & (sma200 < sma200_4w_ago)

        stage[cond_stage2] = 2
        stage[cond_stage4] = 4
        stage[cond_stage1] = 1
        stage[cond_stage3] = 3
        return stage

    # ------------------------------------------------------------------
    # Support / Resistance
    # ------------------------------------------------------------------
    @staticmethod
    def get_support_resistance(df: pd.DataFrame, window: int = 20) -> tuple[float, float]:
        if df.empty:
            return 0.0, 0.0
        recent = df.tail(window * 2)
        support = float(recent["Low"].min())
        resistance = float(recent["High"].max())
        return support, resistance

    # ------------------------------------------------------------------
    # 52-week position
    # ------------------------------------------------------------------
    @staticmethod
    def get_52w_position(df: pd.DataFrame) -> dict:
        if len(df) < 10:
            return {"pct_from_52w_high": 1.0, "pct_from_52w_low": 0.0}
        year = df.tail(252)
        high52 = float(year["High"].max())
        low52 = float(year["Low"].min())
        current = float(df["Close"].iloc[-1])
        pct_from_high = (high52 - current) / high52 if high52 else 1.0
        pct_from_low = (current - low52) / low52 if low52 else 0.0
        return {"pct_from_52w_high": pct_from_high, "pct_from_52w_low": pct_from_low,
                "high52": high52, "low52": low52}
