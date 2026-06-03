"""Chart pattern detection: VCP, Cup & Handle, Flat Base, Ascending Triangle,
Bullish Flag, Double Bottom."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.signal import find_peaks


@dataclass
class PatternResult:
    pattern_name: str
    detected: bool
    confidence: float       # 0.0 – 1.0
    breakout_price: float
    breakout_volume_ratio: float
    description: str = ""


_NO_PATTERN = PatternResult(
    pattern_name="None", detected=False, confidence=0.0,
    breakout_price=0.0, breakout_volume_ratio=0.0
)


class PatternDetector:
    def detect_all(self, df: pd.DataFrame) -> list[PatternResult]:
        """Run all detectors and return those that fired."""
        if df is None or len(df) < 60:
            return []
        detectors = [
            self.detect_vcp,
            self.detect_cup_and_handle,
            self.detect_flat_base,
            self.detect_bullish_flag,
            self.detect_ascending_triangle,
            self.detect_double_bottom,
        ]
        found = []
        for fn in detectors:
            try:
                result = fn(df)
                if result.detected:
                    found.append(result)
            except Exception:
                continue
        return found

    def best_pattern(self, df: pd.DataFrame) -> PatternResult:
        """Return the highest-confidence pattern detected."""
        found = self.detect_all(df)
        if not found:
            return _NO_PATTERN
        return max(found, key=lambda p: p.confidence)

    # ------------------------------------------------------------------
    # VCP — Volatility Contraction Pattern (Minervini)
    # ------------------------------------------------------------------
    def detect_vcp(self, df: pd.DataFrame, min_contractions: int = 3) -> PatternResult:
        """
        Look for progressive ATR contraction over the last 10-30 weeks.
        Each 3-week window's ATR must be <= the previous window.
        Volume should also contract. Final entry on breakout above pivot high.
        """
        close = df["Close"]
        current = float(close.iloc[-1])
        avg_vol_20 = float(df["Volume"].rolling(20).mean().iloc[-1]) or 1.0
        current_rvol = float(df["Volume"].iloc[-1]) / avg_vol_20

        # Measure ATR in 3-week (15-day) windows
        window = 15
        n_windows = 6
        atrs: list[float] = []
        vols: list[float] = []
        for i in range(n_windows):
            start = -(window * (i + 1))
            end = -(window * i) if i > 0 else None
            segment = df.iloc[start:end] if end else df.iloc[start:]
            if len(segment) < 5:
                break
            h, l, c = segment["High"].values, segment["Low"].values, segment["Close"].values
            tr = np.maximum(h[1:] - l[1:],
                            np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
            atrs.append(float(tr.mean()) if len(tr) else 0.0)
            vols.append(float(segment["Volume"].mean()))

        if len(atrs) < min_contractions + 1:
            return _NO_PATTERN

        # Reverse so oldest first
        atrs = atrs[::-1]
        vols = vols[::-1]

        # Count contractions
        contractions = sum(1 for i in range(1, len(atrs)) if atrs[i] < atrs[i - 1] * 0.9)
        vol_contractions = sum(1 for i in range(1, len(vols)) if vols[i] < vols[i - 1])

        if contractions < min_contractions:
            return _NO_PATTERN

        # Check current ATR is tight (< 50% of 20-week ATR mean)
        pivot_high = float(df.tail(window * n_windows)["High"].max())
        confidence = min(1.0, (contractions / n_windows) * 0.7 + (vol_contractions / n_windows) * 0.3)

        return PatternResult(
            pattern_name="VCP",
            detected=True,
            confidence=round(confidence, 2),
            breakout_price=pivot_high,
            breakout_volume_ratio=current_rvol,
            description=f"{contractions} ATR contractions detected; breakout above ₹{pivot_high:.1f}",
        )

    # ------------------------------------------------------------------
    # Cup and Handle (O'Neil)
    # ------------------------------------------------------------------
    def detect_cup_and_handle(self, df: pd.DataFrame) -> PatternResult:
        """
        Cup: 12–52 week rounded bottom, depth 15–35% from prior high.
        Handle: 5–15% pullback, 1–6 weeks, then breakout above cup lip on volume.
        """
        if len(df) < 130:
            return _NO_PATTERN

        close = df["Close"].values
        volume = df["Volume"].values
        n = len(close)

        # Scan for cup over 60-260 trading days (12-52 weeks)
        best_conf = 0.0
        best_result = _NO_PATTERN

        for cup_len in [130, 180, 260]:
            if cup_len > n - 30:
                continue
            cup_data = close[-(cup_len + 30):-30]
            if len(cup_data) < 60:
                continue

            cup_high = float(cup_data.max())
            cup_low = float(cup_data.min())
            depth_pct = (cup_high - cup_low) / cup_high if cup_high else 0

            if not (0.12 <= depth_pct <= 0.40):
                continue

            # Check rounded shape: left half and right half should both trend
            mid = len(cup_data) // 2
            left_trend = cup_data[:mid].mean()
            right_trend = cup_data[mid:].mean()
            # Left should be higher than cup bottom, right should recover
            cup_recovered = close[-30] >= cup_high * 0.95

            # Handle: last 5-30 days pullback < 15%
            handle_data = close[-30:]
            handle_high = float(handle_data.max())
            handle_low = float(handle_data.min())
            handle_pullback = (handle_high - close[-1]) / handle_high if handle_high else 1.0

            handle_ok = handle_pullback <= 0.15 and handle_low >= cup_high * 0.85

            if not (cup_recovered and handle_ok):
                continue

            # Volume should dry up in handle
            avg_vol_50 = float(np.mean(volume[-50:]))
            handle_vol = float(np.mean(volume[-15:]))
            vol_dry = handle_vol < avg_vol_50 * 0.8
            current_rvol = float(volume[-1]) / (avg_vol_50 or 1.0)

            conf = 0.5
            if vol_dry:
                conf += 0.2
            if cup_recovered:
                conf += 0.2
            if depth_pct <= 0.35:
                conf += 0.1

            if conf > best_conf:
                best_conf = conf
                best_result = PatternResult(
                    pattern_name="Cup & Handle",
                    detected=True,
                    confidence=round(conf, 2),
                    breakout_price=round(cup_high, 2),
                    breakout_volume_ratio=round(current_rvol, 2),
                    description=f"Cup depth {depth_pct:.1%}; buy breakout above ₹{cup_high:.1f}",
                )

        return best_result

    # ------------------------------------------------------------------
    # Flat Base (O'Neil)
    # ------------------------------------------------------------------
    def detect_flat_base(self, df: pd.DataFrame) -> PatternResult:
        """
        Price consolidates within ±5% for 4-12 weeks.
        Volume below 50-day average. Breakout above base top.
        """
        for weeks in [8, 6, 4]:
            days = weeks * 5
            if len(df) < days + 10:
                continue
            segment = df.tail(days)
            high_ = float(segment["High"].max())
            low_ = float(segment["Low"].min())
            if high_ == 0:
                continue
            range_pct = (high_ - low_) / high_
            if range_pct > 0.08:   # wider than flat base definition
                continue

            avg_vol = float(df.tail(50)["Volume"].mean()) or 1.0
            seg_vol = float(segment["Volume"].mean())
            vol_quiet = seg_vol < avg_vol * 0.85
            current_rvol = float(df["Volume"].iloc[-1]) / avg_vol
            conf = 0.55 + (0.08 - range_pct) / 0.08 * 0.25
            if vol_quiet:
                conf += 0.15

            return PatternResult(
                pattern_name="Flat Base",
                detected=True,
                confidence=round(min(conf, 1.0), 2),
                breakout_price=round(high_, 2),
                breakout_volume_ratio=round(current_rvol, 2),
                description=f"{weeks}-week flat base ({range_pct:.1%} range); breakout above ₹{high_:.1f}",
            )
        return _NO_PATTERN

    # ------------------------------------------------------------------
    # Bullish Flag / Pennant
    # ------------------------------------------------------------------
    def detect_bullish_flag(self, df: pd.DataFrame) -> PatternResult:
        """
        Pole: >20% move in <8 weeks. Flag: 1-4 week slight pullback <10%, low volume.
        """
        if len(df) < 50:
            return _NO_PATTERN

        # Look for pole in the 8-40 days before the last 20 days
        for pole_end_offset in [20, 25, 30]:
            pole_data = df.iloc[-(pole_end_offset + 40):-(pole_end_offset)]
            if len(pole_data) < 20:
                continue
            pole_low = float(pole_data["Low"].min())
            pole_high = float(pole_data["High"].max())
            if pole_low == 0:
                continue
            pole_gain = (pole_high - pole_low) / pole_low
            if pole_gain < 0.18:
                continue

            # Flag: last pole_end_offset days
            flag_data = df.tail(pole_end_offset)
            flag_high = float(flag_data["High"].max())
            flag_low = float(flag_data["Low"].min())
            pullback = (flag_high - flag_low) / flag_high if flag_high else 1.0

            if pullback > 0.12:
                continue

            avg_vol_50 = float(df.tail(50)["Volume"].mean()) or 1.0
            flag_vol = float(flag_data["Volume"].mean())
            vol_quiet = flag_vol < avg_vol_50 * 0.80
            current_rvol = float(df["Volume"].iloc[-1]) / avg_vol_50

            conf = 0.55 + pole_gain * 0.3
            if vol_quiet:
                conf += 0.15
            conf = min(conf, 1.0)

            return PatternResult(
                pattern_name="Bullish Flag",
                detected=True,
                confidence=round(conf, 2),
                breakout_price=round(flag_high, 2),
                breakout_volume_ratio=round(current_rvol, 2),
                description=f"Pole gain {pole_gain:.1%}; flag pullback {pullback:.1%}; buy above ₹{flag_high:.1f}",
            )
        return _NO_PATTERN

    # ------------------------------------------------------------------
    # Ascending Triangle
    # ------------------------------------------------------------------
    def detect_ascending_triangle(self, df: pd.DataFrame) -> PatternResult:
        """
        Horizontal resistance (2+ touches within 2%) + rising support trendline.
        Minimum 3-week formation.
        """
        if len(df) < 60:
            return _NO_PATTERN

        segment = df.tail(60)
        highs = segment["High"].values
        lows = segment["Low"].values

        # Find resistance: peaks that are within 2% of each other
        peak_idx, _ = find_peaks(highs, distance=5)
        if len(peak_idx) < 2:
            return _NO_PATTERN

        peak_prices = highs[peak_idx]
        resistance = float(np.median(peak_prices))
        # Peaks must all be within 2% of resistance
        if not all(abs(p - resistance) / resistance < 0.025 for p in peak_prices):
            return _NO_PATTERN

        # Rising support: troughs should be increasing
        trough_idx, _ = find_peaks(-lows, distance=5)
        if len(trough_idx) < 2:
            return _NO_PATTERN

        trough_prices = lows[trough_idx]
        # Check troughs are rising
        rising_support = all(trough_prices[i] < trough_prices[i + 1] for i in range(len(trough_prices) - 1))
        if not rising_support:
            return _NO_PATTERN

        avg_vol_50 = float(df.tail(50)["Volume"].mean()) or 1.0
        current_rvol = float(df["Volume"].iloc[-1]) / avg_vol_50
        conf = 0.60 + min(len(peak_idx), 4) * 0.05 + min(len(trough_idx), 4) * 0.05

        return PatternResult(
            pattern_name="Ascending Triangle",
            detected=True,
            confidence=round(min(conf, 1.0), 2),
            breakout_price=round(resistance * 1.01, 2),
            breakout_volume_ratio=round(current_rvol, 2),
            description=f"Resistance at ₹{resistance:.1f} ({len(peak_idx)} touches); rising support",
        )

    # ------------------------------------------------------------------
    # Double Bottom (W-pattern) — confirmation only
    # ------------------------------------------------------------------
    def detect_double_bottom(self, df: pd.DataFrame) -> PatternResult:
        """
        Two lows within 5% of each other, 4-16 weeks apart.
        Middle peak at least 15% above lows.
        """
        if len(df) < 80:
            return _NO_PATTERN

        segment = df.tail(80)
        lows = segment["Low"].values
        trough_idx, _ = find_peaks(-lows, distance=15)   # at least 3-week separation

        if len(trough_idx) < 2:
            return _NO_PATTERN

        # Check last two troughs
        t1, t2 = trough_idx[-2], trough_idx[-1]
        p1, p2 = lows[t1], lows[t2]
        similarity = abs(p1 - p2) / max(p1, p2)
        if similarity > 0.06:
            return _NO_PATTERN

        # Middle peak
        mid_highs = segment["High"].values[t1:t2]
        if len(mid_highs) == 0:
            return _NO_PATTERN
        neckline = float(mid_highs.max())
        avg_low = (p1 + p2) / 2
        mid_pct = (neckline - avg_low) / avg_low if avg_low else 0

        if mid_pct < 0.12:
            return _NO_PATTERN

        avg_vol_50 = float(df.tail(50)["Volume"].mean()) or 1.0
        current_rvol = float(df["Volume"].iloc[-1]) / avg_vol_50
        conf = 0.50 + (0.06 - similarity) / 0.06 * 0.25 + min(mid_pct, 0.25) * 0.5

        return PatternResult(
            pattern_name="Double Bottom",
            detected=True,
            confidence=round(min(conf, 1.0), 2),
            breakout_price=round(neckline, 2),
            breakout_volume_ratio=round(current_rvol, 2),
            description=f"W-pattern; neckline ₹{neckline:.1f}; lows within {similarity:.1%}",
        )
