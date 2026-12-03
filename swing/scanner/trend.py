"""Trend filter applied to every setup (thresholds in ``trend_filter``)."""
from __future__ import annotations

import pandas as pd

from swing.common.config import Config

RULES = ["sma_stack", "sma200_rising", "near_52w_high", "above_52w_low", "min_turnover", "min_price"]


def trend_filter(ind: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Boolean column per rule plus ``trend_pass`` for every row of ``compute_indicators`` output.

    Missing indicator history (e.g. fewer than 200 sessions) fails the rule.
    """
    t = cfg["trend_filter"]
    out = pd.DataFrame(index=ind.index)
    if t["require_sma_stack"]:
        out["sma_stack"] = (ind["sma50"] > ind["sma150"]) & (ind["sma150"] > ind["sma200"])
    else:
        out["sma_stack"] = True
    n = int(t["sma200_rising_sessions"])
    out["sma200_rising"] = ind["sma200"] > ind["sma200"].shift(n)
    out["near_52w_high"] = ind["close"] >= (1 - float(t["max_below_52w_high"])) * ind["high52"]
    out["above_52w_low"] = ind["close"] >= (1 + float(t["min_above_52w_low"])) * ind["low52"]
    out["min_turnover"] = ind["avg_turnover_cr"] >= float(t["min_avg_turnover_cr"])
    out["min_price"] = ind["raw_close"] >= float(t["min_price_raw"])
    out = out.fillna(False).astype(bool)
    out["trend_pass"] = out[RULES].all(axis=1) if t["enabled"] else True
    return out


def explain(ind_row: pd.Series, tf_row: pd.Series, cfg: Config) -> dict[str, dict]:
    """Human-readable pass/fail with the numbers behind each rule (single-stock analysis)."""
    t = cfg["trend_filter"]
    n = int(t["sma200_rising_sessions"])
    return {
        "sma_stack": {"pass": bool(tf_row["sma_stack"]),
                      "detail": f"SMA50 {ind_row['sma50']:.2f} > SMA150 {ind_row['sma150']:.2f} > SMA200 {ind_row['sma200']:.2f}"},
        "sma200_rising": {"pass": bool(tf_row["sma200_rising"]), "detail": f"SMA200 higher than {n} sessions ago"},
        "near_52w_high": {"pass": bool(tf_row["near_52w_high"]),
                          "detail": f"{ind_row['pct_from_high52']:.1%} from 52-week high (limit -{float(t['max_below_52w_high']):.0%})"},
        "above_52w_low": {"pass": bool(tf_row["above_52w_low"]),
                          "detail": f"{ind_row['pct_above_low52']:.1%} above 52-week low (need +{float(t['min_above_52w_low']):.0%})"},
        "min_turnover": {"pass": bool(tf_row["min_turnover"]),
                     "detail": f"avg turnover Rs {ind_row['avg_turnover_cr']:.1f} cr (need {float(t['min_avg_turnover_cr']):g})"},
        "min_price": {"pass": bool(tf_row["min_price"]),
                  "detail": f"raw close Rs {ind_row['raw_close']:.2f} (need {float(t['min_price_raw']):g})"},
    }
