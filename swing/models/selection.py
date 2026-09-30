"""Expected value per signal (as a fraction of the entry price), known at the signal close.

    EV = p x reward - (1 - p) x risk - costs
    risk   = atr_stop_multiple x ATR / close           (the default ATR stop, estimated at the close)
    reward = target_r x risk
    costs  = estimated round-trip charges + slippage for the stock's turnover tier
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from swing.backtest.costs import CostModel
from swing.common.config import Config


def round_trip_cost_pct(avg_turnover_cr: pd.Series, cfg: Config, ref_value: float = 100_000.0) -> pd.Series:
    c = CostModel.from_config(cfg)
    charges = (c.buy_charges(ref_value) + c.sell_charges(ref_value)) / ref_value
    slip = avg_turnover_cr.map(lambda t: 2 * c.slippage_per_side(t))
    return charges + slip


def expected_value(p: pd.Series, atr: pd.Series, close: pd.Series, avg_turnover_cr: pd.Series, cfg: Config) -> pd.Series:
    risk = float(cfg["risk"]["atr_stop_multiple"]) * atr / close
    reward = float(cfg["risk"]["target_r_multiple"]) * risk
    return p * reward - (1 - p) * risk - round_trip_cost_pct(avg_turnover_cr, cfg)
