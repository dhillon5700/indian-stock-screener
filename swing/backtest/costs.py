"""Indian delivery-trade costs and short-term capital gains tax (``costs`` / ``tax`` in config).

Per leg (value = price x quantity):

* buy:  brokerage + STT + exchange txn + SEBI fee + stamp duty + GST on (brokerage + exchange + SEBI)
* sell: brokerage + STT + exchange txn + SEBI fee + GST on (brokerage + exchange + SEBI) + DP charge
  (per scrip per sell day; the configured figure already includes GST)

Slippage is applied to the fill price (half of the round-trip figure on each side), with a
higher figure for stocks whose average turnover is below the threshold.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from swing.common.config import Config

CRORE = 1e7


@dataclass(frozen=True)
class CostModel:
    brokerage_pct: float
    brokerage_flat: float
    stt_buy: float
    stt_sell: float
    exchange: float
    sebi_per_crore: float
    stamp_buy: float
    gst: float
    dp_per_sell: float
    slip_rt: float
    slip_rt_low: float
    low_turnover_cr: float

    @classmethod
    def from_config(cls, cfg: Config) -> "CostModel":
        c = cfg["costs"]
        return cls(float(c["brokerage_pct"]), float(c["brokerage_flat_per_order"]), float(c["stt_buy_pct"]),
                   float(c["stt_sell_pct"]), float(c["exchange_txn_pct"]), float(c["sebi_fee_per_crore"]),
                   float(c["stamp_duty_buy_pct"]), float(c["gst_pct"]), float(c["dp_charge_per_scrip_sell_day"]),
                   float(c["slippage_round_trip"]), float(c["slippage_round_trip_low_turnover"]),
                   float(c["low_turnover_threshold_cr"]))

    def _common(self, value: float) -> tuple[float, float]:
        brokerage = value * self.brokerage_pct + self.brokerage_flat
        exch = value * self.exchange
        sebi = value / CRORE * self.sebi_per_crore
        gst = self.gst * (brokerage + exch + sebi)
        return brokerage + exch + sebi + gst, brokerage

    def buy_charges(self, value: float) -> float:
        common, _ = self._common(value)
        return common + value * self.stt_buy + value * self.stamp_buy

    def sell_charges(self, value: float, charge_dp: bool = True) -> float:
        common, _ = self._common(value)
        return common + value * self.stt_sell + (self.dp_per_sell if charge_dp else 0.0)

    def slippage_per_side(self, avg_turnover_cr: float) -> float:
        rt = self.slip_rt_low if (avg_turnover_cr is not None and avg_turnover_cr < self.low_turnover_cr) else self.slip_rt
        return rt / 2.0


def fiscal_year(d: date, fy_start_month: int) -> int:
    """Indian FY label = the calendar year in which the FY ends (Apr-2024..Mar-2025 -> 2025)."""
    return d.year + 1 if d.month >= fy_start_month else d.year


def stcg_tax(net_gain_in_fy: float, cfg: Config) -> float:
    """STCG on a financial year's net realised gains; losses offset within the year only."""
    t = cfg["tax"]
    if t["carry_forward_losses"]:
        raise NotImplementedError("tax.carry_forward_losses=true is not supported")
    return float(t["stcg_rate"]) * max(0.0, net_gain_in_fy) if t["offset_losses_within_fy"] else float("nan")


def ltcg_tax(gain: float, cfg: Config) -> float:
    """Long-term gains tax for the buy-and-hold benchmarks (single exit)."""
    t = cfg["tax"]
    return float(t["benchmark_ltcg_rate"]) * max(0.0, gain - float(t["benchmark_ltcg_exemption"]))
