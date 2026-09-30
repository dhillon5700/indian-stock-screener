"""Portfolio engine on a tiny synthetic market with hand-computable outcomes."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from swing.backtest.costs import CostModel, stcg_tax
from swing.backtest.data import BacktestData
from swing.backtest.engine import Backtester, Variant
from swing.tests.fakes import business_days, make_cfg

DAYS = [d.date() for d in business_days("2024-01-01", "2024-12-31")]
FREE = {"costs.stt_buy_pct": 0.0, "costs.stt_sell_pct": 0.0, "costs.exchange_txn_pct": 0.0,
        "costs.sebi_fee_per_crore": 0.0, "costs.stamp_duty_buy_pct": 0.0, "costs.dp_charge_per_scrip_sell_day": 0.0,
        "costs.slippage_round_trip": 0.0, "costs.slippage_round_trip_low_turnover": 0.0}


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path, overrides={**FREE, "backtest.start_date": "2024-01-01"})


def bars(path_ohlc: list[tuple], atr=2.0, turnover=100.0, n=None):
    """Bars for DAYS[0..]; after the given path the price stays flat at the last close."""
    n = n or 60
    rows = list(path_ohlc) + [(path_ohlc[-1][3],) * 4] * (n - len(path_ohlc))
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df["atr"], df["avg_turnover_cr"] = atr, turnover
    df.index = pd.to_datetime(DAYS[:n])
    return df


def signal(sym, day_idx, setup="breakout", close=100.0, atr=2.0, structure=95.0, rs=90.0, sector="IT",
           results=np.nan, ban=False):
    return {"date": pd.Timestamp(DAYS[day_idx]), "symbol": sym, "setup": setup, "close": close, "atr": atr,
            "structure_stop": structure, "rs_rank": rs, "sector": sector, "sessions_to_results": results,
            "fno_ban": ban, "features": {}}


def data(bar_map, sigs, regime_ok=True, half=False, events=None, n=60):
    reg = pd.DataFrame({"date": pd.to_datetime(DAYS[:n]), "close": 100.0,
                        "sma200": 90.0 if regime_ok else 110.0, "sma50": 105.0 if half else 95.0})
    return BacktestData(pd.DataFrame(sigs), bar_map, reg, DAYS[:n], events or {}, {}, "test")


def run(cfg, d, variant=None, tax=False):
    v = variant or Variant("fixed_2r", 2.0, None, [], "atr", True)
    return Backtester(d, cfg, v, apply_tax=tax, start=DAYS[0], end=d.sessions[-1]).run()


FLAT = (100.0, 100.5, 99.5, 100.0)


def test_target_hit_next_open_entry_and_sizing(cfg):
    b = bars([FLAT, FLAT, (101, 109, 100, 108)])
    r = run(cfg, data({"A": b}, [signal("A", 0)]))
    t = r["trades"].iloc[0]
    assert t["entry_date"] == DAYS[1] and t["entry_price"] == 100.0        # next open
    assert t["stop_initial"] == 96.0 and t["target"] == 108.0               # 2 x ATR stop, 2R target
    assert t["qty"] == 2000                                                 # 1% risk = 2,500 sh, capped by 20% = 2,000
    assert t["exit_reason"] == "target" and t["r_multiple"] == pytest.approx(2.0)
    assert r["equity"]["equity"].iloc[-1] == pytest.approx(1_016_000)


def test_same_bar_stop_and_target_assumes_stop(cfg):
    r = run(cfg, data({"A": bars([FLAT, FLAT, (100, 109, 95, 100)])}, [signal("A", 0)]))
    t = r["trades"].iloc[0]
    assert t["exit_reason"] == "stop" and t["r_multiple"] == pytest.approx(-1.0)


def test_gap_through_stop_exits_at_open(cfg):
    r = run(cfg, data({"A": bars([FLAT, FLAT, (90, 91, 89, 90)])}, [signal("A", 0)]))
    t = r["trades"].iloc[0]
    assert t["exit_reason"] == "gap_stop" and t["r_multiple"] == pytest.approx(-2.5)


def test_time_stop_after_20_sessions(cfg):
    r = run(cfg, data({"A": bars([FLAT] * 3)}, [signal("A", 0)]))
    t = r["trades"].iloc[0]
    assert t["exit_reason"] == "time_stop" and t["holding_sessions"] == 20
    assert t["exit_date"] == DAYS[20]


def test_regime_filter_and_half_size(cfg):
    path = [FLAT, FLAT, (101, 109, 100, 108)]
    assert run(cfg, data({"A": bars(path)}, [signal("A", 0)], regime_ok=False))["trades"].empty
    off = Variant("fixed_2r", 2.0, None, [], "atr", False)
    assert len(run(cfg, data({"A": bars(path)}, [signal("A", 0)], regime_ok=False), off)["trades"]) == 1
    half = run(cfg, data({"A": bars(path)}, [signal("A", 0)], half=True))["trades"].iloc[0]
    assert half["qty"] == 1250                                               # risk halved: 5,000 / 4


def test_caps_blackout_and_ban(cfg):
    b = bars([FLAT] * 3)
    sigs = [signal(s, 0, sector="IT") for s in ("A", "B", "C")]              # third IT stock: sector cap 2
    sigs += [signal("D", 0, sector="Energy", results=3.0), signal("E", 0, sector="Pharma", ban=True)]
    r = run(cfg, data({s: b for s in "ABCDE"}, sigs))
    assert set(r["trades"]["symbol"]) == {"A", "B"}
    assert r["skips"]["max_per_sector"] == 1 and r["skips"]["results_blackout"] == 1 and r["skips"]["fno_ban"] == 1
    # 6-position cap (a 5 ATR makes each position ~10% of equity, so cash does not bind)
    many = [signal(f"S{i}", 0, sector=f"sec{i}", atr=5.0) for i in range(8)]
    r = run(cfg, data({f"S{i}": b for i in range(8)}, many))
    assert len(r["trades"]) == 6 and r["skips"]["max_positions"] == 2
    # at the 20%-of-equity cap only five positions fit in the cash (no leverage)
    r = run(cfg, data({f"S{i}": b for i in range(8)}, [signal(f"S{i}", 0, sector=f"sec{i}") for i in range(8)]))
    assert len(r["trades"]) == 5 and r["skips"]["insufficient_cash_or_size"] == 3


def test_forced_exit_before_unadjusted_corporate_event(cfg):
    d = data({"A": bars([FLAT] * 3)}, [signal("A", 0)], events={"A": {DAYS[5]}})
    t = run(cfg, d)["trades"].iloc[0]
    assert t["exit_reason"] == "corporate_event_exit" and t["exit_date"] == DAYS[4]


def test_partials_and_breakeven(cfg):
    v = Variant("partial", None, {"type": "atr", "multiple": 3.0, "activate_at_r": 2.0},
                [{"at_r": 1.0, "fraction": 0.5, "move_stop_to_breakeven": True}], "atr", True)
    path = [FLAT, FLAT, (101, 104.5, 100, 103), (103, 103, 99, 99.5)]       # +1R then back through entry
    t = run(cfg, data({"A": bars(path)}, [signal("A", 0)]), v)["trades"].iloc[0]
    assert t["exit_reasons"] == "partial_1R+trail_stop"
    assert t["pnl"] == pytest.approx(1000 * 4.0 + 1000 * 0.0)               # half at 104, half at breakeven 100


def test_trailing_stop(cfg):
    v = Variant("trail", None, {"type": "atr", "multiple": 3.0, "activate_at_r": 1.0}, [], "atr", True)
    path = [FLAT, FLAT, (101, 111, 100, 110), (110, 112, 103, 104)]         # close 110 -> stop 104
    t = run(cfg, data({"A": bars(path)}, [signal("A", 0)]), v)["trades"].iloc[0]
    assert t["exit_reason"] == "trail_stop" and t["exit_price"] == pytest.approx(104.0)


def test_monthly_loss_limit_blocks_rest_of_month(cfg):
    crash = [FLAT, FLAT, (60, 61, 59, 60)]                                   # gap stop: -2.5R on 2 positions
    b = {s: bars(crash) for s in ("A", "B")}
    b["C"] = bars([FLAT] * 3)
    sigs = [signal("A", 0, sector="x"), signal("B", 0, sector="y"), signal("C", 5, sector="z")]
    r = run(cfg.with_overrides({"portfolio.monthly_loss_limit": 0.04}), data(b, sigs))
    assert "C" not in set(r["trades"]["symbol"]) and r["skips"]["monthly_loss_limit"] == 1


def test_costs_match_the_schedule(tmp_path):
    c = CostModel.from_config(make_cfg(tmp_path))
    v = 100_000.0
    exch, sebi = v * 0.0000297, v / 1e7 * 10
    assert c.buy_charges(v) == pytest.approx(v * 0.001 + exch + sebi + 0.18 * (exch + sebi) + v * 0.00015)
    assert c.sell_charges(v) == pytest.approx(v * 0.001 + exch + sebi + 0.18 * (exch + sebi) + 15.93)
    assert c.sell_charges(v, charge_dp=False) == pytest.approx(v * 0.001 + exch + sebi + 0.18 * (exch + sebi))
    assert c.slippage_per_side(10.0) == pytest.approx(0.002) and c.slippage_per_side(100.0) == pytest.approx(0.00125)


def test_stcg_tax_by_financial_year(tmp_path, cfg):
    assert stcg_tax(100_000, cfg) == pytest.approx(20_000) and stcg_tax(-5_000, cfg) == 0.0
    # a winning trade in FY2024 (Jan 2024): post-tax run pays 20% at the FY end
    b = bars([FLAT, FLAT, (101, 109, 100, 108)], n=80)
    days = [d.date() for d in business_days("2024-01-01", "2024-12-31")][:80]
    d = BacktestData(pd.DataFrame([signal("A", 0)]), {"A": b},
                     pd.DataFrame({"date": pd.to_datetime(days), "close": 100.0, "sma200": 90.0, "sma50": 95.0}),
                     days, {}, {}, "t")
    pre = run(cfg, d)
    post = run(cfg, d, tax=True)
    assert pre["tax_paid"] == 0 and post["tax_paid"] == pytest.approx(0.2 * 16_000)
    assert post["equity"]["equity"].iloc[-1] == pytest.approx(1_016_000 - 3_200)


def test_simulate_signal_triple_barrier():
    from swing.backtest.signal_study import simulate_signal

    o = np.array([100, 100, 101, 103.0]); h = np.array([101, 101, 109, 104.0])
    l = np.array([99, 99, 100, 102.0]); c = np.array([100, 100, 108, 103.0])
    r = simulate_signal(o, h, l, c, 1, 100.0, 96.0, 108.0, 20)
    assert r["label"] == 1 and r["exit_reason"] == "target" and r["sessions"] == 2 and r["mfe"] == 9.0
    l2 = l.copy(); l2[2] = 95.0
    assert simulate_signal(o, h, l2, c, 1, 100.0, 96.0, 108.0, 20)["exit_reason"] == "stop"     # same bar: stop first
    r = simulate_signal(o, h, l, c, 1, 100.0, 90.0, 120.0, 2)
    assert r["exit_reason"] == "time_stop" and r["label"] == 0 and r["exit_price"] == 108.0


def test_ev_ranking_and_thresholds(cfg):
    b = bars([FLAT, FLAT, (101, 109, 100, 108)])
    sigs = [dict(signal("LOW", 0, sector="a"), p_win=0.30, ev_pct=-0.01),
            dict(signal("MID", 0, sector="b"), p_win=0.50, ev_pct=0.02),
            dict(signal("TOP", 0, sector="c"), p_win=0.60, ev_pct=0.04)]
    v = Variant("fixed_2r", 2.0, None, [], "atr", True, rank_by="ev", min_probability=0.45, min_ev_pct=0.005,
                top_n_per_day=1)
    r = run(cfg, data({s: b for s in ("LOW", "MID", "TOP")}, sigs), v)
    assert list(r["trades"]["symbol"]) == ["TOP"] and r["skips"]["below_ml_thresholds"] == 1
