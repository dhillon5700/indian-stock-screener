"""Momentum benchmark: scoring rules, no look-ahead, portfolio mechanics, ST/LT tax."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from swing.backtest.data import BacktestData
from swing.momentum.strategy import MomentumBacktest, momentum_scores
from swing.tests.fakes import business_days, make_cfg

DAYS = business_days("2021-01-01", "2024-12-31")
FREE = {"costs.stt_buy_pct": 0.0, "costs.stt_sell_pct": 0.0, "costs.exchange_txn_pct": 0.0,
        "costs.sebi_fee_per_crore": 0.0, "costs.stamp_duty_buy_pct": 0.0, "costs.dp_charge_per_scrip_sell_day": 0.0,
        "costs.slippage_round_trip": 0.0, "costs.slippage_round_trip_low_turnover": 0.0}


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path, overrides={**FREE, "momentum.hold_top_n": 2, "momentum.exit_rank_below": 3,
                                         "momentum.start_date": "2022-03-01"})


def paths(drifts: dict[str, float], seed=0, vol=0.01) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({s: 100 * np.exp(np.cumsum(d + rng.normal(0, vol, len(DAYS)))) for s, d in drifts.items()},
                        index=DAYS)


def test_scores_rank_by_vol_adjusted_momentum_and_skip_last_month(cfg):
    c = paths({"FAST": 0.004, "MID": 0.002, "SLOW": 0.0})
    tv = pd.DataFrame(50.0, index=c.index, columns=c.columns)
    asof = c.index[400]
    sc = momentum_scores(c, tv, set(c.columns), asof, cfg)
    assert list(sc["symbol"]) == ["FAST", "MID", "SLOW"]
    # a 10% slide over the most recent (skipped) month does not change the ranking
    c2 = c.copy()
    c2.loc[c.index[381]:asof, "FAST"] *= np.linspace(1.0, 0.9, 20)
    assert list(momentum_scores(c2, tv, set(c.columns), asof, cfg)["symbol"]) == ["FAST", "MID", "SLOW"]


def test_scores_are_volatility_adjusted(cfg):
    rng = np.random.default_rng(1)
    base = 100 * np.exp(np.cumsum(np.full(len(DAYS), 0.0012)))
    noisy = base * np.exp(rng.normal(0, 0.05, len(DAYS)))                  # same trend, far noisier
    c = pd.DataFrame({"SMOOTH": base, "NOISY": noisy}, index=DAYS)
    tv = pd.DataFrame(50.0, index=c.index, columns=c.columns)
    assert momentum_scores(c, tv, {"SMOOTH", "NOISY"}, c.index[400], cfg)["symbol"].iloc[0] == "SMOOTH"


def test_scores_ignore_future_data_and_thin_or_non_members(cfg):
    c = paths({"A": 0.002, "B": 0.001, "C": 0.0015})
    tv = pd.DataFrame(50.0, index=c.index, columns=c.columns)
    tv["C"] = 5.0                                                         # below the Rs 10 cr turnover floor
    asof = c.index[400]
    a = momentum_scores(c, tv, {"A", "B", "C"}, asof, cfg)
    c_future = c.copy()
    c_future.loc[c.index[401]:, :] *= 3.0
    b = momentum_scores(c_future, tv, {"A", "B", "C"}, asof, cfg)
    pd.testing.assert_frame_equal(a, b)
    assert set(a["symbol"]) == {"A", "B"}
    assert set(momentum_scores(c, tv, {"A"}, asof, cfg)["symbol"]) == {"A"}


def _data(c: pd.DataFrame) -> tuple:
    bars = {s: pd.DataFrame({"open": c[s], "high": c[s], "low": c[s], "close": c[s], "atr": 1.0,
                             "avg_turnover_cr": 50.0}) for s in c.columns}
    reg = pd.DataFrame({"date": c.index, "close": 100.0, "sma200": 90.0, "sma50": 95.0})
    d = BacktestData(pd.DataFrame(), bars, reg, [x.date() for x in c.index], {}, {}, "t")
    mem = pd.DataFrame({"symbol": list(c.columns)})
    mem["s"], mem["e"] = pd.Timestamp("2000-01-01"), pd.Timestamp("2100-01-01")
    tv = pd.DataFrame(50.0, index=c.index, columns=c.columns)
    return d, c, c, tv, mem


def test_portfolio_holds_top_n_and_exits_below_exit_rank(cfg):
    # A and B lead until mid-2023, then A collapses and C takes over
    n = len(DAYS)
    drift = {"A": np.r_[np.full(600, 0.003), np.full(n - 600, -0.004)], "B": np.full(n, 0.002),
             "C": np.r_[np.full(600, -0.001), np.full(n - 600, 0.004)], "D": np.full(n, 0.0)}
    rng = np.random.default_rng(3)
    c = pd.DataFrame({s: 100 * np.exp(np.cumsum(v + rng.normal(0, 0.01, n))) for s, v in drift.items()}, index=DAYS)
    r = MomentumBacktest(*_data(c), cfg, apply_tax=False).run()
    tr = r["trades"]
    first_buys = set(tr.loc[tr["buy_date"] == tr["buy_date"].min(), "symbol"])
    assert first_buys == {"A", "B"}
    a_exit = tr[(tr["symbol"] == "A") & (tr["reason"] == "rank_below_exit")]
    assert len(a_exit) == 1 and a_exit["sell_date"].iloc[0] > DAYS[600].date()
    assert "C" in set(tr["symbol"])                                       # the freed slot was refilled


def test_short_and_long_term_tax(cfg):
    bt = MomentumBacktest(*_data(paths({"A": 0.001})), cfg, apply_tax=True)
    bt.gains = {2023: (100_000.0, 300_000.0)}
    assert bt._tax(2023) == pytest.approx(0.2 * 100_000 + 0.125 * (300_000 - 125_000))
    bt.gains = {2023: (-50_000.0, 300_000.0)}                             # short-term loss offsets long-term gain
    assert bt._tax(2023) == pytest.approx(0.125 * (250_000 - 125_000))


def test_daily_ranks_match_point_in_time_scores(cfg):
    from swing.momentum.strategy import daily_momentum_ranks

    c = paths({"A": 0.003, "B": 0.002, "C": 0.001, "D": 0.0, "E": -0.001}, seed=4)
    tv = pd.DataFrame(50.0, index=c.index, columns=c.columns)
    member = pd.DataFrame(True, index=c.index, columns=c.columns)
    member.loc[c.index[500]:, "E"] = False                                  # E leaves the index
    ranks = daily_momentum_ranks(c, tv, member, cfg)
    for i in (300, 450, 600, 900):
        asof = c.index[i]
        mem = set(member.columns[member.loc[asof]])
        sc = momentum_scores(c, tv, mem, asof, cfg).set_index("symbol")["rank"]
        got = ranks.loc[asof].dropna()
        assert dict(got.astype(int)) == dict(sc.astype(int)), asof


def _risk_off_data(below: bool):
    n = len(DAYS)
    rng = np.random.default_rng(7)
    drift = {f"S{i}": np.full(n, 0.0005 * (8 - i)) for i in range(8)}
    c = pd.DataFrame({s: 100 * np.exp(np.cumsum(v + rng.normal(0, 0.01, n))) for s, v in drift.items()}, index=DAYS)
    d, c, o, tv, mem = _data(c)
    d.regime["sma200"] = 110.0 if below else 90.0                      # Nifty (100) below / above its SMA200
    return d, c, o, tv, mem


@pytest.mark.parametrize("mode,expected", [("none", 4), ("half", 2), ("cash", 0)])
def test_regime_modes(cfg, mode, expected):
    cfg4 = cfg.with_overrides({"momentum.hold_top_n": 4, "momentum.exit_rank_below": 8})
    r = MomentumBacktest(*_risk_off_data(True), cfg4, apply_tax=False, overrides={"regime_mode": mode}).run()
    assert r["equity"]["positions"].iloc[-2] == expected
    on = MomentumBacktest(*_risk_off_data(False), cfg4, apply_tax=False, overrides={"regime_mode": mode}).run()
    assert on["equity"]["positions"].iloc[-2] == 4                        # risk-on: fully invested


def test_absolute_momentum_blocks_negative_trend_buys(cfg):
    c = paths({"UP": 0.002, "DOWN1": -0.002, "DOWN2": -0.003}, seed=2)
    r = MomentumBacktest(*_data(c), cfg, apply_tax=False, overrides={"abs_momentum": True}).run()
    assert set(r["trades"]["symbol"]) == {"UP"}


def test_lowvol_blend_reorders(cfg):
    rng = np.random.default_rng(5)
    base = np.cumsum(np.full(len(DAYS), 0.0012))
    c = pd.DataFrame({"SMOOTH": 100 * np.exp(base + rng.normal(0, 0.005, len(DAYS)).cumsum() * 0.1),
                      "WILD": 100 * np.exp(base * 1.3 + rng.normal(0, 0.03, len(DAYS)).cumsum() * 0.2)}, index=DAYS)
    tv = pd.DataFrame(50.0, index=c.index, columns=c.columns)
    asof = c.index[500]
    pure = momentum_scores(c, tv, {"SMOOTH", "WILD"}, asof, cfg)
    blend = momentum_scores(c, tv, {"SMOOTH", "WILD"}, asof, cfg, lowvol_weight=1.0)
    assert blend["symbol"].iloc[0] == "SMOOTH"
    assert "ret_m12" in pure.columns
