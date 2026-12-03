"""Smoke tests for the existing Stock Screener app (it ships no test suite).

Run before and after every swing phase to prove the host app still works:
every module compiles and imports, the analysis/strategy/backtest code runs
on synthetic prices, and every Streamlit page renders without an exception.
Offline: the data fetcher is replaced by synthetic data and the screener's
cache is redirected to a temp directory.
"""
from __future__ import annotations

import importlib
import py_compile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
HOST_DIRS = ["analysis", "backtesting", "config", "data", "strategies", "ui"]
HOST_MODULES = [
    "config.settings", "config.stock_universe", "data.cache", "data.fetcher", "data.nse_flows",
    "data.nse_live", "analysis.technical", "analysis.patterns", "analysis.fundamental",
    "analysis.sentiment", "strategies.base", "strategies.sepa", "strategies.canslim", "strategies.garp",
    "strategies.momentum", "strategies.value", "strategies.india_growth", "strategies.screener",
    "backtesting.engine", "backtesting.metrics", "backtesting.report", "ui.theme",
    "ui.components.charts", "ui.components.tables", "ui.components.sidebar",
]
PAGES = ["ui/app.py"] + sorted(str(p.relative_to(ROOT)) for p in (ROOT / "ui" / "pages").glob("*.py"))


def _ohlcv(n: int = 400, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.001, 0.012, n)))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    vol = rng.integers(200_000, 2_000_000, n).astype(float)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)


@pytest.fixture
def offline_host(monkeypatch, tmp_path):
    """Redirect the screener's cache to tmp and serve synthetic data from its fetcher."""
    import data.cache as cache_mod
    import data.fetcher as fetcher_mod

    try:  # the Swing page (06) must not touch real swing/storage either
        from swing import services
        from swing.tests.fakes import make_cfg

        cfg = make_cfg(tmp_path / "swingroot")
        real_build = services.build_context
        monkeypatch.setattr(services, "build_context", lambda *a, **k: real_build(cfg))
    except ImportError:  # host env without swing deps: page 06 will report it
        pass

    orig_init = cache_mod.CacheManager.__init__

    def init(self, db_path):
        orig_init(self, str(tmp_path / "host_cache.db"))

    monkeypatch.setattr(cache_mod.CacheManager, "__init__", init)
    monkeypatch.setattr(fetcher_mod.DataFetcher, "fetch_ohlcv_single",
                        lambda self, symbol, period="5y", interval="1d", force_refresh=False: _ohlcv())
    monkeypatch.setattr(fetcher_mod.DataFetcher, "fetch_ohlcv_batch",
                        lambda self, symbols, period="5y", interval="1d", force_refresh=False:
                        {s: _ohlcv(seed=i) for i, s in enumerate(symbols)})
    monkeypatch.setattr(fetcher_mod.DataFetcher, "fetch_fundamentals", lambda self, symbol: _fundamentals(symbol))
    monkeypatch.setattr(fetcher_mod.DataFetcher, "fetch_news", lambda self, symbol, max_items=20: [])
    return tmp_path


def _fundamentals(symbol: str):
    from data.fetcher import FundamentalData

    return FundamentalData(
        symbol=symbol, name=symbol, sector="Technology", industry="Software", market_cap=20_000.0,
        current_price=150.0, pe_ratio=25.0, pb_ratio=4.0, debt_equity=0.2, roe=0.22,
        revenue_growth_yoy=0.25, earnings_growth_yoy=0.3, peg_ratio=1.0, eps_ttm=6.0,
        eps_quarterly=[1.8, 1.5, 1.4, 1.2, 1.1, 1.0, 0.9, 0.8],
        revenue_quarterly=[120.0, 110.0, 100.0, 95.0, 90.0, 85.0, 80.0, 75.0],
        week52_high=160.0, week52_low=90.0, avg_volume=1_000_000.0, promoter_holding=0.55,
        institutional_holding=0.2, analyst_target=180.0, beta=1.0,
    )


def test_every_host_file_compiles():
    files = [p for d in HOST_DIRS for p in (ROOT / d).rglob("*.py")] + [ROOT / "run.py"]
    assert files
    for f in files:
        py_compile.compile(str(f), doraise=True)


@pytest.mark.parametrize("module", HOST_MODULES)
def test_host_module_imports(module):
    importlib.import_module(module)


def test_technical_patterns_and_strategies_run(offline_host):
    from analysis.patterns import PatternDetector
    from analysis.technical import TechnicalAnalyzer
    from config.settings import Settings
    from strategies.screener import MasterScreener

    s = Settings()
    df = TechnicalAnalyzer(s).compute_all(_ohlcv())
    for col in ("sma50", "sma150", "sma200", "rsi", "atr"):
        assert col in df.columns, col
    assert df["sma50"].notna().sum() > 300
    PatternDetector().detect_all(df)
    screener = MasterScreener(s)
    bench = TechnicalAnalyzer(s).compute_all(_ohlcv(seed=9))
    fund = _fundamentals("TEST.NS")
    assert screener._strategies
    for strat in screener._strategies.values():
        strat.score("TEST.NS", df, fund, bench)


def test_backtest_engine_runs(offline_host):
    from backtesting.engine import BacktestEngine

    eng = BacktestEngine()
    end = pd.Timestamp.today().normalize()
    res = eng.backtest_strategy("SEPA", ["AAA.NS", "BBB.NS"], str((end - pd.Timedelta(days=300)).date()), str(end.date()))
    assert res is not None


@pytest.mark.parametrize("page", PAGES)
def test_streamlit_page_renders(page, offline_host):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / page), default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
