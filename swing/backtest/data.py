"""Inputs for the backtest: signal history, daily bars, regime series, events, sectors.

* Signals: every detector signal that passes the trend filter on a day the stock was a
  point-in-time member of the base index, with the RS rank (percentile across that
  day's members), sector, sessions to the next results meeting *as announced by that
  day*, and F&O-ban status on that day.
* Bars: per-symbol daily OHLC, ATR and average turnover (for trailing stops and slippage).
* Regime: Nifty 50 close with its 50/200-day SMAs.
* Events: ex-dates of corporate events that are not price-adjusted (demerger,
  arrangement, rights; ``events.skip_trades_spanning_events``).

Everything is cached in ``paths.features_dir`` keyed by a hash of the relevant config
sections and the latest data update, so a backtest grid computes it once.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from swing.common.config import Config
from swing.data.nse_misc import parse_constituents
from swing.data.universe import make_canonicalizer
from swing.scanner.scan import symbol_history

log = logging.getLogger("swing.backtest.data")

BAR_COLUMNS = ["open", "high", "low", "close", "atr", "avg_turnover_cr"]


@dataclass
class BacktestData:
    signals: pd.DataFrame
    bars: dict[str, pd.DataFrame]
    regime: pd.DataFrame
    sessions: list[date]
    events: dict[str, set]
    sectors: dict[str, str]
    cache_key: str


def _cache_key(store, cfg: Config) -> str:
    last = store.query("SELECT run_id FROM update_log WHERE kind='update' ORDER BY finished_at DESC LIMIT 1")
    parts = {k: cfg[k].to_dict() for k in ("indicators", "trend_filter", "setups", "universe")}
    parts["history"] = cfg["history"].to_dict()
    parts["events"] = cfg["events"].to_dict()
    parts["data_version"] = None if last.empty else last["run_id"].iloc[0]
    parts["code_version"] = 3
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def sector_map(store, cfg: Config) -> dict[str, str]:
    """Current constituent industries, then archived constituent snapshots (latest first)."""
    out: dict[str, str] = {}
    cur = store.query("SELECT symbol, industry FROM symbols WHERE industry IS NOT NULL")
    out.update(dict(zip(cur["symbol"], cur["industry"])))
    canon = make_canonicalizer(store.query("SELECT old_symbol, new_symbol, change_date FROM symbol_changes"))
    snap_dir = cfg.path("paths.index_changes_csv").parent / "snapshots"
    for f in sorted(snap_dir.glob("*.csv"), key=lambda p: p.stem.rsplit("_", 1)[1], reverse=True):
        d = date(int(f.stem[-8:-4]), int(f.stem[-4:-2]), int(f.stem[-2:]))
        for r in parse_constituents(f.read_bytes()).itertuples(index=False):
            out.setdefault(canon(r.symbol, d), r.industry)
    return out


def _membership_mask(dates: np.ndarray, iv: pd.DataFrame) -> np.ndarray:
    mask = np.zeros(len(dates), bool)
    for a, b in zip(iv["s"].to_numpy(), iv["e"].to_numpy()):
        mask |= (dates >= a) & (dates < b)
    return mask


def build_backtest_data(store, cfg: Config, refresh: bool = False) -> BacktestData:
    key = _cache_key(store, cfg)
    cache = cfg.path("paths.features_dir")
    cache.mkdir(parents=True, exist_ok=True)
    sig_p, bar_p = cache / f"signals_{key}.parquet", cache / f"bars_{key}.parquet"

    bench_name = cfg["indicators"]["rs_benchmark"]
    bench = store.read_index(bench_name)
    nifty = store.read_index(cfg["regime"]["index"])
    regime = nifty[["date", "close"]].assign(date=pd.to_datetime(nifty["date"])).sort_values("date").reset_index(drop=True)
    regime[f"sma{int(cfg['regime']['no_new_longs_below_sma'])}"] = regime["close"].rolling(
        int(cfg["regime"]["no_new_longs_below_sma"])).mean()
    regime[f"sma{int(cfg['regime']['reduced_size_below_sma'])}"] = regime["close"].rolling(
        int(cfg["regime"]["reduced_size_below_sma"])).mean()
    sessions = sorted({pd.Timestamp(x).date() for x in pd.to_datetime(nifty["date"])} | store.bhavcopy_dates())
    sectors = sector_map(store, cfg)

    canon = make_canonicalizer(store.query("SELECT old_symbol, new_symbol, change_date FROM symbol_changes"))
    kinds = list(cfg["events"]["skip_trades_spanning_events"])
    ev = store.query(f"SELECT symbol, ex_date FROM corporate_actions WHERE kind IN ({','.join('?' * len(kinds))})",
                     kinds) if kinds else pd.DataFrame(columns=["symbol", "ex_date"])
    events: dict[str, set] = {}
    for s, d in zip(ev["symbol"], ev["ex_date"]):
        dd = date.fromisoformat(d)
        events.setdefault(canon(s, dd - pd.Timedelta(days=1).to_pytimedelta()), set()).add(dd)

    if sig_p.exists() and bar_p.exists() and not refresh:
        signals = pd.read_parquet(sig_p)
        signals["features"] = signals["features_json"].map(json.loads)
        bars_long = pd.read_parquet(bar_p)
        bars = {s: g.drop(columns="symbol").set_index("date") for s, g in bars_long.groupby("symbol")}
        return BacktestData(signals, bars, regime, sessions, events, sectors, key)

    log.info("building backtest signal history (cache key %s)", key)
    m = store.query("SELECT symbol, start_date, end_date FROM universe_membership WHERE index_name = ?",
                    (cfg["universe"]["base_index"],))
    m["s"] = pd.to_datetime(m["start_date"])
    m["e"] = pd.to_datetime(m["end_date"]).fillna(pd.Timestamp("2100-01-01"))
    sig_frames, bar_frames, rs_frames = [], [], []
    for sym in sorted(set(m["symbol"])):
        f = store.read_stock(sym)
        if f is None or f.empty:
            continue
        ind, sig = symbol_history(f, bench, cfg)
        iv = m[m["symbol"] == sym]
        d = ind["date"].to_numpy()
        mem = _membership_mask(d, iv)
        rs_frames.append(pd.DataFrame({"date": d[mem], "symbol": sym, "rs_score": ind["rs_score"].to_numpy()[mem]}))
        bar_frames.append(ind[["date"] + BAR_COLUMNS].assign(symbol=sym))
        if not sig.empty:
            smem = _membership_mask(sig["date"].to_numpy(), iv) & sig["trend_pass"].astype(bool).to_numpy()
            sig_frames.append(sig[smem].assign(symbol=sym))
    rs = pd.concat(rs_frames, ignore_index=True)
    rs["rs_rank"] = rs.groupby("date")["rs_score"].rank(pct=True) * 100
    signals = pd.concat(sig_frames, ignore_index=True)
    signals = signals.loc[:, ~signals.columns.duplicated()]
    signals = signals.merge(rs[["date", "symbol", "rs_rank"]], on=["date", "symbol"], how="left")
    signals["sector"] = signals["symbol"].map(sectors).fillna(cfg["universe"]["unknown_sector_label"])
    signals = _add_event_context(store, signals, sessions)
    signals = signals.sort_values(["date", "symbol", "setup"]).reset_index(drop=True)
    bars_long = pd.concat(bar_frames, ignore_index=True)

    out = signals.drop(columns="features").assign(features_json=signals["features"].map(json.dumps))
    out.to_parquet(sig_p, index=False)
    bars_long.to_parquet(bar_p, index=False)
    bars = {s: g.drop(columns="symbol").set_index("date") for s, g in bars_long.groupby("symbol")}
    return BacktestData(signals, bars, regime, sessions, events, sectors, key)


def _add_event_context(store, signals: pd.DataFrame, sessions: list[date]) -> pd.DataFrame:
    """Sessions to the next results meeting known on the signal day; F&O ban on the signal day."""
    rc = store.query("SELECT symbol, meeting_date, announced_at FROM results_calendar")
    rc["meeting"] = pd.to_datetime(rc["meeting_date"])
    rc["known"] = pd.to_datetime(rc["announced_at"].str[:10])
    sess = np.array(sorted(pd.to_datetime(sessions)), dtype="datetime64[ns]")
    by_sym = {s: g.sort_values("meeting") for s, g in rc.groupby("symbol")}
    out = np.full(len(signals), np.nan)
    for i, (s, d) in enumerate(zip(signals["symbol"], pd.to_datetime(signals["date"]))):
        g = by_sym.get(s)
        if g is None:
            continue
        ok = g[(g["meeting"] > d) & (g["known"] <= d)]
        if ok.empty:
            continue
        nxt = ok["meeting"].iloc[0].to_datetime64()
        out[i] = np.searchsorted(sess, nxt) - np.searchsorted(sess, d.to_datetime64())
    signals = signals.assign(sessions_to_results=out)
    ban = store.query("SELECT date, symbol FROM fno_ban")
    banned = set(zip(pd.to_datetime(ban["date"]), ban["symbol"]))
    signals["fno_ban"] = [(pd.Timestamp(d), s) in banned for d, s in zip(signals["date"], signals["symbol"])]
    return signals
