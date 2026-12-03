"""Model features: only information available at the signal-day close.

``build_features`` is a pure function of its inputs; every input is a time series and
every derived quantity is causal (rolling windows ending at the row's date). The test
suite truncates every input at a date and checks the features of earlier signals are
unchanged. Anything decided on the entry day (the next open) - entry price, actual stop
distance, outcome - is excluded (``FORBIDDEN``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from swing.common.config import Config

FORBIDDEN = {"label", "exit_reason", "sessions", "ret_net", "r_net", "mfe_atr", "mae_atr", "risk_pct",
             "entry_date", "exit_price", "entry_price"}
CATEGORICAL = ["setup", "sector", "cap_bucket"]
PATTERN_KEYS = ["extension", "close_location", "ema", "dist_ema", "cup_len", "cup_depth", "handle_len",
                "handle_depth", "bottom_pos", "rim_diff", "range_short"]


@dataclass
class FeatureInputs:
    closes: pd.DataFrame            # date x symbol, adjusted closes
    member: pd.DataFrame            # date x symbol bool, point-in-time base-index membership
    cap_bucket: pd.DataFrame        # date x symbol str, point-in-time cap bucket
    indices: dict[str, pd.Series]   # name -> close series (date index)
    delivery: pd.DataFrame          # date x symbol, delivery %
    sector_index: dict[str, str]    # sector -> index name


def market_context(inp: FeatureInputs, cfg: Config) -> pd.DataFrame:
    """Per-date market features (causal)."""
    idx = inp.closes.index
    nifty = inp.indices[cfg["regime"]["index"]].reindex(idx).ffill()
    out = pd.DataFrame(index=idx)
    out["nifty_vs_sma200"] = nifty / nifty.rolling(200, min_periods=200).mean() - 1
    sma50 = nifty.rolling(50, min_periods=50).mean()
    out["nifty_vs_sma50"] = nifty / sma50 - 1
    out["nifty_sma50_slope"] = sma50 / sma50.shift(20) - 1
    out["nifty_ret_20"] = nifty / nifty.shift(20) - 1
    vix = inp.indices.get("india_vix")
    out["vix"] = vix.reindex(idx).ffill() if vix is not None else np.nan
    sma200 = inp.closes.rolling(200, min_periods=200).mean()
    above = (inp.closes > sma200).astype(float).where(inp.member & sma200.notna())
    out["breadth_above_sma200"] = above.sum(axis=1) / above.notna().sum(axis=1).replace(0, np.nan)
    chg = inp.closes.pct_change(fill_method=None).where(inp.member)
    adv, dec = (chg > 0).sum(axis=1), (chg < 0).sum(axis=1)
    out["adv_dec_ratio"] = adv / dec.replace(0, np.nan)
    out["adv_dec_10"] = out["adv_dec_ratio"].rolling(10, min_periods=5).mean()
    return out


def sector_trends(inp: FeatureInputs, cfg: Config) -> pd.DataFrame:
    idx = inp.closes.index
    out = {}
    for name, s in inp.indices.items():
        s = s.reindex(idx).ffill()
        out[name] = s / s.rolling(50, min_periods=50).mean() - 1
    return pd.DataFrame(out, index=idx)


def build_features(signals: pd.DataFrame, inp: FeatureInputs, cfg: Config) -> pd.DataFrame:
    """One row per signal (same order), feature columns only."""
    s = signals.reset_index(drop=True)
    d = pd.to_datetime(s["date"])
    f = pd.DataFrame(index=s.index)
    f["setup"] = s["setup"].astype(str)
    f["sector"] = s["sector"].astype(str)
    for ma in ("ema20", "ema50", "sma50", "sma150", "sma200"):
        f[f"dist_{ma}"] = s["close"] / s[ma] - 1
    for col in ("rsi", "volume_ratio", "range_ratio", "rs_m3", "rs_m6", "rs_rank", "pct_from_high52"):
        f[col] = s[col].astype(float)
    f["atr_pct"] = s["atr"] / s["close"]
    f["log_turnover_cr"] = np.log1p(s["avg_turnover_cr"].astype(float))
    f["fno_ban"] = s["fno_ban"].astype(float)
    miss = float(cfg["ml"]["missing_results_sessions"])
    f["results_unknown"] = s["sessions_to_results"].isna().astype(float)
    f["sessions_to_results"] = s["sessions_to_results"].fillna(miss).clip(upper=miss)
    for k in PATTERN_KEYS:
        f[f"pf_{k}"] = [x.get(k, np.nan) if isinstance(x, dict) else np.nan for x in s["features"]]

    # point-in-time lookups (value on the signal date)
    def lookup(frame: pd.DataFrame, default=np.nan) -> np.ndarray:
        r = frame.index.get_indexer(d)
        cidx = frame.columns.get_indexer(s["symbol"])
        vals = frame.to_numpy()
        out = np.full(len(s), default, dtype=object if frame.dtypes.iloc[0] == object else float)
        ok = (r >= 0) & (cidx >= 0)
        out[ok] = vals[r[ok], cidx[ok]]
        return out

    f["cap_bucket"] = pd.Series(lookup(inp.cap_bucket, default=cfg["universe"]["outside_bucket_label"])).fillna(
        cfg["universe"]["outside_bucket_label"]).astype(str)
    deliv = inp.delivery
    deliv_rel = deliv / deliv.rolling(20, min_periods=10).mean().shift(1)
    f["deliv_pct"] = lookup(deliv).astype(float)
    f["deliv_rel"] = lookup(deliv_rel).astype(float)
    mc = market_context(inp, cfg)
    f = f.join(mc.reindex(d).reset_index(drop=True))
    st = sector_trends(inp, cfg)
    names = s["sector"].map(inp.sector_index).fillna(cfg["sources"]["sector_index_fallback"])
    r = st.index.get_indexer(d)
    cidx = st.columns.get_indexer(names)
    vals = st.to_numpy()
    sec = np.full(len(s), np.nan)
    ok = (r >= 0) & (cidx >= 0)
    sec[ok] = vals[r[ok], cidx[ok]]
    f["sector_index_vs_sma50"] = sec
    if cfg["ml"]["features"]["include_fii_dii"]:
        raise NotImplementedError("FII/DII features need several years of collected history first")
    assert not (set(f.columns) & FORBIDDEN)
    return f


def feature_inputs(data, store, cfg: Config) -> FeatureInputs:
    """Assemble ``FeatureInputs`` from the backtest cache and the store."""
    from swing.data.universe import make_canonicalizer, membership_mask
    from swing.momentum.strategy import price_matrices

    closes, _, _ = price_matrices(data)
    idx = closes.index
    m = store.query("SELECT index_name, symbol, start_date, end_date FROM universe_membership")
    syms = list(closes.columns)
    member = membership_mask(m, cfg["universe"]["base_index"], idx, syms)
    cap = pd.DataFrame(None, index=idx, columns=syms, dtype=object)
    for b in reversed(list(cfg["universe"]["cap_buckets"])):          # highest priority written last
        cap = cap.mask(membership_mask(m, b["index"], idx, syms), b["bucket"])
    indices = {}
    for name in cfg["sources"]["indices"]:
        f = store.read_index(name)
        if f is not None and not f.empty:
            indices[name] = f.assign(date=pd.to_datetime(f["date"])).set_index("date")["close"].sort_index()
    bh = store.read_bhavcopy()
    if bh.empty or "deliv_pct" not in bh.columns:
        delivery = pd.DataFrame(np.nan, index=idx, columns=closes.columns)
        sector_index = {k: v for k, v in cfg["sources"]["sector_index_map"].items()}
        return FeatureInputs(closes, member, cap, indices, delivery, sector_index)
    bh = bh[bh["series"].isin(["EQ", "BE", "BZ", "RR", "IV"])]
    canon = make_canonicalizer(store.query("SELECT old_symbol, new_symbol, change_date FROM symbol_changes"))
    renamed = set(store.query("SELECT old_symbol FROM symbol_changes")["old_symbol"])
    sym = bh["symbol"].to_numpy(object).copy()
    mask = bh["symbol"].isin(renamed).to_numpy()
    sym[mask] = [canon(x, pd.Timestamp(dd).date()) for x, dd in zip(bh["symbol"][mask], bh["date"][mask])]
    bh = bh.assign(symbol=sym).drop_duplicates(["date", "symbol"])
    delivery = bh.pivot(index="date", columns="symbol", values="deliv_pct").reindex(index=idx, columns=closes.columns)
    sector_index = {k: v for k, v in cfg["sources"]["sector_index_map"].items()}
    return FeatureInputs(closes, member, cap, indices, delivery, sector_index)
