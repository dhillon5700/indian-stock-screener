"""Fakes and fixture builders for the offline test suite (no network)."""
from __future__ import annotations

import io
import shutil
import zipfile
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from swing.common.config import REPO_ROOT, Config, load_config
from swing.data.corporate_actions import raw_from_adjusted
from swing.data.nse_http import NSEHttp
from swing.data.sources.base import INDEX_COLUMNS, STOCK_COLUMNS, DataSource

MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


# ---------------------------------------------------------------- config
def make_cfg(tmp_path: Path, overrides: Optional[dict] = None, change_log_rows: Optional[list[str]] = None) -> Config:
    """Real config with every path under ``tmp_path`` and a test change log."""
    cfg = load_config(root_dir=tmp_path)
    ref = tmp_path / "swing" / "data" / "reference"
    ref.mkdir(parents=True, exist_ok=True)
    header = "effective_date,index_name,action,symbol,note\n"
    (ref / "index_changes.csv").write_text(header + "".join(r + "\n" for r in (change_log_rows or [])))
    (ref / "symbol_changes_extra.csv").write_text("old_symbol,new_symbol,change_date,company_name,source\n")
    (ref / "corporate_action_overrides.csv").write_text("symbol,ex_date,kind,ratio,reason\n")
    base = {"history.start_date": "2024-01-01", "sources.nse.throttle_seconds": 0.0,
            "universe.change_log_audited_from": None,   # test change logs are not audited
            "tracking.retrain.enabled": False}          # tests opt in to retraining explicitly
    base.update(overrides or {})
    return cfg.with_overrides(base)


# ---------------------------------------------------------------- HTTP
class FakeTransport:
    """URL -> (status, body). Unknown URLs 404. Records every request."""

    def __init__(self, routes: Optional[dict[str, tuple[int, bytes]]] = None,
                 handler: Optional[Callable[[str], Optional[tuple[int, bytes]]]] = None) -> None:
        self.routes = dict(routes or {})
        self.handler = handler
        self.requests: list[str] = []

    def get(self, url: str, headers: dict, timeout: float) -> tuple[int, bytes]:
        self.requests.append(url)
        if url in self.routes:
            return self.routes[url]
        if self.handler:
            got = self.handler(url)
            if got is not None:
                return got
        return 404, b"not found"

    def count(self, fragment: str) -> int:
        return sum(fragment in u for u in self.requests)


def fake_http(cfg: Config, transport: FakeTransport) -> NSEHttp:
    return NSEHttp(cfg, transport=transport, sleep=lambda s: None)


# ---------------------------------------------------------------- price series
def business_days(start: str, end: str, holidays: tuple[str, ...] = ()) -> pd.DatetimeIndex:
    days = pd.bdate_range(start, end)
    return days[~days.isin(pd.to_datetime(list(holidays)))]


def synthetic_adjusted(dates: pd.DatetimeIndex, start_price: float = 100.0, seed: int = 0,
                       drift: float = 0.0005, vol: float = 0.01) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = start_price * np.exp(np.cumsum(rng.normal(drift, vol, len(dates))))
    open_ = close * (1 + rng.normal(0, 0.003, len(dates)))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, len(dates))))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, len(dates))))
    vol_ = rng.integers(100_000, 1_000_000, len(dates)).astype(float)
    return pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low, "close": close, "volume": vol_})


def yahoo_frame(adj: pd.DataFrame, splits: Optional[dict[str, float]] = None) -> pd.DataFrame:
    """What ``yf.download(auto_adjust=False, actions=True)`` returns for one ticker."""
    df = adj.set_index(pd.DatetimeIndex(adj["date"]).tz_localize("Asia/Kolkata"))
    out = pd.DataFrame({
        "Open": df["open"], "High": df["high"], "Low": df["low"], "Close": df["close"],
        "Adj Close": df["close"] * 0.97, "Volume": df["volume"], "Dividends": 0.0, "Stock Splits": 0.0,
    })
    for d, r in (splits or {}).items():
        out.loc[pd.Timestamp(d).tz_localize("Asia/Kolkata"), "Stock Splits"] = r
    out.index.name = "Date"
    return out


def stock_frame(adj: pd.DataFrame, splits: Optional[dict[str, float]] = None, source: str = "fake") -> pd.DataFrame:
    """``STOCK_COLUMNS`` frame built from an adjusted series + splits (like yfinance source)."""
    ratio = pd.Series(1.0, index=range(len(adj)))
    dates = pd.to_datetime(adj["date"]).reset_index(drop=True)
    for d, r in (splits or {}).items():
        ratio[dates == pd.Timestamp(d)] = r
    out = raw_from_adjusted(adj.reset_index(drop=True), ratio)
    out["source"] = source
    return out[STOCK_COLUMNS]


class FakeStockSource(DataSource):
    """Serves slices of fixed full-history frames. Can be switched to fail."""

    name = "fake"

    def __init__(self, frames: dict[str, pd.DataFrame], indices: Optional[dict[str, pd.DataFrame]] = None) -> None:
        self.frames = frames
        self.index_frames = indices or {}
        self.calls: list[tuple[tuple[str, ...], date, date]] = []
        self.index_calls: list[tuple[str, date, date]] = []
        self.fail = False

    def fetch_ohlcv(self, symbols, start, end):
        self.calls.append((tuple(symbols), start, end))
        if self.fail:
            from swing.data.nse_http import SourceError
            raise SourceError("fake source down")
        out = {}
        for s in symbols:
            f = self.frames.get(s)
            if f is None:
                continue
            d = pd.to_datetime(f["date"])
            sl = f[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))]
            if not sl.empty:
                # re-derive raw prices relative to the slice, exactly like Yahoo does
                out[s] = stock_frame(sl[["date", "open", "high", "low", "close", "volume"]],
                                     {str(x.date()): r for x, r in zip(pd.to_datetime(sl["date"]), sl["split_ratio"]) if r != 1.0},
                                     source="yfinance")
        return out

    def fetch_index(self, name, start, end):
        self.index_calls.append((name, start, end))
        f = self.index_frames.get(name)
        if f is None:
            return pd.DataFrame(columns=INDEX_COLUMNS)
        d = pd.to_datetime(f["date"])
        return f[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))].reset_index(drop=True)


def index_frame(dates: pd.DatetimeIndex, seed: int = 1) -> pd.DataFrame:
    f = synthetic_adjusted(dates, 20000.0, seed)
    f["source"] = "fake"
    return f[INDEX_COLUMNS]


# ---------------------------------------------------------------- NSE file builders
def bhav_full_csv(d: date, rows: list[dict]) -> bytes:
    lines = ["SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, "
             "AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER"]
    ds = f"{d.day:02d}-{MONTHS[d.month - 1].title()}-{d.year}"
    for r in rows:
        deliv_q = r.get("deliv_qty", " -")
        deliv_p = r.get("deliv_pct", " -")
        lines.append(f"{r['symbol']}, {r.get('series', 'EQ')}, {ds}, {r['prev_close']:.2f}, {r['open']:.2f}, "
                     f"{r['high']:.2f}, {r['low']:.2f}, {r['close']:.2f}, {r['close']:.2f}, {r['close']:.2f}, "
                     f"{int(r['volume'])}, {r['close'] * r['volume'] / 1e5:.2f}, 100, {deliv_q}, {deliv_p}")
    return ("\n".join(lines) + "\n").encode()


def _zip(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, text)
    return buf.getvalue()


def bhav_udiff_zip(d: date, rows: list[dict]) -> bytes:
    hdr = ("TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,FininstrmActlXpryDt,"
           "StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,"
           "SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,"
           "Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4")
    lines = [hdr, f"{d},{d},CM,NSE,STK,19078,IN0020200104,SGBJUN28,GB,,,,,GOLDBOND,1,1,1,1,1,1,,1,,,46,46,15,F1,1,,,,,"]
    for i, r in enumerate(rows):
        lines.append(f"{d},{d},CM,NSE,STK,{i},INE{i:09d},{r['symbol']},{r.get('series', 'EQ')},,,,,{r['symbol']} LTD,"
                     f"{r['open']:.2f},{r['high']:.2f},{r['low']:.2f},{r['close']:.2f},{r['close']:.2f},"
                     f"{r['prev_close']:.2f},,{r['close']:.2f},,,{int(r['volume'])},{r['close'] * r['volume']:.2f},"
                     f"100,F1,1,,,,,")
    return _zip(f"BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv", "\n".join(lines) + "\n")


def bhav_legacy_zip(d: date, rows: list[dict]) -> bytes:
    mon = MONTHS[d.month - 1]
    lines = ["SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN,"]
    for i, r in enumerate(rows):
        lines.append(f"{r['symbol']},{r.get('series', 'EQ')},{r['open']},{r['high']},{r['low']},{r['close']},"
                     f"{r['close']},{r['prev_close']},{int(r['volume'])},{r['close'] * r['volume']:.2f},"
                     f"{d.day:02d}-{mon}-{d.year},100,INE{i:09d},")
    return _zip(f"cm{d.day:02d}{mon}{d.year}bhav.csv", "\n".join(lines) + "\n")


def constituents_csv(symbols: list[str], industry: str = "Information Technology") -> bytes:
    lines = ["Company Name,Industry,Symbol,Series,ISIN Code"]
    lines += [f"{s} Ltd.,{industry},{s},EQ,INE{i:09d}" for i, s in enumerate(symbols)]
    return ("\n".join(lines) + "\n").encode()


def symbolchange_csv(rows: list[tuple[str, str, str, str]]) -> bytes:
    return ("\n".join(f" {c},{o},{n},{d}" for c, o, n, d in rows) + "\n").encode()


def holidays_json(dates: list[str]) -> bytes:
    import json

    items = []
    for i, d in enumerate(dates):
        dt = datetime.fromisoformat(d)
        items.append({"tradingDate": f"{dt.day:02d}-{MONTHS[dt.month - 1].title()}-{dt.year}",
                      "weekDay": dt.strftime("%A"), "description": "Holiday", "Sr_no": i + 1})
    return json.dumps({"CM": items, "FO": items}).encode()


def index_close_all_csv(d: date, closes: dict[str, float]) -> bytes:
    lines = ["Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,Closing Index Value,"
             "Points Change,Change(%),Volume,Turnover (Rs. Cr.),P/E,P/B,Div Yield"]
    for name, c in closes.items():
        lines.append(f"{name},{d:%d-%m-%Y},{c:.2f},{c * 1.01:.2f},{c * 0.99:.2f},{c:.2f},1.0,.5,1000,10.5,20.1,3.2,1.1")
    lines.append(f"India VIX,{d:%d-%m-%Y},-,-,-,12.5,0,0,-,-,-,-,-")
    return ("\n".join(lines) + "\n").encode()
