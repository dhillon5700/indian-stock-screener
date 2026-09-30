"""Parsers and fetchers for NSE reference data.

Every parser validates the layout and raises :class:`NSEFormatError` on
anything unexpected: a silently mis-parsed reference file would corrupt the
universe, the event filter or the adjustments.
"""
from __future__ import annotations

import io
import json
import logging
import re
from datetime import date, datetime, timedelta
from typing import Any, Optional

import pandas as pd

from swing.common.config import Config
from swing.data.corporate_actions import parse_action_subject
from swing.data.nse_http import NSEHttp

log = logging.getLogger("swing.data.nse_misc")


class NSEFormatError(ValueError):
    """An NSE file or API response is not in the expected format."""


def _json(content: bytes, what: str) -> Any:
    try:
        return json.loads(content.decode("utf-8-sig"))
    except Exception as exc:
        raise NSEFormatError(f"{what}: response is not JSON ({content[:80]!r})") from exc


def _nse_date(value: str, what: str) -> date:
    for fmt in ("%d-%b-%Y", "%d-%B-%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(value.strip(), fmt).date()
        except ValueError:
            continue
    raise NSEFormatError(f"{what}: unparseable date {value!r}")


# ---------------------------------------------------------------- constituents
_CONSTITUENT_COLS = ["Company Name", "Industry", "Symbol", "Series", "ISIN Code"]


def parse_constituents(content: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(content), dtype=str)
    df.columns = [c.strip() for c in df.columns]
    if list(df.columns[:5]) != _CONSTITUENT_COLS:
        raise NSEFormatError(f"constituent list: unexpected columns {list(df.columns)}")
    df = df.apply(lambda s: s.str.strip())
    if df["Symbol"].isna().any() or df["Symbol"].duplicated().any():
        raise NSEFormatError("constituent list: blank or duplicate symbols")
    return df.rename(columns={"Company Name": "company_name", "Industry": "industry",
                              "Symbol": "symbol", "Series": "series", "ISIN Code": "isin"})[
        ["company_name", "industry", "symbol", "series", "isin"]]


def fetch_constituents(cfg: Config, http: NSEHttp, index: str, today: date) -> pd.DataFrame:
    url = cfg["sources"]["nse"]["urls"]["constituents"].format(index=index)
    # dated snapshot: rerunning the same day reuses it, and old snapshots stay for audit
    content = http.fetch(url, cache_key=f"constituents/{index}/{today.isoformat()}.csv")
    return parse_constituents(content)


# ---------------------------------------------------------------- all-indices daily file
_INDEX_CLOSE_COLS = ["Index Name", "Index Date", "Open Index Value", "High Index Value", "Low Index Value",
                     "Closing Index Value"]


def parse_index_close_all(content: bytes) -> pd.DataFrame:
    """``ind_close_all_DDMMYYYY.csv`` -> ``date, index_name, open, high, low, close, volume, turnover_cr, pe, pb, div_yield``."""
    df = pd.read_csv(io.BytesIO(content), dtype=str)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in _INDEX_CLOSE_COLS if c not in df.columns]
    if missing:
        raise NSEFormatError(f"ind_close_all: missing columns {missing}; got {list(df.columns)}")

    def num(col: str) -> pd.Series:
        if col not in df:
            return pd.Series(float("nan"), index=df.index)
        return pd.to_numeric(df[col].str.strip().replace({"-": None, "": None}), errors="coerce")

    out = pd.DataFrame({
        "date": pd.to_datetime(df["Index Date"].str.strip(), format="%d-%m-%Y", errors="coerce"),
        "index_name": df["Index Name"].str.strip(),
        "open": num("Open Index Value"), "high": num("High Index Value"), "low": num("Low Index Value"),
        "close": num("Closing Index Value"), "volume": num("Volume"), "turnover_cr": num("Turnover (Rs. Cr.)"),
        "pe": num("P/E"), "pb": num("P/B"), "div_yield": num("Div Yield"),
    })
    if out["date"].isna().any() or out["date"].nunique() != 1:
        raise NSEFormatError(f"ind_close_all: expected one valid date, got {df['Index Date'].unique()[:5]}")
    return out.dropna(subset=["close"]).reset_index(drop=True)


def index_close_all_url(cfg: Config, d: date) -> tuple[str, str]:
    url = cfg["sources"]["nse"]["urls"]["index_close_all"].format(ddmmyyyy=d.strftime("%d%m%Y"))
    return url, f"index_close_all/{d:%Y}/ind_close_all_{d:%d%m%Y}.csv"


# ---------------------------------------------------------------- symbol changes
def parse_symbol_changes(content: bytes) -> pd.DataFrame:
    """``symbolchange.csv``: no header; company, old, new, DD-MON-YYYY."""
    text = content.decode("utf-8-sig", errors="replace")
    df = pd.read_csv(io.StringIO(text), header=None, dtype=str, skipinitialspace=True)
    if df.shape[1] < 4:
        raise NSEFormatError(f"symbolchange.csv: expected 4 columns, got {df.shape[1]}")
    df = df.iloc[:, :4]
    df.columns = ["company_name", "old_symbol", "new_symbol", "change_date"]
    if str(df.iloc[0]["old_symbol"]).strip().upper() in {"SM_KEY_SYMBOL", "OLD SYMBOL", "SYMBOL"}:
        df = df.iloc[1:]
    df = df.apply(lambda s: s.str.strip())
    parsed = pd.to_datetime(df["change_date"], format="%d-%b-%Y", errors="coerce")
    bad = parsed.isna().sum()
    if bad > max(5, 0.01 * len(df)):
        raise NSEFormatError(f"symbolchange.csv: {bad} unparseable dates, e.g. {df.loc[parsed.isna(), 'change_date'].head(3).tolist()}")
    df["change_date"] = parsed.dt.date
    df = df.dropna(subset=["old_symbol", "new_symbol", "change_date"])
    df["old_symbol"] = df["old_symbol"].str.upper()
    df["new_symbol"] = df["new_symbol"].str.upper()
    return df.drop_duplicates(["old_symbol", "new_symbol", "change_date"]).reset_index(drop=True)


def fetch_symbol_changes(cfg: Config, http: NSEHttp, today: date) -> pd.DataFrame:
    url = cfg["sources"]["nse"]["urls"]["symbol_changes"]
    return parse_symbol_changes(http.fetch(url, cache_key=f"symbolchange/{today.isoformat()}.csv"))


# ---------------------------------------------------------------- F&O ban
_BAN_HEADER = re.compile(r"securities in ban for trade date\s+(\d{2}-[A-Za-z]{3}-\d{4})", re.IGNORECASE)


def parse_fno_ban(content: bytes) -> tuple[date, list[str]]:
    lines = [ln.strip() for ln in content.decode("utf-8-sig", errors="replace").splitlines() if ln.strip()]
    if not lines:
        raise NSEFormatError("F&O ban file is empty")
    m = _BAN_HEADER.search(lines[0])
    if not m:
        raise NSEFormatError(f"F&O ban file: unexpected header {lines[0]!r}")
    trade_date = _nse_date(m.group(1), "F&O ban")
    symbols = []
    for ln in lines[1:]:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and parts[1]:
            symbols.append(parts[1].upper())
        elif ln.upper() in {"NIL", "NONE"}:
            continue
        else:
            raise NSEFormatError(f"F&O ban file: unexpected line {ln!r}")
    return trade_date, symbols


def fno_ban_url(cfg: Config, d: date) -> tuple[str, str]:
    url = cfg["sources"]["nse"]["urls"]["fno_ban"].format(ddmmyyyy=d.strftime("%d%m%Y"))
    return url, f"fno_ban/{d:%Y}/fo_secban_{d:%d%m%Y}.csv"


# ---------------------------------------------------------------- holidays
def parse_holidays(content: bytes) -> pd.DataFrame:
    data = _json(content, "holiday-master")
    if not isinstance(data, dict) or "CM" not in data or not isinstance(data["CM"], list):
        raise NSEFormatError(f"holiday-master: expected a 'CM' list, got keys {list(data)[:10] if isinstance(data, dict) else type(data)}")
    rows = []
    for item in data["CM"]:
        if "tradingDate" not in item:
            raise NSEFormatError(f"holiday-master: item without tradingDate: {item}")
        rows.append({"date": _nse_date(item["tradingDate"], "holiday-master"),
                     "description": str(item.get("description", "")).strip()})
    return pd.DataFrame(rows, columns=["date", "description"])


# ---------------------------------------------------------------- board meetings
def parse_board_meetings(content: bytes, keywords: list[str]) -> pd.DataFrame:
    """Results meetings only. ``announced_at`` is NSE's broadcast timestamp."""
    data = _json(content, "corporate-board-meetings")
    if not isinstance(data, list):
        raise NSEFormatError(f"corporate-board-meetings: expected a list, got {type(data).__name__}")
    rows = []
    kw = [k.lower() for k in keywords]
    for item in data:
        for key in ("bm_symbol", "bm_date", "bm_purpose"):
            if key not in item:
                raise NSEFormatError(f"corporate-board-meetings: item missing {key}: {str(item)[:200]}")
        text = f"{item.get('bm_purpose') or ''} {item.get('bm_desc') or ''}".lower()
        if not any(k in text for k in kw):
            continue
        ts = item.get("bm_timestamp")
        announced = None
        if ts:
            try:
                announced = datetime.strptime(ts.strip(), "%d-%b-%Y %H:%M:%S").isoformat()
            except ValueError:
                announced = None
        rows.append({
            "symbol": str(item["bm_symbol"]).strip().upper(),
            "meeting_date": _nse_date(item["bm_date"], "board meeting"),
            "purpose": str(item.get("bm_purpose") or "").strip(),
            "announced_at": announced,
        })
    return pd.DataFrame(rows, columns=["symbol", "meeting_date", "purpose", "announced_at"])


# ---------------------------------------------------------------- corporate actions
def parse_corporate_actions(content: bytes, exclude_keywords: list[str]) -> pd.DataFrame:
    """Split/bonus announcements (with ratio) and demerger / scheme-of-arrangement / rights
    events (no ratio) as ``(symbol, ex_date, kind, ratio, source, detail)``."""
    data = _json(content, "corporates-corporateActions")
    if not isinstance(data, list):
        raise NSEFormatError(f"corporates-corporateActions: expected a list, got {type(data).__name__}")
    excl = [k.lower() for k in exclude_keywords]
    rows = []
    for item in data:
        for key in ("symbol", "subject", "exDate"):
            if key not in item:
                raise NSEFormatError(f"corporates-corporateActions: item missing {key}: {str(item)[:200]}")
        subject = str(item["subject"])
        if any(k in subject.lower() for k in excl):
            continue
        actions = parse_action_subject(subject)
        low = subject.lower().strip()
        if not actions:                               # events: recorded for filters, never used to adjust
            if "demerger" in low:
                actions = [("demerger", float("nan"))]
            elif "arrangement" in low:                # e.g. "Composite Scheme Of Arrangement" (KPIT/Birlasoft 2019)
                actions = [("arrangement", float("nan"))]
            elif low.startswith("rights"):
                actions = [("rights", float("nan"))]
        if not actions or str(item["exDate"]).strip() in {"", "-"}:
            continue
        ex = _nse_date(item["exDate"], "corporate action")
        for kind, ratio in actions:
            rows.append({"symbol": str(item["symbol"]).strip().upper(), "ex_date": ex, "kind": kind,
                         "ratio": ratio, "source": "nse_announcement", "detail": subject})
    return pd.DataFrame(rows, columns=["symbol", "ex_date", "kind", "ratio", "source", "detail"])


# ---------------------------------------------------------------- FII / DII
def parse_fii_dii(content: bytes) -> pd.DataFrame:
    data = _json(content, "fiidiiTradeReact")
    if not isinstance(data, list):
        raise NSEFormatError(f"fiidiiTradeReact: expected a list, got {type(data).__name__}")
    rows = []
    for item in data:
        for key in ("category", "date", "buyValue", "sellValue", "netValue"):
            if key not in item:
                raise NSEFormatError(f"fiidiiTradeReact: item missing {key}: {item}")
        rows.append({"date": _nse_date(item["date"], "fii/dii"),
                     "category": str(item["category"]).replace("*", "").strip(),
                     "buy_value": float(item["buyValue"]), "sell_value": float(item["sellValue"]),
                     "net_value": float(item["netValue"])})
    return pd.DataFrame(rows, columns=["date", "category", "buy_value", "sell_value", "net_value"])


def date_windows(start: date, end: date, days: int) -> list[tuple[date, date]]:
    out, s = [], start
    while s <= end:
        e = min(end, s + timedelta(days=days - 1))
        out.append((s, e))
        s = e + timedelta(days=1)
    return out


def api_range_url(template: str, start: date, end: date) -> str:
    return template.format(**{"from": start.strftime("%d-%m-%Y"), "to": end.strftime("%d-%m-%Y")})
