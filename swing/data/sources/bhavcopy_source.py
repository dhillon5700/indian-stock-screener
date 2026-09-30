"""NSE equity bhavcopy: download, parse (three formats) and build histories.

Formats (detected from the columns, never from the date):

* ``full``   – ``sec_bhavdata_full_DDMMYYYY.csv``: OHLC + DELIV_QTY / DELIV_PER.
* ``udiff``  – ``BhavCopy_NSE_CM_0_0_0_YYYYMMDD_F_0000.csv.zip`` (from 2024-07-08).
* ``legacy`` – ``cmDDMONYYYYbhav.csv.zip`` (up to 2024-07-05).

Every parser returns the same normalised frame (see ``BHAV_COLUMNS``) and
raises :class:`BhavcopyFormatError` on anything it does not recognise.

:class:`BhavcopySource` implements :class:`DataSource` over *stored*
bhavcopy rows; it is how delisted stocks (which Yahoo lacks) get histories.
Split/bonus adjustments for those come from NSE announcements
(bhavcopy ``PREV_CLOSE`` is not adjusted on ex-dates; see ``corporate_actions``).
"""
from __future__ import annotations

import io
import logging
import zipfile
from datetime import date
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from swing.common.config import Config
from swing.data.nse_http import NSEHttp, NotFound
from swing.data.sources.base import DataSource, STOCK_COLUMNS

log = logging.getLogger("swing.data.bhavcopy")

BHAV_COLUMNS = [
    "date", "symbol", "series", "open", "high", "low", "close", "prev_close",
    "volume", "turnover", "trades", "deliv_qty", "deliv_pct", "isin", "format",
]

_FULL_COLS = {
    "SYMBOL", "SERIES", "DATE1", "PREV_CLOSE", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE",
    "LAST_PRICE", "CLOSE_PRICE", "AVG_PRICE", "TTL_TRD_QNTY", "TURNOVER_LACS",
    "NO_OF_TRADES", "DELIV_QTY", "DELIV_PER",
}
_UDIFF_COLS = {
    "TradDt", "Sgmt", "FinInstrmTp", "TckrSymb", "SctySrs", "OpnPric", "HghPric",
    "LwPric", "ClsPric", "PrvsClsgPric", "TtlTradgVol", "TtlTrfVal",
}
_LEGACY_COLS = {
    "SYMBOL", "SERIES", "OPEN", "HIGH", "LOW", "CLOSE", "LAST", "PREVCLOSE",
    "TOTTRDQTY", "TOTTRDVAL", "TIMESTAMP",
}
_MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


class BhavcopyFormatError(ValueError):
    """The file does not match any known bhavcopy format."""


# ---------------------------------------------------------------- parsing
def _read_csv_bytes(content: bytes) -> pd.DataFrame:
    """CSV, zipped CSV, or an Excel workbook (NSE served sec_bhavdata_full_08082022 as .xlsx)."""
    is_xlsx = False
    if content[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            names = zf.namelist()
            if "xl/workbook.xml" in names:
                is_xlsx = True
            else:
                csvs = [n for n in names if n.lower().endswith(".csv")]
                if len(csvs) != 1:
                    raise BhavcopyFormatError(f"expected one CSV in zip, found {names}")
                content = zf.read(csvs[0])
    try:
        if is_xlsx:
            df = pd.read_excel(io.BytesIO(content), dtype=str)
        else:
            df = pd.read_csv(io.BytesIO(content), dtype=str, skipinitialspace=True)
    except Exception as exc:
        raise BhavcopyFormatError(f"unreadable bhavcopy CSV: {exc}") from exc
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]
    for c in df.columns:
        df[c] = df[c].str.strip()
    return df


def detect_format(columns: Iterable[str]) -> str:
    cols = {str(c).strip() for c in columns}
    if _FULL_COLS <= cols:
        return "full"
    if _UDIFF_COLS <= cols:
        return "udiff"
    if _LEGACY_COLS <= cols:
        return "legacy"
    raise BhavcopyFormatError(f"unknown bhavcopy format; columns={sorted(cols)}")


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.replace({"-": np.nan, "": np.nan}), errors="coerce")


def _parse_dates(s: pd.Series, fmt: str) -> pd.Series:
    """Dates in the documented format; Excel files may carry ISO datetimes instead."""
    out = pd.to_datetime(s, format=fmt, errors="coerce")
    if out.isna().any():
        out = out.fillna(pd.to_datetime(s[out.isna()], format="ISO8601", errors="coerce"))
    if out.isna().any():
        raise BhavcopyFormatError(f"unparseable dates, e.g. {s[out.isna()].head(3).tolist()}")
    return out


def parse_bhavcopy(content: bytes, keep_series: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Parse any supported bhavcopy file into the normalised ``BHAV_COLUMNS`` frame."""
    raw = _read_csv_bytes(content)
    fmt = detect_format(raw.columns)
    if fmt == "full":
        out = pd.DataFrame({
            "date": _parse_dates(raw["DATE1"], "%d-%b-%Y"),
            "symbol": raw["SYMBOL"],
            "series": raw["SERIES"],
            "open": _num(raw["OPEN_PRICE"]),
            "high": _num(raw["HIGH_PRICE"]),
            "low": _num(raw["LOW_PRICE"]),
            "close": _num(raw["CLOSE_PRICE"]),
            "prev_close": _num(raw["PREV_CLOSE"]),
            "volume": _num(raw["TTL_TRD_QNTY"]),
            "turnover": _num(raw["TURNOVER_LACS"]) * 1e5,
            "trades": _num(raw["NO_OF_TRADES"]),
            "deliv_qty": _num(raw["DELIV_QTY"]),
            "deliv_pct": _num(raw["DELIV_PER"]),
            "isin": pd.Series([None] * len(raw), dtype="object"),
        })
    elif fmt == "udiff":
        eq = raw[(raw["Sgmt"] == "CM") & (raw["FinInstrmTp"] == "STK")]
        out = pd.DataFrame({
            "date": pd.to_datetime(eq["TradDt"], format="%Y-%m-%d"),
            "symbol": eq["TckrSymb"],
            "series": eq["SctySrs"],
            "open": _num(eq["OpnPric"]),
            "high": _num(eq["HghPric"]),
            "low": _num(eq["LwPric"]),
            "close": _num(eq["ClsPric"]),
            "prev_close": _num(eq["PrvsClsgPric"]),
            "volume": _num(eq["TtlTradgVol"]),
            "turnover": _num(eq["TtlTrfVal"]),
            "trades": _num(eq["TtlNbOfTxsExctd"]) if "TtlNbOfTxsExctd" in eq else np.nan,
            "deliv_qty": np.nan,
            "deliv_pct": np.nan,
            "isin": eq["ISIN"] if "ISIN" in eq else None,
        })
    else:  # legacy
        out = pd.DataFrame({
            "date": pd.to_datetime(raw["TIMESTAMP"], format="%d-%b-%Y"),
            "symbol": raw["SYMBOL"],
            "series": raw["SERIES"],
            "open": _num(raw["OPEN"]),
            "high": _num(raw["HIGH"]),
            "low": _num(raw["LOW"]),
            "close": _num(raw["CLOSE"]),
            "prev_close": _num(raw["PREVCLOSE"]),
            "volume": _num(raw["TOTTRDQTY"]),
            "turnover": _num(raw["TOTTRDVAL"]),
            "trades": _num(raw["TOTALTRADES"]) if "TOTALTRADES" in raw else np.nan,
            "deliv_qty": np.nan,
            "deliv_pct": np.nan,
            "isin": raw["ISIN"] if "ISIN" in raw else None,
        })
    out["format"] = fmt
    if out["date"].nunique() > 1:
        raise BhavcopyFormatError(f"bhavcopy spans several dates: {out['date'].unique()[:5]}")
    if keep_series is not None:
        out = out[out["series"].isin(list(keep_series))]
    out = out.dropna(subset=["close"]).reset_index(drop=True)
    out["date"] = out["date"].dt.normalize().astype("datetime64[ns]")
    return out[BHAV_COLUMNS]


# ---------------------------------------------------------------- download
def bhavcopy_urls(cfg: Config, d: date) -> list[tuple[str, str, str]]:
    """Candidate ``(format, url, cache_key)`` for a date, in the order to try."""
    nse = cfg["sources"]["nse"]
    urls = nse["urls"]
    mon = _MONTHS[d.month - 1]
    out = [(
        "full",
        urls["bhav_full"].format(ddmmyyyy=d.strftime("%d%m%Y")),
        f"bhavcopy/full/{d:%Y}/sec_bhavdata_full_{d:%d%m%Y}.csv",
    )]
    if d >= date.fromisoformat(str(nse["udiff_start_date"])):
        out.append((
            "udiff",
            urls["bhav_udiff"].format(yyyymmdd=d.strftime("%Y%m%d")),
            f"bhavcopy/udiff/{d:%Y}/BhavCopy_NSE_CM_{d:%Y%m%d}.csv.zip",
        ))
    if d <= date.fromisoformat(str(nse["legacy_end_date"])):
        out.append((
            "legacy",
            urls["bhav_legacy"].format(yyyy=d.year, MON=mon, dd=f"{d.day:02d}"),
            f"bhavcopy/legacy/{d:%Y}/cm{d:%d}{mon}{d:%Y}bhav.csv.zip",
        ))
    return out


def download_bhavcopy(cfg: Config, http: NSEHttp, d: date, primary_only: bool = False) -> Optional[pd.DataFrame]:
    """Download and parse one day's bhavcopy.

    Tries each format in order (only the first with ``primary_only``, used to probe
    weekends for special sessions). Returns ``None`` when every tried format 404s
    (the caller decides whether the date is a holiday). Other errors raise.

    A file whose own trading date differs from ``d`` is skipped (the next format is tried):
    NSE serves the previous session's file under non-session URLs (the Sunday
    sec_bhavdata_full_05012020 contains 2020-01-03) and has a few misfiled archives
    (sec_bhavdata_full_30092019 contains 2019-06-27).
    """
    keep = list(cfg["universe"]["keep_series"])
    urls = bhavcopy_urls(cfg, d)
    for fmt, url, key in (urls[:1] if primary_only else urls):
        try:
            content = http.fetch(url, cache_key=key)
        except NotFound:
            continue
        df = parse_bhavcopy(content, keep_series=keep)
        if not df.empty and pd.Timestamp(df["date"].iloc[0]).date() != d:
            # NSE archive error or a non-session URL: try the next format before giving up
            log.warning("%s bhavcopy for %s contains %s; trying the next format",
                        fmt, d, pd.Timestamp(df["date"].iloc[0]).date())
            continue
        return df
    return None


# ---------------------------------------------------------------- DataSource
class BhavcopySource(DataSource):
    """Builds stock histories from stored bhavcopy rows (used for delisted stocks).

    ``rows_loader(symbols, start, end)`` returns bhavcopy rows (``BHAV_COLUMNS``)
    for those symbols; ``actions_loader(symbol)`` returns that symbol's announced
    split/bonus actions (``ex_date``, ``ratio``).
    """

    name = "bhavcopy"

    def __init__(self, cfg: Config, rows_loader, actions_loader) -> None:
        self._cfg = cfg
        self._rows_loader = rows_loader
        self._actions_loader = actions_loader

    def fetch_ohlcv(self, symbols: list[str], start: date, end: date) -> dict[str, pd.DataFrame]:
        from swing.data.corporate_actions import adjust_from_bhavcopy

        rows = self._rows_loader(symbols, start, end)
        out: dict[str, pd.DataFrame] = {}
        if rows.empty:
            return out
        for sym, g in rows.groupby("symbol"):
            g = _one_row_per_day(g)
            out[str(sym)] = adjust_from_bhavcopy(g, self._actions_loader(str(sym)))
        return out

    def fetch_index(self, name: str, start: date, end: date) -> pd.DataFrame:
        raise NotImplementedError("bhavcopy does not carry index levels")


def _one_row_per_day(g: pd.DataFrame) -> pd.DataFrame:
    """A symbol can trade in EQ and BE on different days; keep one row per date
    (EQ preferred, then RR/IV for REITs/InvITs, then BE, then BZ)."""
    order = {"EQ": 0, "RR": 0, "IV": 0, "BE": 1, "BZ": 2}
    g = g.assign(_rank=g["series"].map(order).fillna(9))
    g = g.sort_values(["date", "_rank"]).drop_duplicates("date", keep="first")
    return g.drop(columns="_rank").reset_index(drop=True)
