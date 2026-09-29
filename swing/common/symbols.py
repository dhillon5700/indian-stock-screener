"""Symbol helpers: NSE <-> Yahoo tickers and filesystem-safe file names."""
from __future__ import annotations

from urllib.parse import quote, unquote


def normalize_symbol(symbol: str) -> str:
    """Upper-case an NSE symbol and strip an optional ``.NS`` suffix."""
    s = symbol.strip().upper()
    return s[:-3] if s.endswith(".NS") else s


def to_yahoo(symbol: str, suffix: str) -> str:
    return f"{normalize_symbol(symbol)}{suffix}"


def from_yahoo(ticker: str, suffix: str) -> str:
    t = ticker.strip().upper()
    return t[: -len(suffix)] if t.endswith(suffix.upper()) else t


def symbol_to_filename(symbol: str) -> str:
    """URL-encode a symbol for use as a file name (``M&M`` -> ``M%26M``)."""
    return quote(symbol, safe="-_.")


def filename_to_symbol(name: str) -> str:
    return unquote(name)
