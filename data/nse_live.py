"""Live NSE price scraper using NSE public JSON API."""
from __future__ import annotations

import time
from typing import Optional

import requests


_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
    "Origin": "https://www.nseindia.com",
}

_QUOTE_URL = "https://www.nseindia.com/api/quote-equity?symbol={symbol}"
_MARKET_STATUS_URL = "https://www.nseindia.com/api/marketStatus"


class NSELiveFetcher:
    def __init__(self) -> None:
        self._session: Optional[requests.Session] = None

    def _get_session(self) -> requests.Session:
        if self._session is None:
            s = requests.Session()
            s.headers.update(_HEADERS)
            try:
                # Must hit homepage to get cookies first
                s.get("https://www.nseindia.com/", timeout=10)
            except Exception:
                pass
            self._session = s
        return self._session

    def get_live_price(self, nse_symbol: str) -> Optional[float]:
        """Fetch current last price for a bare NSE symbol (e.g. 'RELIANCE')."""
        try:
            s = self._get_session()
            url = _QUOTE_URL.format(symbol=nse_symbol.upper())
            resp = s.get(url, timeout=10)
            if resp.status_code == 403:
                self._session = None  # Force cookie refresh on next call
                return None
            data = resp.json()
            return float(data["priceInfo"]["lastPrice"])
        except Exception:
            return None

    def get_live_prices_batch(
        self, nse_symbols: list[str], delay: float = 0.5
    ) -> dict[str, Optional[float]]:
        out: dict[str, Optional[float]] = {}
        for sym in nse_symbols:
            out[sym] = self.get_live_price(sym)
            time.sleep(delay)
        return out

    def get_market_status(self) -> dict:
        try:
            s = self._get_session()
            resp = s.get(_MARKET_STATUS_URL, timeout=10)
            return resp.json()
        except Exception:
            return {}

    def is_market_open(self) -> bool:
        status = self.get_market_status()
        try:
            for mkt in status.get("marketState", []):
                if "NSE" in mkt.get("market", "").upper():
                    return mkt.get("marketStatus", "").lower() == "open"
        except Exception:
            pass
        return False
