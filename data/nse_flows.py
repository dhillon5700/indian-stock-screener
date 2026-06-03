"""FII/DII institutional flow data from NSE public API."""
from __future__ import annotations

from typing import Optional

import pandas as pd
import requests

from data.cache import CacheManager


_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
    "Referer": "https://www.nseindia.com/",
}

_FII_DII_URL = "https://www.nseindia.com/api/fiidiiTradeReact"


class NSEFlows:
    def __init__(self, cache: CacheManager, ttl_hours: float = 2.0) -> None:
        self.cache = cache
        self.ttl_hours = ttl_hours
        self._session: Optional[requests.Session] = None

    def _get_session(self) -> requests.Session:
        if self._session is None:
            s = requests.Session()
            s.headers.update(_HEADERS)
            try:
                s.get("https://www.nseindia.com/", timeout=10)
            except Exception:
                pass
            self._session = s
        return s

    def get_recent_flows(self, days: int = 10) -> pd.DataFrame:
        key = CacheManager.make_key("fii_dii_flows", str(days))
        cached = self.cache.get(key, self.ttl_hours)
        if cached is not None:
            return cached

        df = self._fetch_flows()
        if df is not None and not df.empty:
            self.cache.set(key, df, self.ttl_hours)
            return df
        return pd.DataFrame()

    def _fetch_flows(self) -> Optional[pd.DataFrame]:
        try:
            s = self._get_session()
            resp = s.get(_FII_DII_URL, timeout=15)
            if resp.status_code != 200:
                return None
            data = resp.json()
            if not isinstance(data, list):
                return None

            rows = []
            for item in data:
                try:
                    rows.append({
                        "date": pd.to_datetime(item.get("date") or item.get("Date")),
                        "fii_net_buy": float(str(item.get("fiiBuySell") or 0).replace(",", "")),
                        "dii_net_buy": float(str(item.get("diiBuySell") or 0).replace(",", "")),
                        "fii_buy": float(str(item.get("fiiBuy") or 0).replace(",", "")),
                        "fii_sell": float(str(item.get("fiiSell") or 0).replace(",", "")),
                        "dii_buy": float(str(item.get("diiBuy") or 0).replace(",", "")),
                        "dii_sell": float(str(item.get("diiSell") or 0).replace(",", "")),
                    })
                except Exception:
                    continue

            if not rows:
                return None
            df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
            return df
        except Exception:
            return None

    def get_flow_trend(self, days: int = 5) -> str:
        """Returns 'Positive', 'Neutral', or 'Negative' based on recent FII+DII net."""
        df = self.get_recent_flows(days)
        if df.empty:
            return "Neutral"
        recent = df.tail(days)
        fii_net = recent["fii_net_buy"].sum()
        dii_net = recent["dii_net_buy"].sum()
        combined = fii_net + dii_net
        if combined > 0:
            return "Positive"
        elif combined < 0:
            return "Negative"
        return "Neutral"
