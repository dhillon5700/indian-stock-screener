"""NSE trading calendar.

* History: the union of Nifty 50 index dates and stored bhavcopy dates
  (this also captures special sessions such as Muhurat trading).
* After the last known session: weekdays minus NSE holidays.
* The latest *completed* session respects the 16:30 IST rule, so a partial
  intraday bar is never treated as final.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Iterable, Optional

import pandas as pd

from swing.common.config import Config
from swing.common.timeutil import IST, parse_hhmm


class TradingCalendar:
    def __init__(self, sessions: Iterable[date], holidays: Iterable[date], cutoff: time) -> None:
        self._sessions = sorted(set(sessions))
        self._session_set = set(self._sessions)
        self._holidays = set(holidays)
        self._known_until: Optional[date] = self._sessions[-1] if self._sessions else None
        self.cutoff = cutoff

    @classmethod
    def from_store(cls, store, cfg: Config) -> "TradingCalendar":
        sessions: set[date] = set()
        nifty = store.read_index("nifty50")
        if nifty is not None and not nifty.empty:
            sessions |= {pd.Timestamp(x).date() for x in nifty["date"]}
        sessions |= store.bhavcopy_dates()
        cutoff = parse_hhmm(cfg["calendar"]["session_complete_after_ist"])
        return cls(sessions, store.holiday_dates(), cutoff)

    # ------------------------------------------------------------------
    @property
    def known_until(self) -> Optional[date]:
        return self._known_until

    def is_trading_day(self, d: date) -> bool:
        if self._known_until is not None and d <= self._known_until and self._sessions and d >= self._sessions[0]:
            return d in self._session_set
        return d.weekday() < 5 and d not in self._holidays

    def previous_session(self, d: date) -> date:
        x = d - timedelta(days=1)
        while not self.is_trading_day(x):
            x -= timedelta(days=1)
        return x

    def next_session(self, d: date) -> date:
        x = d + timedelta(days=1)
        while not self.is_trading_day(x):
            x += timedelta(days=1)
        return x

    def latest_completed_session(self, now: Optional[datetime] = None) -> date:
        """Latest session whose close is final (after the 16:30 IST cutoff)."""
        now = now.astimezone(IST) if now and now.tzinfo else (now.replace(tzinfo=IST) if now else datetime.now(IST))
        today = now.date()
        if self.is_trading_day(today) and now.timetz().replace(tzinfo=None) >= self.cutoff:
            return today
        return self.previous_session(today)

    def sessions_between(self, start: date, end: date) -> list[date]:
        """Trading sessions in ``[start, end]``."""
        out = []
        d = start
        while d <= end:
            if self.is_trading_day(d):
                out.append(d)
            d += timedelta(days=1)
        return out

    def add_sessions(self, d: date, n: int) -> date:
        x = d
        step = self.next_session if n >= 0 else self.previous_session
        for _ in range(abs(n)):
            x = step(x)
        return x
