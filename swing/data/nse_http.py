"""HTTP access to NSE archives and the www.nseindia.com JSON API.

* Throttles every request (``sources.nse.throttle_seconds``).
* Warms up cookies by loading the home page before the first ``/api/`` call,
  and once more after a 401/403.
* Retries transient failures with backoff; a 404 raises :class:`NotFound`
  immediately (callers decide whether that means "holiday").
* Caches raw bodies under ``storage/raw`` when given a ``cache_key``, so a
  rerun never downloads the same archive file twice.

The network layer is a :class:`Transport`, so tests inject a fake one.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable, Optional, Protocol

from swing.common.config import Config

log = logging.getLogger("swing.data.nse_http")


class NotFound(Exception):
    """HTTP 404 from NSE."""


class SourceError(Exception):
    """A data source failed after all retries."""


class Transport(Protocol):
    def get(self, url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes]:
        """Return ``(status_code, body)``. Raise on connection errors."""


class RequestsTransport:
    """Real transport: one ``requests.Session`` so NSE cookies persist."""

    def __init__(self) -> None:
        import requests

        self._session = requests.Session()

    def get(self, url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes]:
        resp = self._session.get(url, headers=headers, timeout=timeout)
        return resp.status_code, resp.content

    def reset(self) -> None:
        self._session.cookies.clear()


class NSEHttp:
    def __init__(
        self,
        cfg: Config,
        transport: Optional[Transport] = None,
        raw_cache_dir: Optional[Path] = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        nse = cfg["sources"]["nse"]
        self._throttle = float(nse["throttle_seconds"])
        self._timeout = float(nse["timeout_seconds"])
        self._retries = int(nse["max_retries"])
        self._backoff = [float(x) for x in nse["backoff_seconds"]]
        self._home = nse["home_url"]
        self._ua = nse["user_agent"]
        self._transport = transport or RequestsTransport()
        self._raw_dir = raw_cache_dir if raw_cache_dir is not None else cfg.path("paths.raw_cache_dir")
        self._sleep = sleep
        self._last_request = 0.0
        self._warmed = False
        self.requests_made = 0

    # ------------------------------------------------------------------
    def _headers(self, api: bool) -> dict[str, str]:
        h = {
            "User-Agent": self._ua,
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": self._home,
        }
        h["Accept"] = "application/json, text/plain, */*" if api else "*/*"
        return h

    def _wait(self) -> None:
        elapsed = time.monotonic() - self._last_request
        if elapsed < self._throttle:
            self._sleep(self._throttle - elapsed)
        self._last_request = time.monotonic()

    def _raw_get(self, url: str, api: bool) -> tuple[int, bytes]:
        self._wait()
        self.requests_made += 1
        return self._transport.get(url, self._headers(api), self._timeout)

    def _warm_up(self) -> None:
        try:
            self._raw_get(self._home, api=False)
        except Exception as exc:  # warm-up is best effort; the real call reports failure
            log.warning("NSE home page warm-up failed: %s", exc)
        self._warmed = True

    # ------------------------------------------------------------------
    def cache_path(self, cache_key: str) -> Path:
        return self._raw_dir / cache_key

    def is_cached(self, cache_key: str) -> bool:
        return self.cache_path(cache_key).exists()

    def fetch(self, url: str, cache_key: Optional[str] = None, api: bool = False) -> bytes:
        """GET ``url``; raise :class:`NotFound` on 404, :class:`SourceError` after retries."""
        if cache_key:
            cached = self.cache_path(cache_key)
            if cached.exists():
                return cached.read_bytes()
        if api and not self._warmed:
            self._warm_up()

        last_err: str = ""
        rewarmed = False
        for attempt in range(self._retries + 1):
            try:
                status, body = self._raw_get(url, api)
            except Exception as exc:
                status, body, last_err = -1, b"", f"{type(exc).__name__}: {exc}"
            if status == 200:
                if cache_key:
                    self._write_cache(cache_key, body)
                return body
            if status == 404:
                raise NotFound(url)
            if status in (401, 403) and api and not rewarmed:
                reset = getattr(self._transport, "reset", None)
                if reset:
                    reset()
                self._warm_up()
                rewarmed = True
                continue
            if status != -1:
                last_err = f"HTTP {status}"
            if attempt < self._retries:
                wait = self._backoff[min(attempt, len(self._backoff) - 1)]
                log.info("retrying %s in %.0fs (%s)", url, wait, last_err)
                self._sleep(wait)
        raise SourceError(f"{url}: {last_err}")

    def _write_cache(self, cache_key: str, body: bytes) -> None:
        path = self.cache_path(cache_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(body)
        tmp.replace(path)
