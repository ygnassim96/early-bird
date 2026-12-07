"""HTTP fetching for feeds: timeouts, per-host rate limiting, retries with backoff.

fetch_feed() never raises. It returns a dict describing what happened, so one bad
feed can be recorded and skipped without touching the rest of the run.
"""
import random
import threading
import time
from urllib.parse import urlsplit

import requests

from . import config

ACCEPT = "application/rss+xml, application/atom+xml, application/xml, text/xml, */*;q=0.8"
MAX_ATTEMPTS = 3
BACKOFF_BASE = 1.5          # seconds; doubles each attempt
BACKOFF_CAP = 30            # never sleep longer than this inside one fetch
TIMEOUT = (8, 20)           # connect, read

# Minimum gap between two requests to the same host. Google News gets a slow lane:
# it answers 429 to bursts, and every Google News feed shares one host.
HOST_GAP = {"news.google.com": 1.2}
DEFAULT_GAP = 0.25


class HostLimiter:
    """Spaces requests to each host and lets a host be put on cooldown after a 429."""

    def __init__(self, gaps=None, default=DEFAULT_GAP, clock=time.monotonic, sleep=time.sleep):
        self._lock = threading.Lock()
        self._next = {}
        self.gaps = dict(HOST_GAP if gaps is None else gaps)
        self.default = default
        self._clock = clock
        self._sleep = sleep

    def wait(self, host):
        gap = self.gaps.get(host, self.default)
        with self._lock:
            now = self._clock()
            slot = max(now, self._next.get(host, 0.0))
            self._next[host] = slot + gap
        if slot > now:
            self._sleep(slot - now)

    def cooldown(self, host, seconds):
        with self._lock:
            self._next[host] = max(self._next.get(host, 0.0), self._clock() + seconds)


LIMITER = HostLimiter()


def http_kind(status: int) -> str:
    """Name the failure so reports can tell a blocked feed from a dead one."""
    if status == 200:
        return "ok"
    if status in (401, 402, 403, 451):   # 402 = paywall; never bypassed
        return "blocked"
    if status in (404, 410):
        return "gone"
    if status == 406:
        return "not_acceptable"
    if status == 429:
        return "rate_limited"
    if 500 <= status < 600:
        return "server_error"
    return "http_error"


def _retry_after(resp):
    try:
        return max(0.0, float(resp.headers.get("Retry-After", "")))
    except (TypeError, ValueError):
        return None


def fetch_feed(feed, limiter=None, get=None, sleep=time.sleep, max_attempts=MAX_ATTEMPTS):
    limiter = limiter or LIMITER
    get = get or requests.get
    out = {"status": None, "content": None, "kind": "internal", "error": None,
           "attempts": 0, "content_type": None, "elapsed": 0.0}
    t0 = time.monotonic()
    try:
        url = feed["url"]
        host = urlsplit(url).netloc.lower()
        headers = {"User-Agent": config.UA, "Accept": ACCEPT}
        for attempt in range(1, max_attempts + 1):
            out["attempts"] = attempt
            limiter.wait(host)
            delay = None
            try:
                r = get(url, headers=headers, timeout=TIMEOUT)
            except requests.Timeout:
                out.update(kind="timeout", error="timeout", status=None)
                delay = BACKOFF_BASE * 2 ** (attempt - 1)
            except requests.RequestException as e:
                out.update(kind="network", error=type(e).__name__, status=None)
                delay = BACKOFF_BASE * 2 ** (attempt - 1)
            else:
                status = r.status_code
                out["status"] = status
                out["content_type"] = r.headers.get("content-type")
                kind = http_kind(status)
                if kind == "ok":
                    out.update(kind="ok", error=None, content=r.content)
                    break
                out.update(kind=kind, error=f"HTTP {status}", content=None)
                if status == 406 and headers["Accept"] != "*/*":
                    headers["Accept"] = "*/*"       # some servers reject a long Accept list
                    continue
                if status == 429:
                    delay = _retry_after(r)
                    if delay is None:
                        delay = BACKOFF_BASE * 2 ** attempt
                    limiter.cooldown(host, min(delay, BACKOFF_CAP))
                elif kind == "server_error":
                    delay = BACKOFF_BASE * 2 ** (attempt - 1)
                else:
                    break                           # 403/404/410: retrying will not help
            if attempt == max_attempts or delay is None:
                break
            sleep(min(BACKOFF_CAP, delay) + random.uniform(0, 0.3))
    except Exception as e:                          # a fetch must never take the run down
        out.update(kind="internal", error=f"{type(e).__name__}: {e}"[:200], content=None)
    out["elapsed"] = round(time.monotonic() - t0, 2)
    return out
