"""Opt-in, dependency-free per-client rate limiting (token bucket).

Enable with ``SERVING_RATE_LIMIT``, e.g. ``60/minute``, ``5/second`` or
``1000/hour``. Each client gets a bucket of ``limit`` tokens that refills
continuously at ``limit / period``; a request spends one token, and an
empty bucket answers **429** with a ``Retry-After`` header and the shared
error envelope (``RATE_LIMITED``).

Clients are identified by their API key when one is sent (so a tenant's
quota follows the key, not the NAT it sits behind) and by client IP
otherwise. Behind a reverse proxy, run uvicorn with ``--proxy-headers``
and ``--forwarded-allow-ips`` so the IP is the real client's.

Memory is bounded: buckets live in an LRU of ``max_clients`` entries; a
client evicted for inactivity simply starts again with a full bucket.
"""
from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

_PERIODS = {"second": 1.0, "minute": 60.0, "hour": 3600.0, "day": 86400.0}
_SPEC_RE = re.compile(r"^\s*(\d+)\s*/\s*(second|minute|hour|day)s?\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class RateLimit:
    limit: int
    period_seconds: float

    @property
    def refill_per_second(self) -> float:
        return self.limit / self.period_seconds

    @classmethod
    def parse(cls, spec: str) -> "RateLimit":
        """``"60/minute"`` -> ``RateLimit(60, 60.0)``; raises ``ValueError``."""
        match = _SPEC_RE.match(spec or "")
        if not match or int(match.group(1)) < 1:
            raise ValueError(
                f"invalid rate limit {spec!r}: use '<count>/<second|minute|hour|day>', "
                "e.g. '60/minute'"
            )
        return cls(int(match.group(1)), _PERIODS[match.group(2).lower()])


class TokenBucketLimiter:
    """Thread-safe token buckets keyed by client identity."""

    def __init__(
        self,
        rate: RateLimit,
        max_clients: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_clients < 1:
            raise ValueError("max_clients must be >= 1")
        self.rate = rate
        self._max_clients = max_clients
        self._clock = clock
        self._lock = threading.Lock()
        # key -> (tokens, last_refill_timestamp); insertion order = LRU order
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def acquire(self, key: str) -> tuple[bool, float]:
        """Spend one token for ``key``.

        Returns ``(allowed, retry_after_seconds)``; ``retry_after`` is 0
        when allowed, otherwise the wait until one token is available.
        """
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.pop(key, (float(self.rate.limit), now))
            tokens = min(float(self.rate.limit), tokens + (now - last) * self.rate.refill_per_second)
            if tokens >= 1.0:
                allowed, retry_after = True, 0.0
                tokens -= 1.0
            else:
                allowed = False
                retry_after = (1.0 - tokens) / self.rate.refill_per_second
            self._buckets[key] = (tokens, now)  # most recently used goes last
            while len(self._buckets) > self._max_clients:
                self._buckets.popitem(last=False)
            return allowed, retry_after

    def __len__(self) -> int:
        return len(self._buckets)


def client_key(api_key: str | None, client_host: str | None) -> str:
    """Bucket identity: a digest of the API key if present, else the client IP.

    The key itself is never stored — only a short SHA-256 prefix.
    """
    if api_key:
        return "key:" + hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
    return "ip:" + (client_host or "unknown")


def retry_after_header(seconds: float) -> str:
    """Retry-After is whole seconds (RFC 9110); never advertise 0."""
    return str(max(1, math.ceil(seconds)))
