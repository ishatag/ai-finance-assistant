"""A tiny in-memory cache whose entries expire (TTL = time to live).

Why: market data changes slowly relative to how often users ask. Re-using a 5-minute-old
answer is faster, free, and keeps us under the API's rate limit.
"""

import time
from typing import Any, Callable


class TTLCache:
    def __init__(self, ttl_seconds: float, clock: Callable[[], float] = time.monotonic):
        self._ttl = ttl_seconds
        self._clock = clock  # injectable so tests can fake time
        self._store: dict[str, tuple[Any, float]] = {}

    def get(self, key: str) -> Any | None:
        item = self._store.get(key)
        if item is None:
            return None
        value, expires_at = item
        if self._clock() >= expires_at:
            del self._store[key]  # expired: forget it
            return None
        return value

    def set(self, key: str, value: Any) -> None:
        self._store[key] = (value, self._clock() + self._ttl)

    def clear(self) -> None:
        self._store.clear()
