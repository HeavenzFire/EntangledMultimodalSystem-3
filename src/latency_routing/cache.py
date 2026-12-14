"""In-process route-decision cache; payloads and user content are never cached."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
from time import monotonic
from typing import Any, Callable, Hashable, Optional


@dataclass(frozen=True)
class RouteCacheStats:
    hits: int
    misses: int
    evictions: int
    expirations: int
    size: int
    max_entries: int


class RouteCache:
    """Thread-safe TTL/LRU cache for deterministic route decisions only.

    Keys must be stable, non-sensitive routing metadata. The cache does not
    accept task payloads, prompts, credentials, or endpoint response bodies.
    Version fields are part of the key so policy/registry changes cannot reuse
    decisions made against an older routing configuration.
    """

    def __init__(self, max_entries: int = 512, ttl_seconds: float = 5.0,
                 clock: Callable[[], float] = monotonic) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        self.max_entries = int(max_entries)
        self.ttl_seconds = float(ttl_seconds)
        self._clock = clock
        self._entries: OrderedDict[Hashable, tuple[float, Any]] = OrderedDict()
        self._lock = RLock()
        self._hits = self._misses = self._evictions = self._expirations = 0

    def get(self, key: Hashable) -> Optional[Any]:
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            expires_at, value = entry
            if expires_at <= now:
                del self._entries[key]
                self._expirations += 1
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return value

    def put(self, key: Hashable, value: Any) -> None:
        with self._lock:
            self._entries[key] = (self._clock() + self.ttl_seconds, value)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self._evictions += 1

    def invalidate(self, key: Optional[Hashable] = None) -> None:
        """Invalidate one decision or the complete cache; never deletes files."""
        with self._lock:
            if key is None:
                self._entries.clear()
            else:
                self._entries.pop(key, None)

    def stats(self) -> RouteCacheStats:
        with self._lock:
            return RouteCacheStats(self._hits, self._misses, self._evictions,
                                   self._expirations, len(self._entries), self.max_entries)
