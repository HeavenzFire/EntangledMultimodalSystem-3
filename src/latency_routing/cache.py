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
    estimated_bytes: int
    max_bytes: Optional[int]
    rejected_oversize: int


class RouteCache:
    """Thread-safe TTL/LRU cache with entry-count and optional byte-estimate bounds.

    Keys must be stable, non-sensitive routing metadata. The cache does not
    accept task payloads, prompts, credentials, or endpoint response bodies.
    Version fields are part of the key so policy/registry changes cannot reuse
    decisions made against an older routing configuration.

    estimated_bytes counts UTF-8 bytes in repr(key) + repr(value). It is a
    deterministic payload-size estimate, not process RSS or Python heap usage.
    """

    def __init__(
        self,
        max_entries: int = 512,
        ttl_seconds: float = 5.0,
        clock: Callable[[], float] = monotonic,
        max_bytes: Optional[int] = None,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        if max_bytes is not None and max_bytes < 1:
            raise ValueError("max_bytes must be >= 1 when provided")
        self.max_entries = int(max_entries)
        self.ttl_seconds = float(ttl_seconds)
        self.max_bytes = int(max_bytes) if max_bytes is not None else None
        self._clock = clock
        self._entries: OrderedDict[Hashable, tuple[float, Any, int]] = OrderedDict()
        self._lock = RLock()
        self._hits = self._misses = self._evictions = self._expirations = 0
        self._rejected_oversize = 0
        self._estimated_bytes = 0

    @staticmethod
    def _estimate_entry_bytes(key: Hashable, value: Any) -> int:
        return len(repr(key).encode("utf-8")) + len(repr(value).encode("utf-8"))

    def get(self, key: Hashable) -> Optional[Any]:
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            expires_at, value, weight = entry
            if expires_at <= now:
                del self._entries[key]
                self._estimated_bytes -= weight
                self._expirations += 1
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return value

    def put(self, key: Hashable, value: Any) -> None:
        weight = self._estimate_entry_bytes(key, value)
        with self._lock:
            if self.max_bytes is not None and weight > self.max_bytes:
                self._rejected_oversize += 1
                return
            self.prune_expired()
            previous = self._entries.pop(key, None)
            if previous is not None:
                self._estimated_bytes -= previous[2]
            self._entries[key] = (self._clock() + self.ttl_seconds, value, weight)
            self._entries.move_to_end(key)
            self._estimated_bytes += weight
            while len(self._entries) > self.max_entries or (
                self.max_bytes is not None and self._estimated_bytes > self.max_bytes
            ):
                _, (_, _, removed_weight) = self._entries.popitem(last=False)
                self._estimated_bytes -= removed_weight
                self._evictions += 1

    def prune_expired(self) -> int:
        """Remove expired cache entries; durable ledger records are never touched."""
        now = self._clock()
        with self._lock:
            expired = [
                key for key, (expires_at, _, _) in self._entries.items()
                if expires_at <= now
            ]
            for key in expired:
                _, _, weight = self._entries.pop(key)
                self._estimated_bytes -= weight
            self._expirations += len(expired)
            return len(expired)

    def invalidate(self, key: Optional[Hashable] = None) -> None:
        """Invalidate cached decisions only; never deletes files or ledger records."""
        with self._lock:
            if key is None:
                self._entries.clear()
                self._estimated_bytes = 0
            else:
                entry = self._entries.pop(key, None)
                if entry is not None:
                    self._estimated_bytes -= entry[2]

    def stats(self) -> RouteCacheStats:
        with self._lock:
            return RouteCacheStats(
                self._hits, self._misses, self._evictions, self._expirations,
                len(self._entries), self.max_entries, self._estimated_bytes,
                self.max_bytes, self._rejected_oversize,
            )
