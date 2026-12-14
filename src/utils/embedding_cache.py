"""Bounded, deterministic embedding cache.

Author: Zachary Dakota Hulse
OPT#19 — Caching / embedding-cache.
Dependency-free; safe for concurrent callers in one Python process.
"""

from __future__ import annotations

import hashlib
import math
import threading
import time
import unicodedata
from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple


Embedding = Tuple[float, ...]


@dataclass(frozen=True)
class CacheStats:
    hits: int
    misses: int
    evictions: int
    expirations: int
    coalesced: int
    computations: int
    failures: int
    entries: int
    in_flight: int


class EmbeddingCache:
    """TTL/LRU cache with model-version isolation and per-key single-flight.

    Keys include model name, model version, and NFKC/whitespace-normalized
    input. Input case is preserved because case may affect embeddings.
    Values are immutable float tuples. Exceptions are never cached.
    """

    def __init__(
        self,
        max_entries: int = 1024,
        ttl_seconds: float = 300.0,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be finite and > 0")
        self.max_entries = int(max_entries)
        self.ttl_seconds = float(ttl_seconds)
        self._clock = clock or time.monotonic
        self._lock = threading.RLock()
        self._entries = OrderedDict()
        self._key_models: Dict[str, str] = {}
        self._in_flight: Dict[str, Future] = {}
        self._flight_models: Dict[str, str] = {}
        self._model_epochs: Dict[str, int] = {}
        self._global_epoch = 0
        self._hits = self._misses = self._evictions = 0
        self._expirations = self._coalesced = 0
        self._computations = self._failures = 0

    @staticmethod
    def normalize_input(text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("embedding input must be str")
        return " ".join(unicodedata.normalize("NFKC", text).split())

    @classmethod
    def make_key(cls, model: str, model_version: str, text: str) -> str:
        if not model or not model_version:
            raise ValueError("model and model_version must be non-empty")
        parts = (
            model.encode("utf-8"),
            model_version.encode("utf-8"),
            cls.normalize_input(text).encode("utf-8"),
        )
        digest = hashlib.sha256()
        for part in parts:
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
        return digest.hexdigest()

    def _purge_expired(self, now: float) -> None:
        expired = [
            key for key, (deadline, _) in self._entries.items()
            if deadline <= now
        ]
        for key in expired:
            del self._entries[key]
            self._key_models.pop(key, None)
            self._expirations += 1

    def _store(self, key: str, model: str, value: Embedding) -> None:
        self._entries[key] = (self._clock() + self.ttl_seconds, value)
        self._key_models[key] = model
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            evicted, _ = self._entries.popitem(last=False)
            self._key_models.pop(evicted, None)
            self._evictions += 1

    @staticmethod
    def _coerce_embedding(embedding) -> Embedding:
        value = tuple(float(component) for component in embedding)
        if not value or not all(math.isfinite(component) for component in value):
            raise ValueError("embedding must contain finite numeric components")
        return value

    def get(self, model: str, model_version: str, text: str) -> Optional[Embedding]:
        key = self.make_key(model, model_version, text)
        with self._lock:
            self._purge_expired(self._clock())
            item = self._entries.get(key)
            if item is None:
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return item[1]

    def set(self, model: str, model_version: str, text: str,
            embedding) -> Embedding:
        key = self.make_key(model, model_version, text)
        value = self._coerce_embedding(embedding)
        with self._lock:
            self._purge_expired(self._clock())
            self._store(key, model, value)
        return value

    def get_or_compute(
        self, model: str, model_version: str, text: str,
        compute: Callable[[], object],
    ) -> Embedding:
        """Return cached data or compute once for concurrent identical misses."""
        key = self.make_key(model, model_version, text)
        with self._lock:
            self._purge_expired(self._clock())
            item = self._entries.get(key)
            if item is not None:
                self._entries.move_to_end(key)
                self._hits += 1
                return item[1]
            future = self._in_flight.get(key)
            if future is not None:
                self._coalesced += 1
                leader = False
                epoch = None
            else:
                self._misses += 1
                self._computations += 1
                future = Future()
                self._in_flight[key] = future
                self._flight_models[key] = model
                leader = True
                epoch = (self._global_epoch, self._model_epochs.get(model, 0))

        if not leader:
            return future.result()

        try:
            value = self._coerce_embedding(compute())
            with self._lock:
                current_epoch = (
                    self._global_epoch, self._model_epochs.get(model, 0)
                )
                if current_epoch == epoch:
                    self._store(key, model, value)
                future.set_result(value)
            return value
        except BaseException as exc:
            with self._lock:
                self._failures += 1
                future.set_exception(exc)
            raise
        finally:
            with self._lock:
                if self._in_flight.get(key) is future:
                    del self._in_flight[key]
                    self._flight_models.pop(key, None)

    def invalidate(self, model: Optional[str] = None) -> int:
        """Invalidate entries and detach old in-flight work from future callers.

        Existing waiters may receive the result of work already underway, but
        new callers start a fresh computation and old work cannot repopulate.
        """
        with self._lock:
            if model is None:
                removed = len(self._entries)
                self._entries.clear()
                self._key_models.clear()
                self._global_epoch += 1
                self._in_flight.clear()
                self._flight_models.clear()
                return removed
            removed = 0
            for key, owner in list(self._key_models.items()):
                if owner == model:
                    self._entries.pop(key, None)
                    self._key_models.pop(key, None)
                    removed += 1
            self._model_epochs[model] = self._model_epochs.get(model, 0) + 1
            for key, owner in list(self._flight_models.items()):
                if owner == model:
                    self._in_flight.pop(key, None)
                    self._flight_models.pop(key, None)
            return removed

    def stats(self) -> CacheStats:
        with self._lock:
            self._purge_expired(self._clock())
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                expirations=self._expirations,
                coalesced=self._coalesced,
                computations=self._computations,
                failures=self._failures,
                entries=len(self._entries),
                in_flight=len(self._in_flight),
            )
