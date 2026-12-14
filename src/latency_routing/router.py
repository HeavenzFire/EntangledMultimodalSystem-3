"""Deterministic route selection with safe cache-key construction."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from .cache import RouteCache


@dataclass(frozen=True)
class RouteCandidate:
    name: str
    capabilities: frozenset[str]
    priority: int = 0
    healthy: bool = True


@dataclass(frozen=True)
class Route:
    name: str
    cached: bool = False


class RouteSelector:
    """Selects a healthy compatible route; cache contains only route names."""

    def __init__(self, candidates: Iterable[RouteCandidate], cache: Optional[RouteCache] = None,
                 policy_version: str = "1", registry_version: str = "1",
                 fallback_name: str = "local-fallback") -> None:
        self._candidates = tuple(candidates)
        self.cache = cache or RouteCache()
        self.policy_version = policy_version
        self.registry_version = registry_version
        self.fallback_name = fallback_name
        self._by_name = {candidate.name: candidate for candidate in self._candidates}

    @staticmethod
    def _normalize(values: Iterable[str]) -> tuple[str, ...]:
        return tuple(sorted({str(value).strip().lower() for value in values if str(value).strip()}))

    def _key(self, task_type: str, modalities: Iterable[str], required: Iterable[str]) -> tuple:
        # Explicit allowlist only: no prompt, payload, identity, or credential fields.
        return (str(task_type).strip().lower(), self._normalize(modalities),
                self._normalize(required), self.policy_version, self.registry_version)

    def select(self, task_type: str, modalities: Iterable[str] = (),
               required: Iterable[str] = ()) -> Route:
        key = self._key(task_type, modalities, required)
        cached_name = self.cache.get(key)
        if cached_name is not None:
            candidate = self._by_name.get(cached_name)
            # Health/capability checks are repeated on every hit to prevent stale execution.
            if candidate and candidate.healthy and set(key[2]).issubset(candidate.capabilities):
                return Route(candidate.name, cached=True)
            self.cache.invalidate(key)

        needed = set(key[2])
        eligible = [c for c in self._candidates if c.healthy and needed.issubset(c.capabilities)]
        eligible.sort(key=lambda c: (-c.priority, c.name))
        chosen = eligible[0].name if eligible else self.fallback_name
        self.cache.put(key, chosen)
        return Route(chosen, cached=False)

    def select_uncached(self, task_type: str, modalities: Iterable[str] = (),
                        required: Iterable[str] = ()) -> Route:
        """Reference path without cache access, used for fair baseline measurement."""
        key = self._key(task_type, modalities, required)
        needed = set(key[2])
        eligible = [c for c in self._candidates if c.healthy and needed.issubset(c.capabilities)]
        eligible.sort(key=lambda c: (-c.priority, c.name))
        return Route(eligible[0].name if eligible else self.fallback_name, cached=False)

    def replace_registry(self, candidates: Iterable[RouteCandidate], version: str) -> None:
        self._candidates = tuple(candidates)
        self._by_name = {candidate.name: candidate for candidate in self._candidates}
        self.registry_version = str(version)
        # Old entries are unreachable by versioned keys; clear to bound stale memory.
        self.cache.invalidate()
