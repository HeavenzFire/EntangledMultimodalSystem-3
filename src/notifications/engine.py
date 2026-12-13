"""Deterministic, privacy-preserving attention and notification policy engine.

The module is deliberately transport-agnostic: it decides whether a notification
may interrupt, should enter a digest, or must be suppressed. Delivery adapters
belong outside this package. No network, telemetry, or background threads.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from enum import Enum, IntEnum
from math import isfinite
from threading import RLock
from typing import Deque, Iterable, Mapping
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


class NotificationPriority(IntEnum):
    CRITICAL = 0
    HIGH = 1
    NORMAL = 2
    LOW = 3
    BULK = 4


class NotificationStatus(str, Enum):
    INTERRUPT = "interrupt"
    DIGEST = "digest"
    SUPPRESSED = "suppressed"


@dataclass(frozen=True, slots=True)
class Notification:
    """A notification plus stable identifiers used for deduplication."""

    notification_id: str
    source: str
    title: str
    body: str = ""
    priority: NotificationPriority = NotificationPriority.NORMAL
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    dedupe_key: str | None = None
    cost_units: float | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.notification_id.strip() or not self.source.strip():
            raise ValueError("notification_id and source must be non-empty")
        _require_aware(self.created_at, "created_at")
        if self.cost_units is not None and (not isfinite(self.cost_units) or self.cost_units < 0):
            raise ValueError("cost_units must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class QuietHours:
    """Local wall-clock quiet interval; supports intervals crossing midnight."""

    start: time
    end: time
    timezone_name: str = "UTC"
    enabled: bool = True
    allow_critical: bool = True

    def __post_init__(self) -> None:
        try:
            ZoneInfo(self.timezone_name)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"unknown timezone: {self.timezone_name}") from exc
        if self.start.tzinfo is not None or self.end.tzinfo is not None:
            raise ValueError("quiet-hour boundaries must be naive wall-clock times")

    def contains(self, instant: datetime) -> bool:
        _require_aware(instant, "instant")
        if not self.enabled or self.start == self.end:
            return False
        local = instant.astimezone(ZoneInfo(self.timezone_name)).time().replace(tzinfo=None)
        if self.start < self.end:
            return self.start <= local < self.end
        return local >= self.start or local < self.end


@dataclass(frozen=True, slots=True)
class Decision:
    status: NotificationStatus
    reason: str
    interruption_cost: float = 0.0


@dataclass(frozen=True, slots=True)
class NotificationResult:
    notification: Notification
    decision: Decision


@dataclass(frozen=True, slots=True)
class DigestBatch:
    items: tuple[Notification, ...]
    created_at: datetime
    window_started_at: datetime

    @property
    def count(self) -> int:
        return len(self.items)


class SpamGuard:
    """Bounded in-memory dedupe and per-source burst limiter.

    Calls are atomic. The guard stores identifiers/timestamps only; callers can
    choose opaque dedupe keys to avoid retaining message content.
    """

    def __init__(
        self,
        *,
        duplicate_cooldown: timedelta = timedelta(minutes=15),
        burst_limit: int = 12,
        burst_window: timedelta = timedelta(minutes=5),
        max_keys: int = 20_000,
    ) -> None:
        if duplicate_cooldown < timedelta(0) or burst_window <= timedelta(0):
            raise ValueError("cooldowns must be non-negative and burst_window positive")
        if burst_limit < 1 or max_keys < 1:
            raise ValueError("burst_limit and max_keys must be positive")
        self.duplicate_cooldown = duplicate_cooldown
        self.burst_limit = burst_limit
        self.burst_window = burst_window
        self.max_keys = max_keys
        self._seen: dict[tuple[str, str], datetime] = {}
        self._events: dict[str, Deque[datetime]] = defaultdict(deque)
        self._lock = RLock()

    def check_and_record(self, item: Notification, now: datetime) -> Decision | None:
        _require_aware(now, "now")
        with self._lock:
            self._prune(now)
            key = item.dedupe_key
            if key:
                compound = (item.source, key)
                previous = self._seen.get(compound)
                if previous is not None and now - previous < self.duplicate_cooldown:
                    return Decision(NotificationStatus.SUPPRESSED, "duplicate_cooldown")
                self._seen[compound] = now
                if len(self._seen) > self.max_keys:
                    oldest = min(self._seen, key=self._seen.get)  # bounded eviction
                    del self._seen[oldest]

            events = self._events[item.source]
            if len(events) >= self.burst_limit:
                return Decision(NotificationStatus.SUPPRESSED, "source_burst_limit")
            events.append(now)
            return None

    def _prune(self, now: datetime) -> None:
        cutoff = now - max(self.duplicate_cooldown, self.burst_window)
        self._seen = {key: stamp for key, stamp in self._seen.items() if stamp >= cutoff}
        for source in tuple(self._events):
            events = self._events[source]
            while events and events[0] <= now - self.burst_window:
                events.popleft()
            if not events:
                del self._events[source]


class InterruptionLedger:
    """Tracks interruption cost against a rolling UTC-day budget."""

    DEFAULT_COSTS = {
        NotificationPriority.CRITICAL: 0.0,
        NotificationPriority.HIGH: 1.0,
        NotificationPriority.NORMAL: 2.0,
        NotificationPriority.LOW: 3.0,
        NotificationPriority.BULK: 4.0,
    }

    def __init__(
        self,
        daily_budget: float = 24.0,
        costs: Mapping[NotificationPriority, float] | None = None,
    ) -> None:
        if not isfinite(daily_budget) or daily_budget < 0:
            raise ValueError("daily_budget must be finite and non-negative")
        self.daily_budget = float(daily_budget)
        self.costs = dict(self.DEFAULT_COSTS)
        if costs is not None:
            self.costs.update(costs)
        if any(not isfinite(value) or value < 0 for value in self.costs.values()):
            raise ValueError("interruption costs must be finite and non-negative")
        self._events: Deque[tuple[datetime, float]] = deque()
        self._spent = 0.0
        self._day = None
        self._lock = RLock()

    def cost_for(self, item: Notification) -> float:
        return float(item.cost_units if item.cost_units is not None else self.costs[item.priority])

    def reserve(self, item: Notification, now: datetime) -> Decision:
        _require_aware(now, "now")
        cost = self.cost_for(item)
        with self._lock:
            self._roll_day(now)
            if self._spent + cost > self.daily_budget:
                return Decision(NotificationStatus.DIGEST, "interruption_budget_exhausted", cost)
            self._spent += cost
            self._events.append((now, cost))
            return Decision(NotificationStatus.INTERRUPT, "budget_reserved", cost)

    @property
    def spent(self) -> float:
        with self._lock:
            return self._spent

    def _roll_day(self, now: datetime) -> None:
        day = now.astimezone(timezone.utc).date()
        if day != self._day:
            self._day = day
            self._spent = 0.0
            self._events.clear()


class DigestQueue:
    """Deterministic digest batching with age and capacity flush conditions."""

    def __init__(
        self,
        interval: timedelta = timedelta(hours=1),
        max_items: int = 50,
    ) -> None:
        if interval <= timedelta(0) or max_items < 1:
            raise ValueError("interval and max_items must be positive")
        self.interval = interval
        self.max_items = max_items
        self._items: list[Notification] = []
        self._window_started_at: datetime | None = None
        self._lock = RLock()

    def add(self, item: Notification, now: datetime) -> DigestBatch | None:
        _require_aware(now, "now")
        with self._lock:
            if self._window_started_at is None:
                self._window_started_at = now
            self._items.append(item)
            if len(self._items) >= self.max_items:
                return self._flush(now)
            return None

    def flush_if_due(self, now: datetime) -> DigestBatch | None:
        _require_aware(now, "now")
        with self._lock:
            if not self._items or self._window_started_at is None:
                return None
            if now - self._window_started_at >= self.interval:
                return self._flush(now)
            return None

    def flush(self, now: datetime) -> DigestBatch | None:
        _require_aware(now, "now")
        with self._lock:
            return self._flush(now) if self._items else None

    def _flush(self, now: datetime) -> DigestBatch:
        assert self._window_started_at is not None
        batch = DigestBatch(tuple(self._items), now, self._window_started_at)
        self._items = []
        self._window_started_at = None
        return batch

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


class AttentionManager:
    """Composes spam protection, quiet hours, batching, and cost accounting."""

    def __init__(
        self,
        *,
        quiet_hours: QuietHours | None = None,
        digest: DigestQueue | None = None,
        spam_guard: SpamGuard | None = None,
        ledger: InterruptionLedger | None = None,
        digest_priorities: Iterable[NotificationPriority] = (
            NotificationPriority.LOW,
            NotificationPriority.BULK,
        ),
    ) -> None:
        self.quiet_hours = quiet_hours
        self.digest = digest or DigestQueue()
        self.spam_guard = spam_guard or SpamGuard()
        self.ledger = ledger or InterruptionLedger()
        self.digest_priorities = frozenset(digest_priorities)

    def submit(self, item: Notification, now: datetime | None = None) -> NotificationResult:
        instant = now or datetime.now(timezone.utc)
        _require_aware(instant, "now")

        spam_decision = self.spam_guard.check_and_record(item, instant)
        if spam_decision is not None:
            return NotificationResult(item, spam_decision)

        quiet = self.quiet_hours
        if quiet and quiet.contains(instant):
            if not (item.priority == NotificationPriority.CRITICAL and quiet.allow_critical):
                self.digest.add(item, instant)
                return NotificationResult(
                    item, Decision(NotificationStatus.DIGEST, "quiet_hours")
                )

        if item.priority in self.digest_priorities:
            self.digest.add(item, instant)
            return NotificationResult(item, Decision(NotificationStatus.DIGEST, "priority_batched"))

        budget_decision = self.ledger.reserve(item, instant)
        if budget_decision.status == NotificationStatus.DIGEST:
            self.digest.add(item, instant)
        return NotificationResult(item, budget_decision)

    def flush_digest(self, now: datetime | None = None) -> DigestBatch | None:
        return self.digest.flush(now or datetime.now(timezone.utc))


def _require_aware(value: datetime, name: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
