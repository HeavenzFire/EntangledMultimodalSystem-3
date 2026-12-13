"""Immutable domain models for routines and their execution records."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date, datetime, time
from typing import Literal, Optional, Tuple

Frequency = Literal["once", "daily", "weekly"]
RunStatus = Literal["due", "deferred", "missed", "completed", "skipped"]

@dataclass(frozen=True)
class Schedule:
    local_time: time
    frequency: Frequency = "daily"
    weekdays: Tuple[int, ...] = ()
    start_date: Optional[date] = None

    def __post_init__(self) -> None:
        if self.local_time.tzinfo is not None:
            raise ValueError("local_time must be a naive wall-clock time")
        if self.frequency not in ("once", "daily", "weekly"):
            raise ValueError("frequency must be once, daily, or weekly")
        if self.frequency == "weekly" and not self.weekdays:
            raise ValueError("weekly schedules require at least one weekday")
        if self.frequency == "once" and self.start_date is None:
            raise ValueError("one-time schedules require start_date")
        if any(day < 0 or day > 6 for day in self.weekdays):
            raise ValueError("weekdays must be integers from 0 (Monday) to 6 (Sunday)")
        if len(set(self.weekdays)) != len(self.weekdays):
            raise ValueError("weekdays must not contain duplicates")

@dataclass(frozen=True)
class Routine:
    id: str
    name: str
    timezone: str
    schedule: Schedule
    enabled: bool = True
    quiet_start: Optional[time] = None
    quiet_end: Optional[time] = None
    catch_up: Literal["latest", "skip"] = "latest"
    misfire_grace_seconds: int = 86400
    payload: str = ""

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.name.strip():
            raise ValueError("routine id and name are required")
        if (self.quiet_start is None) != (self.quiet_end is None):
            raise ValueError("quiet_start and quiet_end must be set together")
        if self.quiet_start and (self.quiet_start.tzinfo or self.quiet_end.tzinfo):
            raise ValueError("quiet hours must be naive local wall-clock times")
        if self.catch_up not in ("latest", "skip"):
            raise ValueError("catch_up must be latest or skip")
        if self.misfire_grace_seconds < 0:
            raise ValueError("misfire_grace_seconds cannot be negative")

@dataclass(frozen=True)
class RoutineRun:
    routine_id: str
    scheduled_for: datetime
    deliver_at: datetime
    status: RunStatus
    reason: str = ""
    idempotency_key: str = field(default="")
