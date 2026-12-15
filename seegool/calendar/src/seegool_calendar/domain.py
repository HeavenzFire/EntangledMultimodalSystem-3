"""Minimal local-first calendar domain model.

Created by Zachary Dakota Hulse.
Worker W07 — Calendar.

This module has no network, telemetry, UI, or persistence dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


class CalendarValidationError(ValueError):
    """Raised when an event violates calendar domain invariants."""


def _utc_instant(local_value: datetime, timezone_id: str, fold: int) -> datetime:
    if local_value.tzinfo is not None:
        raise CalendarValidationError("Local wall-clock values must be timezone-naive.")
    if fold not in (0, 1):
        raise CalendarValidationError("fold must be 0 or 1.")
    try:
        zone = ZoneInfo(timezone_id)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise CalendarValidationError(f"Unknown IANA timezone: {timezone_id}") from exc

    candidate = local_value.replace(tzinfo=zone, fold=fold)
    instant = candidate.astimezone(timezone.utc)
    round_trip = instant.astimezone(zone).replace(tzinfo=None)
    if round_trip != local_value:
        raise CalendarValidationError(
            f"{local_value.isoformat()} does not exist in {timezone_id}."
        )
    return instant


@dataclass(frozen=True, slots=True)
class CalendarEvent:
    """A calendar event retaining its original local wall-clock semantics."""

    event_id: str
    calendar_id: str
    title: str
    starts_local: datetime
    ends_local: datetime
    timezone_id: str
    start_fold: int = 0
    end_fold: int = 0
    recurrence_rule: str | None = None
    description: str = ""
    version: int = 1

    def __post_init__(self) -> None:
        if not self.event_id.strip() or not self.calendar_id.strip():
            raise CalendarValidationError("event_id and calendar_id are required.")
        if not self.title.strip():
            raise CalendarValidationError("title is required.")
        if self.version < 1:
            raise CalendarValidationError("version must be positive.")

        start = _utc_instant(self.starts_local, self.timezone_id, self.start_fold)
        end = _utc_instant(self.ends_local, self.timezone_id, self.end_fold)
        if end <= start:
            raise CalendarValidationError("Event end must be after event start.")

    @property
    def starts_at_utc(self) -> datetime:
        return _utc_instant(self.starts_local, self.timezone_id, self.start_fold)

    @property
    def ends_at_utc(self) -> datetime:
        return _utc_instant(self.ends_local, self.timezone_id, self.end_fold)
