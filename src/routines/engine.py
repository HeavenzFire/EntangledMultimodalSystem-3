"""Deterministic scheduling, DST resolution, quiet-hour deferral and recovery."""
from __future__ import annotations
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from typing import Optional
from .models import Routine, RoutineRun
from .store import SQLiteRoutineStore

UTC = timezone.utc

class RoutineEngine:
    def __init__(self, store: SQLiteRoutineStore) -> None:
        self.store = store

    @staticmethod
    def _zone(name: str) -> ZoneInfo:
        try:
            return ZoneInfo(name)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"unknown IANA timezone: {name}") from exc

    @staticmethod
    def _resolve_wall(naive: datetime, zone: ZoneInfo) -> datetime:
        """DST gaps advance to first valid minute; folds choose earlier occurrence."""
        candidate = naive.replace(tzinfo=zone, fold=0)
        roundtrip = candidate.astimezone(UTC).astimezone(zone).replace(tzinfo=None)
        if roundtrip == naive:
            return candidate
        for minute in range(1, 1441):
            shifted = naive + timedelta(minutes=minute)
            probe = shifted.replace(tzinfo=zone, fold=0)
            if probe.astimezone(UTC).astimezone(zone).replace(tzinfo=None) == shifted:
                return probe
        raise ValueError(f"could not resolve local wall time {naive!s} in {zone.key}")

    @staticmethod
    def _quiet_end(local_dt: datetime, start: time, end: time,
                   zone: ZoneInfo) -> Optional[datetime]:
        wall = local_dt.timetz().replace(tzinfo=None)
        inside = (start <= wall < end) if start < end else (wall >= start or wall < end)
        if not inside:
            return None
        end_date = local_dt.date()
        if start >= end and wall >= start:
            end_date += timedelta(days=1)
        return RoutineEngine._resolve_wall(datetime.combine(end_date,end),zone).astimezone(UTC)

    def next_occurrence(self, routine: Routine, after: datetime) -> Optional[datetime]:
        if after.tzinfo is None:
            raise ValueError("after must be timezone-aware")
        zone = self._zone(routine.timezone)
        local_after = after.astimezone(zone)
        first = max(local_after.date(), routine.schedule.start_date or local_after.date())
        for offset in range(3660):
            day = first + timedelta(days=offset)
            freq = routine.schedule.frequency
            if freq == "once" and offset > 0:
                return None
            if freq == "weekly" and day.weekday() not in routine.schedule.weekdays:
                continue
            if freq == "once" and routine.schedule.start_date and day != routine.schedule.start_date:
                return None
            occurrence = self._resolve_wall(
                datetime.combine(day,routine.schedule.local_time),zone).astimezone(UTC)
            if occurrence > after.astimezone(UTC):
                return occurrence
            if freq == "once":
                return None
        return None

    def materialize_due(self, now: datetime) -> list[RoutineRun]:
        """Persist due occurrences; repeat polling/restarts cannot duplicate a run.

        Backlog is coalesced to the latest missed slot rather than replayed as a burst.
        """
        if now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        now_utc = now.astimezone(UTC)
        created: list[RoutineRun] = []
        for routine in self.store.list_enabled():
            zone = self._zone(routine.timezone)
            previous = self.store.runs(routine.id)
            last = max((r.scheduled_for for r in previous), default=None)
            cursor = last or (now_utc - timedelta(days=3660))
            due: list[datetime] = []
            for _ in range(3661):
                nxt = self.next_occurrence(routine,cursor)
                if nxt is None or nxt > now_utc:
                    break
                due.append(nxt)
                cursor = nxt
                if routine.schedule.frequency == "once":
                    break
            if not due:
                continue
            chosen = due[-1]
            age = (now_utc - chosen).total_seconds()
            if age > routine.misfire_grace_seconds or routine.catch_up == "skip":
                status = "skipped"
                reason = ("misfire_outside_grace" if age > routine.misfire_grace_seconds
                          else "catch_up_disabled")
            else:
                status = "due"
                reason = "missed_run_recovered" if age > 60 else "scheduled"
            deliver = chosen
            if routine.quiet_start is not None:
                deferred = self._quiet_end(chosen.astimezone(zone),routine.quiet_start,
                                           routine.quiet_end,zone)
                if deferred and status == "due":
                    deliver, status, reason = deferred, "deferred", "quiet_hours"
            run = RoutineRun(routine.id,chosen,deliver,status,reason)
            if self.store.record_run(run):
                created.append(run)
        return created

    def due_reminders(self, now: datetime) -> list[RoutineRun]:
        """Return reminders whose delivery instant has arrived."""
        if now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        return [r for r in self.store.runs()
                if r.status in ("due","deferred") and r.deliver_at <= now.astimezone(UTC)]

    def mark_completed(self, routine_id: str, scheduled_for: datetime) -> bool:
        stamp = scheduled_for.astimezone(UTC).isoformat()
        cur = self.store._db.execute("""UPDATE runs SET status='completed',reason='acknowledged'
          WHERE routine_id=? AND scheduled_for=? AND status IN ('due','deferred')""",
          (routine_id,stamp))
        self.store._db.commit()
        return cur.rowcount == 1
