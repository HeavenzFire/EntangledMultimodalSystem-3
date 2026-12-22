"""SQLite persistence with uniqueness-based idempotency."""
from __future__ import annotations
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from .models import Routine, RoutineRun, Schedule

class SQLiteRoutineStore:
    def __init__(self, path: str = "routines.sqlite3") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript("""
        CREATE TABLE IF NOT EXISTS routines (
          id TEXT PRIMARY KEY, name TEXT NOT NULL, timezone TEXT NOT NULL,
          local_time TEXT NOT NULL, frequency TEXT NOT NULL, weekdays TEXT NOT NULL,
          start_date TEXT, enabled INTEGER NOT NULL, quiet_start TEXT, quiet_end TEXT,
          catch_up TEXT NOT NULL, misfire_grace_seconds INTEGER NOT NULL, payload TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS runs (
          routine_id TEXT NOT NULL REFERENCES routines(id) ON DELETE CASCADE,
          scheduled_for TEXT NOT NULL, deliver_at TEXT NOT NULL, status TEXT NOT NULL,
          reason TEXT NOT NULL, idempotency_key TEXT NOT NULL UNIQUE,
          PRIMARY KEY (routine_id, scheduled_for)
        );
        CREATE INDEX IF NOT EXISTS runs_due_idx ON runs(status, deliver_at);
        """)
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    def upsert(self, routine: Routine) -> None:
        s = routine.schedule
        self._db.execute("""INSERT INTO routines VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(id) DO UPDATE SET name=excluded.name, timezone=excluded.timezone,
        local_time=excluded.local_time, frequency=excluded.frequency, weekdays=excluded.weekdays,
        start_date=excluded.start_date, enabled=excluded.enabled, quiet_start=excluded.quiet_start,
        quiet_end=excluded.quiet_end, catch_up=excluded.catch_up,
        misfire_grace_seconds=excluded.misfire_grace_seconds, payload=excluded.payload""",
        (routine.id,routine.name,routine.timezone,s.local_time.isoformat(),s.frequency,
         ",".join(map(str,s.weekdays)),s.start_date.isoformat() if s.start_date else None,
         int(routine.enabled),routine.quiet_start.isoformat() if routine.quiet_start else None,
         routine.quiet_end.isoformat() if routine.quiet_end else None,routine.catch_up,
         routine.misfire_grace_seconds,routine.payload))
        self._db.commit()

    def get(self, routine_id: str) -> Optional[Routine]:
        row = self._db.execute("SELECT * FROM routines WHERE id=?", (routine_id,)).fetchone()
        return self._routine(row) if row else None

    def list_enabled(self) -> list[Routine]:
        return [self._routine(r) for r in self._db.execute(
            "SELECT * FROM routines WHERE enabled=1 ORDER BY id")]

    def delete(self, routine_id: str) -> None:
        self._db.execute("DELETE FROM routines WHERE id=?", (routine_id,))
        self._db.commit()

    def record_run(self, run: RoutineRun) -> bool:
        """Insert once; returns False when the same scheduled occurrence already exists."""
        key = run.idempotency_key or (
            f"{run.routine_id}:{run.scheduled_for.astimezone(timezone.utc).isoformat()}")
        cur = self._db.execute("""INSERT OR IGNORE INTO runs
        (routine_id,scheduled_for,deliver_at,status,reason,idempotency_key) VALUES (?,?,?,?,?,?)""",
        (run.routine_id,run.scheduled_for.astimezone(timezone.utc).isoformat(),
         run.deliver_at.astimezone(timezone.utc).isoformat(),run.status,run.reason,key))
        self._db.commit()
        return cur.rowcount == 1

    def runs(self, routine_id: Optional[str] = None) -> list[RoutineRun]:
        sql, args = (("SELECT * FROM runs ORDER BY scheduled_for", ()) if routine_id is None else
                     ("SELECT * FROM runs WHERE routine_id=? ORDER BY scheduled_for", (routine_id,)))
        return [RoutineRun(r["routine_id"],datetime.fromisoformat(r["scheduled_for"]),
            datetime.fromisoformat(r["deliver_at"]),r["status"],r["reason"],r["idempotency_key"])
            for r in self._db.execute(sql,args)]

    @staticmethod
    def _routine(row: sqlite3.Row) -> Routine:
        from datetime import date, time
        weekdays = tuple(int(x) for x in row["weekdays"].split(",") if x)
        return Routine(row["id"],row["name"],row["timezone"],
            Schedule(time.fromisoformat(row["local_time"]),row["frequency"],weekdays,
                     date.fromisoformat(row["start_date"]) if row["start_date"] else None),
            bool(row["enabled"]),time.fromisoformat(row["quiet_start"]) if row["quiet_start"] else None,
            time.fromisoformat(row["quiet_end"]) if row["quiet_end"] else None,
            row["catch_up"],row["misfire_grace_seconds"],row["payload"])
