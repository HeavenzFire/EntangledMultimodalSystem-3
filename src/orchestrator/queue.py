"""SQLite-backed, at-least-once task queue with leases and an append-only audit log."""
from __future__ import annotations
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


class QueueError(RuntimeError):
    """Base queue error."""


class LeaseLost(QueueError):
    """The attempt no longer owns a live lease."""


@dataclass(frozen=True)
class Job:
    job_id: str
    payload: Dict[str, Any]
    state: str
    priority: int
    attempt_count: int
    max_attempts: int
    attempt_id: Optional[str] = None
    worker_id: Optional[str] = None
    lease_expires_at: Optional[float] = None


class TaskOrchestrator:
    """Single-host durable queue; use a transactional server DB for multi-host workers."""

    def __init__(self, database: str = "orchestrator.sqlite3", *, lease_seconds: float = 30,
                 worker_timeout: float = 60, retry_base_seconds: float = 1,
                 retry_max_seconds: float = 300, aging_interval: float = 30) -> None:
        if min(lease_seconds, worker_timeout, retry_base_seconds, aging_interval) <= 0:
            raise ValueError("timeouts and aging_interval must be positive")
        if retry_max_seconds < retry_base_seconds:
            raise ValueError("retry_max_seconds must be >= retry_base_seconds")
        self.database = database
        self.lease_seconds, self.worker_timeout = lease_seconds, worker_timeout
        self.retry_base_seconds, self.retry_max_seconds = retry_base_seconds, retry_max_seconds
        self.aging_interval = aging_interval
        if database != ":memory:":
            Path(database).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.database, timeout=30, isolation_level=None)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        c.execute("PRAGMA busy_timeout=30000")
        return c

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        c = self._connect()
        try:
            c.execute("BEGIN IMMEDIATE")
            yield c
            c.commit()
        except Exception:
            c.rollback()
            raise
        finally:
            c.close()

    def _init_db(self) -> None:
        with self._connect() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript("""
            CREATE TABLE IF NOT EXISTS jobs(
              job_id TEXT PRIMARY KEY,payload TEXT NOT NULL,state TEXT NOT NULL,priority INTEGER NOT NULL,
              created_at REAL NOT NULL,updated_at REAL NOT NULL,available_at REAL NOT NULL,
              attempt_count INTEGER NOT NULL DEFAULT 0,max_attempts INTEGER NOT NULL,
              current_attempt_id TEXT,worker_id TEXT,lease_expires_at REAL,last_error TEXT,
              idempotency_key TEXT UNIQUE);
            CREATE INDEX IF NOT EXISTS jobs_ready ON jobs(state,available_at,priority,created_at);
            CREATE TABLE IF NOT EXISTS attempts(
              attempt_id TEXT PRIMARY KEY,job_id TEXT NOT NULL REFERENCES jobs(job_id),worker_id TEXT NOT NULL,
              attempt_no INTEGER NOT NULL,started_at REAL NOT NULL,heartbeat_at REAL NOT NULL,
              lease_expires_at REAL NOT NULL,finished_at REAL,outcome TEXT,error TEXT);
            CREATE INDEX IF NOT EXISTS attempts_job ON attempts(job_id,attempt_no);
            CREATE TABLE IF NOT EXISTS workers(
              worker_id TEXT PRIMARY KEY,registered_at REAL NOT NULL,heartbeat_at REAL NOT NULL,
              metadata TEXT NOT NULL,status TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events(
              sequence INTEGER PRIMARY KEY AUTOINCREMENT,event_id TEXT UNIQUE NOT NULL,at REAL NOT NULL,
              job_id TEXT,attempt_id TEXT,worker_id TEXT,event_type TEXT NOT NULL,details TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS events_job ON events(job_id,sequence);
            """)

    @staticmethod
    def _event(c: sqlite3.Connection, kind: str, now: float, *, job_id: str = None,
               attempt_id: str = None, worker_id: str = None, details: Dict[str, Any] = None) -> None:
        c.execute("INSERT INTO events(event_id,at,job_id,attempt_id,worker_id,event_type,details) VALUES(?,?,?,?,?,?,?)",
                  (uuid.uuid4().hex, now, job_id, attempt_id, worker_id, kind,
                   json.dumps(details or {}, sort_keys=True)))

    def enqueue(self, payload: Dict[str, Any], *, priority: int = 0, max_attempts: int = 3,
                delay_seconds: float = 0, idempotency_key: str = None) -> str:
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dictionary")
        if max_attempts < 1 or delay_seconds < 0:
            raise ValueError("max_attempts must be >= 1 and delay_seconds >= 0")
        now, jid = time.time(), uuid.uuid4().hex
        with self._tx() as c:
            if idempotency_key:
                old = c.execute("SELECT job_id FROM jobs WHERE idempotency_key=?", (idempotency_key,)).fetchone()
                if old:
                    return old["job_id"]
            c.execute("""INSERT INTO jobs(job_id,payload,state,priority,created_at,updated_at,available_at,
                         max_attempts,idempotency_key) VALUES(?,?, 'queued',?,?,?,?,?,?)""",
                      (jid, json.dumps(payload, sort_keys=True), int(priority), now, now,
                       now + delay_seconds, max_attempts, idempotency_key))
            self._event(c, "job.enqueued", now, job_id=jid,
                        details={"priority": priority, "max_attempts": max_attempts})
        return jid

    def register_worker(self, worker_id: str, metadata: Dict[str, Any] = None) -> None:
        if not worker_id:
            raise ValueError("worker_id is required")
        now = time.time()
        with self._tx() as c:
            c.execute("""INSERT INTO workers VALUES(?,?,?,?,?) ON CONFLICT(worker_id) DO UPDATE SET
                         heartbeat_at=excluded.heartbeat_at,metadata=excluded.metadata,status='online'""",
                      (worker_id, now, now, json.dumps(metadata or {}, sort_keys=True), "online"))
            self._event(c, "worker.registered", now, worker_id=worker_id, details=metadata or {})

    def heartbeat_worker(self, worker_id: str, metadata: Dict[str, Any] = None) -> bool:
        now = time.time()
        with self._tx() as c:
            row = c.execute("SELECT metadata FROM workers WHERE worker_id=?", (worker_id,)).fetchone()
            if not row:
                return False
            c.execute("UPDATE workers SET heartbeat_at=?,metadata=?,status='online' WHERE worker_id=?",
                      (now, json.dumps(metadata if metadata is not None else json.loads(row["metadata"])), worker_id))
            self._event(c, "worker.heartbeat", now, worker_id=worker_id)
            return True

    def claim(self, worker_id: str) -> Optional[Job]:
        now = time.time()
        with self._tx() as c:
            w = c.execute("SELECT heartbeat_at FROM workers WHERE worker_id=?", (worker_id,)).fetchone()
            if not w or now - w["heartbeat_at"] > self.worker_timeout:
                raise QueueError("worker is unregistered or heartbeat-expired")
            rows = c.execute("SELECT * FROM jobs WHERE state='queued' AND available_at<=?", (now,)).fetchall()
            if not rows:
                return None
            # Waiting time adds one effective priority point per aging interval.
            r = max(rows, key=lambda x: (x["priority"] + int((now-x["created_at"])/self.aging_interval),
                                         -x["created_at"], x["job_id"]))
            aid, expiry, number = uuid.uuid4().hex, now + self.lease_seconds, r["attempt_count"] + 1
            c.execute("""UPDATE jobs SET state='running',attempt_count=?,current_attempt_id=?,worker_id=?,
                         lease_expires_at=?,updated_at=? WHERE job_id=? AND state='queued'""",
                      (number, aid, worker_id, expiry, now, r["job_id"]))
            c.execute("""INSERT INTO attempts(attempt_id,job_id,worker_id,attempt_no,started_at,heartbeat_at,
                         lease_expires_at) VALUES(?,?,?,?,?,?,?)""",
                      (aid, r["job_id"], worker_id, number, now, now, expiry))
            self._event(c, "job.claimed", now, job_id=r["job_id"], attempt_id=aid, worker_id=worker_id,
                        details={"attempt_no": number, "lease_expires_at": expiry})
            return Job(r["job_id"], json.loads(r["payload"]), "running", r["priority"], number,
                       r["max_attempts"], aid, worker_id, expiry)

    def heartbeat_job(self, job_id: str, attempt_id: str) -> float:
        now, expiry = time.time(), time.time() + self.lease_seconds
        with self._tx() as c:
            cur = c.execute("""UPDATE jobs SET lease_expires_at=?,updated_at=? WHERE job_id=?
                               AND state='running' AND current_attempt_id=? AND lease_expires_at>=?""",
                            (expiry, now, job_id, attempt_id, now))
            if cur.rowcount != 1:
                raise LeaseLost("attempt does not hold a live lease")
            c.execute("UPDATE attempts SET heartbeat_at=?,lease_expires_at=? WHERE attempt_id=?",
                      (now, expiry, attempt_id))
            self._event(c, "job.heartbeat", now, job_id=job_id, attempt_id=attempt_id)
        return expiry

    def _owned(self, c: sqlite3.Connection, jid: str, aid: str, now: float):
        row = c.execute("""SELECT worker_id,attempt_count,max_attempts FROM jobs WHERE job_id=?
                           AND state='running' AND current_attempt_id=? AND lease_expires_at>=?""",
                        (jid, aid, now)).fetchone()
        if not row:
            raise LeaseLost("attempt does not hold a live lease")
        return row

    def complete(self, job_id: str, attempt_id: str, result: Dict[str, Any] = None) -> None:
        now = time.time()
        with self._tx() as c:
            row = self._owned(c, job_id, attempt_id, now)
            c.execute("""UPDATE jobs SET state='succeeded',updated_at=?,current_attempt_id=NULL,
                         worker_id=NULL,lease_expires_at=NULL WHERE job_id=?""", (now, job_id))
            c.execute("UPDATE attempts SET finished_at=?,outcome='succeeded' WHERE attempt_id=?",
                      (now, attempt_id))
            self._event(c, "job.succeeded", now, job_id=job_id, attempt_id=attempt_id,
                        worker_id=row["worker_id"], details=result or {})

    def _retry_delay(self, attempt_no: int) -> float:
        return min(self.retry_base_seconds * (2 ** max(0, attempt_no - 1)), self.retry_max_seconds)

    def fail(self, job_id: str, attempt_id: str, error: str) -> str:
        now = time.time()
        with self._tx() as c:
            row = self._owned(c, job_id, attempt_id, now)
            terminal = row["attempt_count"] >= row["max_attempts"]
            state = "dead_lettered" if terminal else "queued"
            available = now if terminal else now + self._retry_delay(row["attempt_count"])
            c.execute("""UPDATE jobs SET state=?,available_at=?,updated_at=?,current_attempt_id=NULL,
                         worker_id=NULL,lease_expires_at=NULL,last_error=? WHERE job_id=?""",
                      (state, available, now, str(error), job_id))
            c.execute("UPDATE attempts SET finished_at=?,outcome='failed',error=? WHERE attempt_id=?",
                      (now, str(error), attempt_id))
            self._event(c, "job.dead_lettered" if terminal else "job.retry_scheduled", now,
                        job_id=job_id, attempt_id=attempt_id, worker_id=row["worker_id"],
                        details={"error": str(error), "next_attempt_at": available})
            return state

    def watchdog(self) -> Dict[str, int]:
        now, recovered, dead, offline = time.time(), 0, 0, 0
        with self._tx() as c:
            stale = c.execute("SELECT worker_id FROM workers WHERE status='online' AND heartbeat_at<?",
                              (now-self.worker_timeout,)).fetchall()
            for w in stale:
                c.execute("UPDATE workers SET status='offline' WHERE worker_id=?", (w["worker_id"],))
                self._event(c, "worker.offline", now, worker_id=w["worker_id"])
                offline += 1
            rows = c.execute("SELECT * FROM jobs WHERE state='running' AND lease_expires_at<?", (now,)).fetchall()
            for r in rows:
                terminal = r["attempt_count"] >= r["max_attempts"]
                state = "dead_lettered" if terminal else "queued"
                available = now if terminal else now + self._retry_delay(r["attempt_count"])
                c.execute("""UPDATE jobs SET state=?,available_at=?,updated_at=?,current_attempt_id=NULL,
                             worker_id=NULL,lease_expires_at=NULL,last_error='lease expired' WHERE job_id=?""",
                          (state, available, now, r["job_id"]))
                c.execute("""UPDATE attempts SET finished_at=?,outcome='lease_expired',error='lease expired'
                             WHERE attempt_id=?""", (now, r["current_attempt_id"]))
                self._event(c, "job.dead_lettered" if terminal else "job.lease_expired", now,
                            job_id=r["job_id"], attempt_id=r["current_attempt_id"],
                            worker_id=r["worker_id"], details={"next_state": state})
                dead += int(terminal)
                recovered += int(not terminal)
        return {"recovered": recovered, "dead_lettered": dead, "workers_offline": offline}

    def cancel(self, job_id: str) -> bool:
        now = time.time()
        with self._tx() as c:
            r = c.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            if not r or r["state"] in ("succeeded", "failed", "cancelled", "dead_lettered"):
                return False
            if r["current_attempt_id"]:
                c.execute("""UPDATE attempts SET finished_at=?,outcome='cancelled'
                             WHERE attempt_id=? AND finished_at IS NULL""", (now, r["current_attempt_id"]))
            c.execute("""UPDATE jobs SET state='cancelled',updated_at=?,current_attempt_id=NULL,worker_id=NULL,
                         lease_expires_at=NULL WHERE job_id=?""", (now, job_id))
            self._event(c, "job.cancelled", now, job_id=job_id,
                        attempt_id=r["current_attempt_id"], worker_id=r["worker_id"])
            return True

    def requeue_dead_letter(self, job_id: str, *, max_attempts: int = None) -> bool:
        now = time.time()
        with self._tx() as c:
            r = c.execute("SELECT max_attempts FROM jobs WHERE job_id=? AND state='dead_lettered'",
                          (job_id,)).fetchone()
            if not r:
                return False
            limit = max_attempts if max_attempts is not None else r["max_attempts"]
            if limit < 1:
                raise ValueError("max_attempts must be >= 1")
            c.execute("""UPDATE jobs SET state='queued',attempt_count=0,max_attempts=?,available_at=?,
                         updated_at=?,last_error=NULL WHERE job_id=?""", (limit, now, now, job_id))
            self._event(c, "job.dead_letter_requeued", now, job_id=job_id,
                        details={"max_attempts": limit})
            return True

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._connect() as c:
            r = c.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if not r:
            return None
        return Job(r["job_id"], json.loads(r["payload"]), r["state"], r["priority"],
                   r["attempt_count"], r["max_attempts"], r["current_attempt_id"],
                   r["worker_id"], r["lease_expires_at"])

    def dead_letters(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as c:
            rows = c.execute("SELECT * FROM jobs WHERE state='dead_lettered' ORDER BY updated_at LIMIT ?",
                             (limit,)).fetchall()
        return [dict(r, payload=json.loads(r["payload"])) for r in rows]

    def audit(self, job_id: str = None, *, after_sequence: int = 0, limit: int = 1000) -> List[Dict[str, Any]]:
        with self._connect() as c:
            if job_id:
                rows = c.execute("""SELECT * FROM events WHERE job_id=? AND sequence>?
                                    ORDER BY sequence LIMIT ?""", (job_id, after_sequence, limit)).fetchall()
            else:
                rows = c.execute("""SELECT * FROM events WHERE sequence>? ORDER BY sequence LIMIT ?""",
                                 (after_sequence, limit)).fetchall()
        return [dict(r, details=json.loads(r["details"])) for r in rows]

    def worker_status(self) -> List[Dict[str, Any]]:
        with self._connect() as c:
            rows = c.execute("SELECT * FROM workers ORDER BY worker_id").fetchall()
        return [dict(r, metadata=json.loads(r["metadata"])) for r in rows]
