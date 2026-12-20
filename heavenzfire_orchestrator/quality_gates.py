"""Deterministic 16-agent orchestration quality gates.

Author: Zachary Dakota Hulse
Job 6/8: 16-agent orchestrator quality gates only.

This module records idempotent dispatch intent, requires independent cross-review,
and fails closed: merge/deploy authorization is PASS only when every required
agent and review has evidence and no FAIL exists.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Iterable, Mapping, Sequence, Tuple


class Verdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    summary: str
    artifact_sha256: str = ""

    def valid(self) -> bool:
        if not self.evidence_id.strip() or not self.summary.strip():
            return False
        return not self.artifact_sha256 or (
            len(self.artifact_sha256) == 64
            and all(c in "0123456789abcdef" for c in self.artifact_sha256.lower())
        )


@dataclass(frozen=True)
class AgentResult:
    agent_id: str
    verdict: Verdict
    evidence: Tuple[Evidence, ...] = ()


@dataclass(frozen=True)
class CrossReview:
    subject_agent: str
    reviewer_agent: str
    verdict: Verdict
    evidence: Tuple[Evidence, ...] = ()


@dataclass(frozen=True)
class GateDecision:
    gate: str
    verdict: Verdict
    authorized: bool
    expected_agents: int
    accepted_agents: int
    accepted_reviews: int
    blockers: Tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "gate": self.gate,
            "verdict": self.verdict.value,
            "authorized": self.authorized,
            "expected_agents": self.expected_agents,
            "accepted_agents": self.accepted_agents,
            "accepted_reviews": self.accepted_reviews,
            "blockers": list(self.blockers),
        }


class DispatchLedger:
    """SQLite-backed, transactional, idempotent dispatch and append-only audit log."""

    def __init__(self, database: str | Path) -> None:
        self.database = str(database)
        Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.execute(
                """CREATE TABLE IF NOT EXISTS dispatches (
                    dispatch_key TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(run_id, agent_id)
                )"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS audit_events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    event_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )"""
            )
            db.execute(
                """CREATE TRIGGER IF NOT EXISTS audit_no_update
                BEFORE UPDATE ON audit_events BEGIN
                    SELECT RAISE(ABORT, 'audit events are immutable');
                END"""
            )
            db.execute(
                """CREATE TRIGGER IF NOT EXISTS audit_no_delete
                BEFORE DELETE ON audit_events BEGIN
                    SELECT RAISE(ABORT, 'audit events are immutable');
                END"""
            )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _audit(db: sqlite3.Connection, event_type: str, payload: Mapping) -> None:
        db.execute(
            "INSERT INTO audit_events(event_type, event_json, created_at) VALUES (?, ?, ?)",
            (event_type, json.dumps(payload, sort_keys=True), DispatchLedger._now()),
        )

    def dispatch_once(self, run_id: str, agent_id: str, payload: bytes) -> bool:
        """Persist one dispatch intent; returns False for an exact replay.

        A key reused with different payload or agent identity raises ValueError.
        No external agent is invoked by this method.
        """
        if not run_id.strip() or not agent_id.strip():
            raise ValueError("run_id and agent_id are required")
        digest = hashlib.sha256(payload).hexdigest()
        key = run_id + ":" + agent_id
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute(
                    "SELECT agent_id, payload_sha256 FROM dispatches WHERE dispatch_key=?",
                    (key,),
                ).fetchone()
                if row:
                    if row["agent_id"] != agent_id or row["payload_sha256"] != digest:
                        raise ValueError("dispatch key conflict: identity or payload changed")
                    db.commit()
                    return False
                db.execute(
                    """INSERT INTO dispatches
                    (dispatch_key, run_id, agent_id, payload_sha256, created_at)
                    VALUES (?, ?, ?, ?, ?)""",
                    (key, run_id, agent_id, digest, self._now()),
                )
                self._audit(db, "dispatch_recorded", {
                    "run_id": run_id, "agent_id": agent_id,
                    "dispatch_key": key, "payload_sha256": digest,
                })
                db.commit()
                return True
            except Exception:
                db.rollback()
                raise

    def dispatch_sixteen(self, run_id: str, payload: bytes) -> Tuple[str, ...]:
        """Atomically record the fixed 16-agent dispatch set; safe to replay."""
        if not run_id.strip():
            raise ValueError("run_id is required")
        digest = hashlib.sha256(payload).hexdigest()
        agents = tuple("agent-{0:02d}".format(i) for i in range(1, 17))
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                existing = db.execute(
                    "SELECT agent_id, payload_sha256 FROM dispatches WHERE run_id=?",
                    (run_id,),
                ).fetchall()
                if existing:
                    actual = {row["agent_id"]: row["payload_sha256"] for row in existing}
                    expected = set(agents)
                    if set(actual) != expected or any(v != digest for v in actual.values()):
                        raise ValueError("run_id already exists with a different dispatch set")
                    db.commit()
                    return ()
                now = self._now()
                for agent_id in agents:
                    key = run_id + ":" + agent_id
                    db.execute(
                        """INSERT INTO dispatches
                        (dispatch_key, run_id, agent_id, payload_sha256, created_at)
                        VALUES (?, ?, ?, ?, ?)""",
                        (key, run_id, agent_id, digest, now),
                    )
                self._audit(db, "sixteen_agent_dispatch_recorded", {
                    "run_id": run_id, "agents": list(agents),
                    "payload_sha256": digest,
                })
                db.commit()
                return agents
            except Exception:
                db.rollback()
                raise

    def record_gate_decision(
        self,
        decision: GateDecision,
        results: Sequence[AgentResult],
        reviews: Sequence[CrossReview],
    ) -> None:
        """Persist the full decision and its evidence references in the audit log."""
        def evidence_rows(items: Sequence[Evidence]) -> list:
            return [asdict(item) for item in items]
        payload = {
            "decision": decision.to_dict(),
            "agent_results": [{
                "agent_id": item.agent_id,
                "verdict": item.verdict.value,
                "evidence": evidence_rows(item.evidence),
            } for item in results],
            "cross_reviews": [{
                "subject_agent": item.subject_agent,
                "reviewer_agent": item.reviewer_agent,
                "verdict": item.verdict.value,
                "evidence": evidence_rows(item.evidence),
            } for item in reviews],
        }
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                self._audit(db, "quality_gate_decision", payload)
                db.commit()
            except Exception:
                db.rollback()
                raise

    def audit_events(self) -> Tuple[dict, ...]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT sequence, event_type, event_json, created_at "
                "FROM audit_events ORDER BY sequence"
            ).fetchall()
        return tuple({
            "sequence": row["sequence"],
            "event_type": row["event_type"],
            "event": json.loads(row["event_json"]),
            "created_at": row["created_at"],
        } for row in rows)

    def dispatch_count(self, run_id: str) -> int:
        with self._connect() as db:
            row = db.execute(
                "SELECT COUNT(*) AS count FROM dispatches WHERE run_id=?", (run_id,)
            ).fetchone()
        return int(row["count"])


class SixteenAgentOrchestrator:
    """Collect 16 agent outcomes and independent reviews; authorize only PASS."""

    AGENTS = tuple("agent-{0:02d}".format(i) for i in range(1, 17))

    def __init__(self, ledger: DispatchLedger) -> None:
        self.ledger = ledger

    def dispatch(self, run_id: str, payload: bytes) -> Tuple[str, ...]:
        return self.ledger.dispatch_sixteen(run_id, payload)

    @staticmethod
    def evaluate(
        results: Iterable[AgentResult],
        reviews: Iterable[CrossReview],
        gate: str = "merge",
    ) -> GateDecision:
        if gate not in ("merge", "deploy"):
            raise ValueError("gate must be 'merge' or 'deploy'")
        result_list = tuple(results)
        review_list = tuple(reviews)
        expected = set(SixteenAgentOrchestrator.AGENTS)
        blockers = []
        by_agent = {}
        duplicate_agents = set()
        for result in result_list:
            if result.agent_id in by_agent:
                duplicate_agents.add(result.agent_id)
            by_agent[result.agent_id] = result
        if duplicate_agents:
            blockers.append("duplicate agent results: " + ", ".join(sorted(duplicate_agents)))
        unknown_agents = set(by_agent) - expected
        if unknown_agents:
            blockers.append("unrecognized agents: " + ", ".join(sorted(unknown_agents)))
        missing_agents = expected - set(by_agent)
        if missing_agents:
            blockers.append("missing agent results: " + ", ".join(sorted(missing_agents)))

        valid_results = 0
        # Preserve FAIL from every submitted record, including records later
        # identified as duplicates or malformed.
        fail_seen = any(item.verdict == Verdict.FAIL for item in result_list)
        fail_seen = fail_seen or any(item.verdict == Verdict.FAIL for item in review_list)
        unknown_seen = bool(blockers)
        for agent_id in sorted(expected & set(by_agent)):
            result = by_agent[agent_id]
            if result.verdict == Verdict.FAIL:
                fail_seen = True
            if not isinstance(result.verdict, Verdict) or result.verdict == Verdict.UNKNOWN:
                unknown_seen = True
            if not result.evidence or not all(item.valid() for item in result.evidence):
                unknown_seen = True
                blockers.append("missing or invalid evidence for " + agent_id)
            else:
                valid_results += 1

        review_by_subject = {}
        duplicate_reviews = set()
        for review in review_list:
            key = review.subject_agent
            if key in review_by_subject:
                duplicate_reviews.add(key)
            review_by_subject.setdefault(key, []).append(review)
        if duplicate_reviews:
            blockers.append("multiple reviews for subject: " + ", ".join(sorted(duplicate_reviews)))

        accepted_reviews = 0
        for subject in sorted(expected):
            candidates = review_by_subject.get(subject, [])
            if not candidates:
                unknown_seen = True
                blockers.append("missing independent review for " + subject)
                continue
            if len(candidates) != 1:
                unknown_seen = True
                continue
            review = candidates[0]
            if review.reviewer_agent not in expected or review.reviewer_agent == subject:
                unknown_seen = True
                blockers.append("reviewer must be a different registered agent for " + subject)
                continue
            if review.verdict == Verdict.FAIL:
                fail_seen = True
            if not isinstance(review.verdict, Verdict) or review.verdict == Verdict.UNKNOWN:
                unknown_seen = True
            if not review.evidence or not all(item.valid() for item in review.evidence):
                unknown_seen = True
                blockers.append("missing or invalid review evidence for " + subject)
            elif review.verdict == Verdict.PASS:
                accepted_reviews += 1

        if fail_seen:
            verdict = Verdict.FAIL
        elif unknown_seen:
            verdict = Verdict.UNKNOWN
        else:
            verdict = Verdict.PASS
        return GateDecision(
            gate=gate,
            verdict=verdict,
            authorized=(verdict == Verdict.PASS),
            expected_agents=16,
            accepted_agents=valid_results,
            accepted_reviews=accepted_reviews,
            blockers=tuple(sorted(set(blockers))),
        )

    def authorize_merge(self, results: Iterable[AgentResult],
                        reviews: Iterable[CrossReview]) -> GateDecision:
        result_rows, review_rows = tuple(results), tuple(reviews)
        decision = self.evaluate(result_rows, review_rows, gate="merge")
        self.ledger.record_gate_decision(decision, result_rows, review_rows)
        return decision

    def authorize_deploy(self, results: Iterable[AgentResult],
                         reviews: Iterable[CrossReview]) -> GateDecision:
        result_rows, review_rows = tuple(results), tuple(reviews)
        decision = self.evaluate(result_rows, review_rows, gate="deploy")
        self.ledger.record_gate_decision(decision, result_rows, review_rows)
        return decision
