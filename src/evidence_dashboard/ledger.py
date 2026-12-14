"""Tamper-evident claimed-versus-measured evidence ledger."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union


class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    ABSTAIN = "ABSTAIN"


@dataclass(frozen=True)
class EvidenceRecord:
    component_id: str
    component_name: str
    metric: str
    claimed: Optional[float]
    measured: Optional[float]
    unit: str = ""
    tolerance: float = 0.0
    test_id: str = ""
    environment: str = ""
    source: str = ""
    raw: Optional[Dict[str, Any]] = None
    measured_at: Optional[str] = None
    direction: str = "absolute"


def evaluate(
    record: EvidenceRecord,
) -> Tuple[Verdict, Optional[float], str]:
    """Compare an observation to its claim using an explicit tolerance."""
    if record.claimed is None or record.measured is None:
        return (
            Verdict.ABSTAIN,
            None,
            "Claim or measurement missing; no pass inferred.",
        )

    delta = record.measured - record.claimed
    discrepancy = abs(delta)

    if record.direction == "higher":
        passed = record.measured + record.tolerance >= record.claimed
    elif record.direction == "lower":
        passed = record.measured - record.tolerance <= record.claimed
    else:
        passed = discrepancy <= record.tolerance

    verdict = Verdict.PASS if passed else Verdict.FAIL
    rationale = (
        f"claimed={record.claimed:g}{record.unit}; "
        f"measured={record.measured:g}{record.unit}; "
        f"absolute_delta={discrepancy:g}{record.unit}; "
        f"tolerance={record.tolerance:g}{record.unit}; "
        f"direction={record.direction}"
    )
    return verdict, discrepancy, rationale


def canonical(value: Any) -> str:
    """Serialize deterministically before hashing."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


class EvidenceLedger:
    """SQLite event ledger. Evidence and verdict history are append-only."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)

        with self._session() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS components (
                    component_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evidence (
                    evidence_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    component_id TEXT NOT NULL REFERENCES components(component_id),
                    payload_json TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    previous_hash TEXT NOT NULL,
                    event_hash TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS verdicts (
                    verdict_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    evidence_id INTEGER NOT NULL UNIQUE
                        REFERENCES evidence(evidence_id),
                    verdict TEXT NOT NULL
                        CHECK(verdict IN ('PASS', 'FAIL', 'ABSTAIN')),
                    discrepancy REAL,
                    rationale TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TRIGGER IF NOT EXISTS evidence_no_update
                BEFORE UPDATE ON evidence
                BEGIN
                    SELECT RAISE(ABORT, 'evidence is append-only');
                END;
                CREATE TRIGGER IF NOT EXISTS evidence_no_delete
                BEFORE DELETE ON evidence
                BEGIN
                    SELECT RAISE(ABORT, 'evidence is append-only');
                END;
                CREATE TRIGGER IF NOT EXISTS verdict_no_update
                BEFORE UPDATE ON verdicts
                BEGIN
                    SELECT RAISE(ABORT, 'verdict history is append-only');
                END;
                CREATE TRIGGER IF NOT EXISTS verdict_no_delete
                BEFORE DELETE ON verdicts
                BEGIN
                    SELECT RAISE(ABORT, 'verdict history is append-only');
                END;
                """
            )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=10000")
        return db

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        """Commit on success and always close handles, including on Windows."""
        db = self._connect()
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def register_component(self, component_id: str, name: str) -> None:
        """Register an expected component before any observations exist."""
        if not isinstance(component_id, str) or not component_id.strip():
            raise ValueError("component_id must be non-empty")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("component name must be non-empty")

        now = datetime.now(timezone.utc).isoformat()
        with self._session() as db:
            db.execute(
                """
                INSERT INTO components (component_id, name, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(component_id) DO UPDATE SET name=excluded.name
                """,
                (component_id, name, now),
            )

    def append(self, record: EvidenceRecord) -> Dict[str, Any]:
        """Validate, evaluate, hash, and append one observation atomically."""
        self._validate(record)
        payload = asdict(record)
        payload["raw"] = record.raw or {}
        payload_json = canonical(payload)
        verdict, discrepancy, rationale = evaluate(record)
        now = datetime.now(timezone.utc).isoformat()

        with self._session() as db:
            db.execute(
                """
                INSERT INTO components (component_id, name, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(component_id) DO UPDATE SET name=excluded.name
                """,
                (record.component_id, record.component_name, now),
            )
            previous = db.execute(
                "SELECT event_hash FROM evidence ORDER BY evidence_id DESC LIMIT 1"
            ).fetchone()
            previous_hash = previous["event_hash"] if previous else "GENESIS"
            payload_hash = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
            verdict_payload = {
                "verdict": verdict.value,
                "discrepancy": discrepancy,
                "rationale": rationale,
            }
            verdict_hash = hashlib.sha256(
                canonical(verdict_payload).encode("utf-8")
            ).hexdigest()
            event_hash = hashlib.sha256(
                (previous_hash + payload_hash + verdict_hash).encode("utf-8")
            ).hexdigest()

            cursor = db.execute(
                """
                INSERT INTO evidence (
                    component_id, payload_json, payload_sha256,
                    previous_hash, event_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record.component_id,
                    payload_json,
                    payload_hash,
                    previous_hash,
                    event_hash,
                    now,
                ),
            )
            evidence_id = cursor.lastrowid
            if evidence_id is None:
                raise RuntimeError("SQLite did not return an evidence ID")
            db.execute(
                """
                INSERT INTO verdicts (
                    evidence_id, verdict, discrepancy, rationale, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (evidence_id, verdict.value, discrepancy, rationale, now),
            )

        return self.get_evidence(evidence_id)

    @staticmethod
    def _validate(record: EvidenceRecord) -> None:
        for field in ("component_id", "component_name", "metric"):
            value = getattr(record, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be non-empty")
        if record.direction not in {"absolute", "higher", "lower"}:
            raise ValueError("direction must be absolute, higher, or lower")
        if not math.isfinite(record.tolerance) or record.tolerance < 0:
            raise ValueError("tolerance must be finite and non-negative")
        for field in ("claimed", "measured"):
            value = getattr(record, field)
            if value is not None and (
                not isinstance(value, (int, float)) or not math.isfinite(value)
            ):
                raise ValueError(f"{field} must be finite or null")
        if record.measured_at:
            datetime.fromisoformat(record.measured_at.replace("Z", "+00:00"))
        canonical(record.raw or {})

    def get_evidence(self, evidence_id: int) -> Dict[str, Any]:
        with self._session() as db:
            row = db.execute(
                """
                SELECT e.*, v.verdict, v.discrepancy, v.rationale,
                       v.created_at AS verdict_at
                FROM evidence e
                JOIN verdicts v USING (evidence_id)
                WHERE e.evidence_id = ?
                """,
                (evidence_id,),
            ).fetchone()

        if row is None:
            raise KeyError(evidence_id)
        result = dict(row)
        result["payload"] = json.loads(result.pop("payload_json"))
        return result

    def list_evidence(
        self, component_id: Optional[str] = None, limit: int = 500
    ) -> List[Dict[str, Any]]:
        bounded_limit = max(1, min(int(limit), 2000))
        query = """
            SELECT e.evidence_id, e.component_id, e.payload_json,
                   e.event_hash, e.previous_hash, e.created_at,
                   v.verdict, v.discrepancy, v.rationale
            FROM evidence e
            JOIN verdicts v USING (evidence_id)
        """
        args: List[Any] = []
        if component_id:
            query += " WHERE e.component_id = ?"
            args.append(component_id)
        query += " ORDER BY e.evidence_id DESC LIMIT ?"
        args.append(bounded_limit)

        with self._session() as db:
            rows = db.execute(query, args).fetchall()

        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json"))
            result.append(item)
        return result

    def components(self) -> List[Dict[str, Any]]:
        with self._session() as db:
            rows = db.execute(
                """
                SELECT c.component_id, c.name,
                       COUNT(e.evidence_id) AS observations,
                       SUM(v.verdict = 'PASS') AS passes,
                       SUM(v.verdict = 'FAIL') AS failures,
                       SUM(v.verdict = 'ABSTAIN') AS abstentions,
                       (
                           SELECT v2.verdict
                           FROM evidence e2
                           JOIN verdicts v2 USING (evidence_id)
                           WHERE e2.component_id = c.component_id
                           ORDER BY e2.evidence_id DESC
                           LIMIT 1
                       ) AS latest_verdict
                FROM components c
                LEFT JOIN evidence e ON e.component_id = c.component_id
                LEFT JOIN verdicts v USING (evidence_id)
                GROUP BY c.component_id
                ORDER BY c.name
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def history(self, component_id: str, limit: int = 200) -> List[Dict[str, Any]]:
        return self.list_evidence(component_id, limit)

    def verify_chain(self) -> Dict[str, Any]:
        with self._session() as db:
            rows = db.execute(
                """
                SELECT e.*, v.verdict, v.discrepancy, v.rationale
                FROM evidence e
                LEFT JOIN verdicts v USING (evidence_id)
                ORDER BY e.evidence_id
                """
            ).fetchall()

        previous = "GENESIS"
        for row in rows:
            evidence_id = row["evidence_id"]
            if row["verdict"] is None:
                return {
                    "valid": False,
                    "checked": evidence_id - 1,
                    "broken_at": evidence_id,
                }

            payload_hash = hashlib.sha256(
                row["payload_json"].encode("utf-8")
            ).hexdigest()
            verdict_payload = {
                "verdict": row["verdict"],
                "discrepancy": row["discrepancy"],
                "rationale": row["rationale"],
            }
            verdict_hash = hashlib.sha256(
                canonical(verdict_payload).encode("utf-8")
            ).hexdigest()
            expected = hashlib.sha256(
                (previous + payload_hash + verdict_hash).encode("utf-8")
            ).hexdigest()

            try:
                record = EvidenceRecord(**json.loads(row["payload_json"]))
                actual_verdict, actual_discrepancy, actual_rationale = evaluate(
                    record
                )
            except (TypeError, ValueError, KeyError, json.JSONDecodeError):
                actual_verdict = None
                actual_discrepancy = None
                actual_rationale = None

            if (
                row["previous_hash"] != previous
                or row["payload_sha256"] != payload_hash
                or row["event_hash"] != expected
                or row["verdict"] != getattr(actual_verdict, "value", None)
                or row["discrepancy"] != actual_discrepancy
                or row["rationale"] != actual_rationale
            ):
                return {
                    "valid": False,
                    "checked": evidence_id - 1,
                    "broken_at": evidence_id,
                }
            previous = row["event_hash"]

        return {"valid": True, "checked": len(rows), "head": previous}
