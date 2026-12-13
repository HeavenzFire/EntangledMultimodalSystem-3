"""Local-first, consent-governed, provenance-aware memorial archive.

Standard-library only. This is a domain layer, not an authentication system,
encrypted database, legal review, or substitute for human editorial judgment.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union


class ArchiveError(Exception):
    """Base class for archive errors."""


class ValidationError(ArchiveError):
    """An input or archive invariant is invalid."""


class AuthorizationError(ArchiveError):
    """The declared role cannot perform this operation."""


CONSENT = {"unknown", "pending", "granted", "restricted", "denied", "withdrawn"}
SCOPES = {"private", "restricted", "public"}
EVIDENCE = {"documented_history", "first_person_testimony", "interpretation",
            "mythology", "unknown", "contested"}
ROLES = {"reader", "archivist", "reviewer"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _text(value: str, field: str, limit: int = 100_000) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(field + " must be non-empty text")
    value = value.strip()
    if len(value) > limit or "\x00" in value:
        raise ValidationError(field + " exceeds its limit or contains a null byte")
    return value


class ArchiveStore:
    """SQLite archive. Caller roles are policy inputs, not authenticated identities."""

    def __init__(self, database: Union[str, Path] = "memorial_archive.sqlite3") -> None:
        self.database = str(database)
        if self.database != ":memory:":
            Path(self.database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.database, timeout=10, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.execute("PRAGMA secure_delete=ON")
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript("""
        CREATE TABLE IF NOT EXISTS records(
          id TEXT PRIMARY KEY, title TEXT NOT NULL, body TEXT NOT NULL,
          consent_state TEXT NOT NULL, publication_scope TEXT NOT NULL,
          attribution TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
          version INTEGER NOT NULL DEFAULT 1, withdrawn INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS sources(
          id TEXT PRIMARY KEY, record_id TEXT NOT NULL REFERENCES records(id) ON DELETE CASCADE,
          source_type TEXT NOT NULL, citation TEXT NOT NULL, creator TEXT,
          source_date TEXT, access_note TEXT, created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS claims(
          id TEXT PRIMARY KEY, record_id TEXT NOT NULL REFERENCES records(id) ON DELETE CASCADE,
          statement TEXT NOT NULL, evidence_class TEXT NOT NULL,
          source_id TEXT REFERENCES sources(id) ON DELETE SET NULL,
          attribution TEXT, created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS revisions(
          id TEXT PRIMARY KEY, record_id TEXT NOT NULL REFERENCES records(id) ON DELETE CASCADE,
          version INTEGER NOT NULL, title TEXT NOT NULL, body TEXT NOT NULL,
          changed_at TEXT NOT NULL, change_reason TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS corrections(
          id TEXT PRIMARY KEY, record_id TEXT NOT NULL REFERENCES records(id) ON DELETE CASCADE,
          proposed_title TEXT, proposed_body TEXT, rationale TEXT NOT NULL,
          submitted_by TEXT NOT NULL, submitted_at TEXT NOT NULL,
          status TEXT NOT NULL CHECK(status IN ('pending','accepted','rejected')),
          reviewed_by TEXT, reviewed_at TEXT, review_note TEXT
        );
        CREATE TABLE IF NOT EXISTS events(
          sequence INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT NOT NULL UNIQUE,
          occurred_at TEXT NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL,
          record_id TEXT, metadata TEXT NOT NULL, previous_hash TEXT NOT NULL,
          event_hash TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_records_access
          ON records(consent_state,publication_scope,withdrawn);
        CREATE INDEX IF NOT EXISTS idx_claims_record ON claims(record_id);
        CREATE INDEX IF NOT EXISTS idx_sources_record ON sources(record_id);
        CREATE INDEX IF NOT EXISTS idx_corrections_status ON corrections(record_id,status);
        """)
        self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> "ArchiveStore":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @staticmethod
    def _role(role: str, allowed: Iterable[str]) -> None:
        if role not in ROLES or role not in set(allowed):
            raise AuthorizationError("Declared role is not authorized")

    def _event(self, actor: str, action: str, record_id: Optional[str],
               metadata: Dict[str, Any]) -> None:
        actor = _text(actor, "actor", 160)
        previous = self._db.execute(
            "SELECT event_hash FROM events ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        prior = previous[0] if previous else "0" * 64
        payload = {"event_id": str(uuid.uuid4()), "occurred_at": _now(),
                   "actor": actor, "action": action, "record_id": record_id,
                   "metadata": metadata, "previous_hash": prior}
        digest = hashlib.sha256(_json(payload).encode("utf-8")).hexdigest()
        self._db.execute(
            "INSERT INTO events(event_id,occurred_at,actor,action,record_id,metadata,previous_hash,event_hash) VALUES(?,?,?,?,?,?,?,?)",
            (payload["event_id"], payload["occurred_at"], actor, action, record_id,
             _json(metadata), prior, digest))

    def _active(self, record_id: str) -> sqlite3.Row:
        row = self._db.execute(
            "SELECT * FROM records WHERE id=? AND withdrawn=0", (record_id,)
        ).fetchone()
        if not row:
            raise ValidationError("Record does not exist or has been withdrawn")
        return row

    def create_record(self, *, title: str, body: str, actor: str,
                      consent_state: str = "unknown",
                      publication_scope: str = "private",
                      attribution: Optional[str] = None,
                      role: str = "archivist") -> str:
        self._role(role, {"archivist", "reviewer"})
        title, body = _text(title, "title", 500), _text(body, "body")
        if consent_state not in CONSENT or consent_state in {"denied", "withdrawn"}:
            raise ValidationError("Invalid initial consent state")
        if publication_scope not in SCOPES:
            raise ValidationError("Invalid publication scope")
        if publication_scope == "public" and consent_state != "granted":
            raise ValidationError("Public records require explicit granted consent")
        record_id, now = str(uuid.uuid4()), _now()
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO records(id,title,body,consent_state,publication_scope,attribution,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
                (record_id, title, body, consent_state, publication_scope, attribution, now, now))
            self._event(actor, "record.created", record_id,
                        {"consent_state": consent_state, "publication_scope": publication_scope})
        return record_id

    def set_consent(self, record_id: str, *, consent_state: str,
                    publication_scope: str, actor: str, authority_note: str,
                    role: str = "reviewer") -> None:
        self._role(role, {"reviewer"})
        if consent_state not in CONSENT or consent_state == "withdrawn":
            raise ValidationError("Use withdraw_consent for withdrawal")
        if publication_scope not in SCOPES:
            raise ValidationError("Invalid publication scope")
        note = _text(authority_note, "authority_note", 2000)
        if publication_scope == "public" and consent_state != "granted":
            raise ValidationError("Public access requires explicit granted consent")
        if consent_state == "denied" and publication_scope != "private":
            raise ValidationError("Denied consent requires private scope")
        with self._lock, self._db:
            current = self._active(record_id)
            if current["consent_state"] == "denied" and consent_state != "denied":
                raise ValidationError("Denied consent cannot be reopened on this record")
            if consent_state == "denied":
                # A denial is not a private-retention license: purge the submitted content.
                for table in ("sources", "claims", "revisions", "corrections"):
                    self._db.execute("DELETE FROM " + table + " WHERE record_id=?", (record_id,))
                self._db.execute(
                    "UPDATE records SET title='[CONSENT DENIED]',body='',consent_state='denied',publication_scope='private',attribution=NULL,withdrawn=1,updated_at=?,version=version+1 WHERE id=?",
                    (_now(), record_id))
                self._event(actor, "consent.denied_and_content_purged", record_id, {"purged": True})
                return
            self._db.execute(
                "UPDATE records SET consent_state=?,publication_scope=?,updated_at=? WHERE id=?",
                (consent_state, publication_scope, _now(), record_id))
            # Store a digest, not the potentially sensitive authority note.
            self._event(actor, "consent.updated", record_id, {
                "consent_state": consent_state, "publication_scope": publication_scope,
                "authority_note_sha256": hashlib.sha256(note.encode("utf-8")).hexdigest()})

    def add_source(self, record_id: str, *, source_type: str, citation: str,
                   actor: str, creator: Optional[str] = None,
                   source_date: Optional[str] = None, access_note: Optional[str] = None,
                   role: str = "archivist") -> str:
        self._role(role, {"archivist", "reviewer"})
        source_type, citation = _text(source_type, "source_type", 120), _text(citation, "citation", 4000)
        source_id = str(uuid.uuid4())
        with self._lock, self._db:
            self._active(record_id)
            self._db.execute(
                "INSERT INTO sources(id,record_id,source_type,citation,creator,source_date,access_note,created_at) VALUES(?,?,?,?,?,?,?,?)",
                (source_id, record_id, source_type, citation, creator, source_date, access_note, _now()))
            self._event(actor, "source.added", record_id,
                        {"source_id": source_id, "source_type": source_type})
        return source_id

    def add_claim(self, record_id: str, *, statement: str, evidence_class: str,
                  actor: str, source_id: Optional[str] = None,
                  attribution: Optional[str] = None,
                  role: str = "archivist") -> str:
        self._role(role, {"archivist", "reviewer"})
        statement = _text(statement, "statement", 8000)
        if evidence_class not in EVIDENCE:
            raise ValidationError("Unknown evidence class")
        if evidence_class == "documented_history" and not source_id:
            raise ValidationError("Documented history requires a provenance source")
        claim_id = str(uuid.uuid4())
        with self._lock, self._db:
            self._active(record_id)
            if source_id and not self._db.execute(
                "SELECT 1 FROM sources WHERE id=? AND record_id=?", (source_id, record_id)
            ).fetchone():
                raise ValidationError("Source must belong to this record")
            self._db.execute(
                "INSERT INTO claims(id,record_id,statement,evidence_class,source_id,attribution,created_at) VALUES(?,?,?,?,?,?,?)",
                (claim_id, record_id, statement, evidence_class, source_id, attribution, _now()))
            self._event(actor, "claim.added", record_id,
                        {"claim_id": claim_id, "evidence_class": evidence_class})
        return claim_id

    def submit_correction(self, record_id: str, *, rationale: str,
                          submitted_by: str, proposed_title: Optional[str] = None,
                          proposed_body: Optional[str] = None,
                          role: str = "archivist") -> str:
        self._role(role, {"archivist", "reviewer"})
        rationale = _text(rationale, "rationale", 4000)
        if proposed_title is None and proposed_body is None:
            raise ValidationError("A correction must change a title and/or body")
        if proposed_title is not None:
            proposed_title = _text(proposed_title, "proposed_title", 500)
        if proposed_body is not None:
            proposed_body = _text(proposed_body, "proposed_body")
        correction_id = str(uuid.uuid4())
        with self._lock, self._db:
            self._active(record_id)
            self._db.execute(
                "INSERT INTO corrections(id,record_id,proposed_title,proposed_body,rationale,submitted_by,submitted_at,status) VALUES(?,?,?,?,?,?,?,'pending')",
                (correction_id, record_id, proposed_title, proposed_body, rationale,
                 _text(submitted_by, "submitted_by", 160), _now()))
            self._event(submitted_by, "correction.submitted", record_id,
                        {"correction_id": correction_id})
        return correction_id

    def review_correction(self, correction_id: str, *, decision: str,
                          reviewer: str, review_note: str,
                          role: str = "reviewer") -> None:
        self._role(role, {"reviewer"})
        if decision not in {"accepted", "rejected"}:
            raise ValidationError("Decision must be accepted or rejected")
        reviewer, review_note = _text(reviewer, "reviewer", 160), _text(review_note, "review_note", 4000)
        with self._lock, self._db:
            c = self._db.execute("SELECT * FROM corrections WHERE id=?", (correction_id,)).fetchone()
            if not c or c["status"] != "pending":
                raise ValidationError("Correction is missing or no longer pending")
            if c["submitted_by"] == reviewer:
                raise AuthorizationError("Correction authors cannot review their own submissions")
            record = self._active(c["record_id"])
            if decision == "accepted":
                self._db.execute(
                    "INSERT INTO revisions(id,record_id,version,title,body,changed_at,change_reason) VALUES(?,?,?,?,?,?,?)",
                    (str(uuid.uuid4()), record["id"], record["version"], record["title"],
                     record["body"], _now(), c["rationale"]))
                self._db.execute(
                    "UPDATE records SET title=?,body=?,version=version+1,updated_at=? WHERE id=?",
                    (c["proposed_title"] or record["title"],
                     c["proposed_body"] or record["body"], _now(), record["id"]))
            self._db.execute(
                "UPDATE corrections SET status=?,reviewed_by=?,reviewed_at=?,review_note=? WHERE id=?",
                (decision, reviewer, _now(), review_note, correction_id))
            self._event(reviewer, "correction." + decision, record["id"],
                        {"correction_id": correction_id})

    def withdraw_consent(self, record_id: str, *, actor: str,
                         authority_note: str, role: str = "reviewer") -> None:
        """Purge active narrative/evidence and retain a minimal tombstone.

        secure_delete is enabled, but SSD wear-leveling, snapshots, WAL files,
        backups and exported copies require separate retention/erasure handling.
        The audit chain stores neither the narrative nor the authority note.
        """
        self._role(role, {"reviewer"})
        _text(authority_note, "authority_note", 2000)
        with self._lock, self._db:
            self._active(record_id)
            for table in ("sources", "claims", "revisions", "corrections"):
                self._db.execute("DELETE FROM " + table + " WHERE record_id=?", (record_id,))
            self._db.execute(
                "UPDATE records SET title='[WITHDRAWN]',body='',consent_state='withdrawn',publication_scope='private',attribution=NULL,withdrawn=1,updated_at=?,version=version+1 WHERE id=?",
                (_now(), record_id))
            self._event(actor, "consent.withdrawn_and_content_purged", record_id, {"purged": True})

    def get_record(self, record_id: str, *, role: str = "reader") -> Dict[str, Any]:
        if role not in ROLES:
            raise AuthorizationError("Unknown role")
        with self._lock:
            row = self._active(record_id)
            if role == "reader" and not (
                row["consent_state"] == "granted" and row["publication_scope"] == "public"
            ):
                raise AuthorizationError("Record is not approved for public access")
            result = dict(row)
            if role == "reader":
                # Do not expose internal source custodians or access restrictions publicly.
                result["sources"] = [dict(r) for r in self._db.execute(
                    "SELECT id,source_type,citation,source_date,created_at FROM sources WHERE record_id=? ORDER BY created_at",
                    (record_id,))]
            else:
                result["sources"] = [dict(r) for r in self._db.execute(
                    "SELECT id,source_type,citation,creator,source_date,access_note,created_at FROM sources WHERE record_id=? ORDER BY created_at",
                    (record_id,))]
            result["claims"] = [dict(r) for r in self._db.execute(
                "SELECT id,statement,evidence_class,source_id,attribution,created_at FROM claims WHERE record_id=? ORDER BY created_at",
                (record_id,))]
            return result

    def search(self, query: str, *, role: str = "reader", limit: int = 25) -> List[Dict[str, Any]]:
        """Offline literal-substring search; public readers see only public records."""
        if role not in ROLES:
            raise AuthorizationError("Unknown role")
        query = _text(query, "query", 500).casefold()
        if not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValidationError("Limit must be an integer from 1 to 100")
        with self._lock:
            sql = "SELECT id,title,body,consent_state,publication_scope,version,updated_at FROM records WHERE withdrawn=0"
            if role == "reader":
                sql += " AND consent_state='granted' AND publication_scope='public'"
            rows = self._db.execute(sql + " ORDER BY updated_at DESC").fetchall()
            found = []
            for row in rows:
                claims = self._db.execute(
                    "SELECT statement FROM claims WHERE record_id=?", (row["id"],)).fetchall()
                haystack = " ".join([row["title"], row["body"]] + [c[0] for c in claims]).casefold()
                if query in haystack:
                    found.append({k: row[k] for k in
                                  ("id", "title", "consent_state", "publication_scope", "version", "updated_at")})
                    if len(found) == limit:
                        break
            return found

    def backup_to(self, destination: Union[str, Path]) -> str:
        """Create a consistent local SQLite snapshot without overwriting a backup."""
        target_path = Path(destination).expanduser().resolve()
        if self.database != ":memory:" and target_path == Path(self.database).expanduser().resolve():
            raise ValidationError("Backup destination must differ from the live database")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if target_path.exists():
            raise ValidationError("Refusing to overwrite an existing backup")
        target = sqlite3.connect(str(target_path))
        try:
            with self._lock:
                self._db.backup(target)
            check = target.execute("PRAGMA integrity_check").fetchone()[0]
            if check != "ok":
                raise ArchiveError("Backup integrity check failed: " + str(check))
        finally:
            target.close()
        return str(target_path)

    def integrity_check(self) -> Dict[str, Any]:
        """Check SQLite structure, foreign keys, and the application event chain."""
        with self._lock:
            sqlite_result = self._db.execute("PRAGMA integrity_check").fetchone()[0]
            foreign_key_errors = [tuple(row) for row in self._db.execute("PRAGMA foreign_key_check")]
        chain = self.verify_event_chain()
        return {"sqlite": sqlite_result, "foreign_key_errors": foreign_key_errors,
                "event_chain": chain,
                "valid": sqlite_result == "ok" and not foreign_key_errors and chain["valid"]}

    def verify_event_chain(self) -> Dict[str, Any]:
        """Detect event edits or broken links; not resistant to a privileged full rewrite."""
        with self._lock:
            rows = self._db.execute("SELECT * FROM events ORDER BY sequence").fetchall()
        previous = "0" * 64
        for row in rows:
            payload = {"event_id": row["event_id"], "occurred_at": row["occurred_at"],
                       "actor": row["actor"], "action": row["action"],
                       "record_id": row["record_id"], "metadata": json.loads(row["metadata"]),
                       "previous_hash": row["previous_hash"]}
            expected = hashlib.sha256(_json(payload).encode("utf-8")).hexdigest()
            if row["previous_hash"] != previous or row["event_hash"] != expected:
                return {"valid": False, "events_checked": row["sequence"],
                        "failed_sequence": row["sequence"]}
            previous = row["event_hash"]
        return {"valid": True, "events_checked": len(rows), "head_hash": previous}

    def export_record(self, record_id: str, *, role: str = "reader") -> str:
        return _json(self.get_record(record_id, role=role))
