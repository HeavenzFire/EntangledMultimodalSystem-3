"""Privacy-preserving safeguarding workflow for UF-24.

This module is a reference implementation, not a production deployment.
Case state is in-memory and is lost on process restart; persistence and identity
must be supplied by a separately reviewed deployment adapter.
This module records non-identifying safeguarding signals for trained human review.
It is not a detector, investigative tool, victim database, or automatic reporting system.
Never put names, contact details, precise locations, free-text narratives, images, or
unredacted evidence into this module or its event ledger.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Protocol, Tuple


EVENT_SCHEMA = "heavenzfire.event.v1"
_SIGNAL_TYPES = {
    "coercion_concern",
    "missing_person_referral",
    "online_exploitation_concern",
    "unsafe_work_concern",
    "other_safeguarding_concern",
}
_URGENCY = {"low", "urgent", "immediate"}
_SOURCES = {
    "self_disclosure",
    "trusted_partner",
    "trained_observer",
    "public_authority",
    "unknown",
}
_REVIEW_DECISIONS = {
    "accept_for_human_followup",
    "insufficient_information",
    "duplicate",
    "out_of_scope",
}
_REFERRAL_ROUTES = {
    "national_hotline",
    "local_child_protection",
    "law_enforcement",
    "trusted_service_provider",
}
_EVIDENCE_REF = re.compile(r"^evr_[A-Za-z0-9_-]{8,64}$")
_ACTOR_REF = re.compile(r"^actor_[A-Za-z0-9_-]{8,64}$")
_CASE_REF = re.compile(r"^case_[a-f0-9]{32}$")

_EVENT_FIELDS = {
    "uf24.signal_received": {"signal_type", "urgency", "source", "evidence_refs", "status"},
    "uf24.human_reviewed": {"decision"},
    "uf24.referral_recorded": {"route", "action"},
}


def _validate_event_payload(event_type: str, payload: Mapping[str, Any]) -> None:
    expected = _EVENT_FIELDS.get(event_type)
    if expected is None or set(payload) != expected:
        raise SafeguardingError("event type or payload fields are not allowlisted")
    if event_type == "uf24.signal_received":
        if (payload["signal_type"] not in _SIGNAL_TYPES
                or payload["urgency"] not in _URGENCY
                or payload["source"] not in _SOURCES
                or payload["status"] != "pending_review"):
            raise SafeguardingError("invalid signal event values")
        _validate_evidence_refs(payload["evidence_refs"])
    elif event_type == "uf24.human_reviewed":
        if payload["decision"] not in _REVIEW_DECISIONS:
            raise SafeguardingError("invalid review event value")
    elif event_type == "uf24.referral_recorded":
        if (payload["route"] not in _REFERRAL_ROUTES
                or payload["action"] != "human_initiated_referral"):
            raise SafeguardingError("invalid referral event values")



class SafeguardingError(ValueError):
    """Raised when a safeguarding action violates the safety contract."""


class LedgerError(RuntimeError):
    """Raised when the append-only ledger cannot be safely verified or written."""


class EventSink(Protocol):
    def append(self, event_type: str, case_id: str, actor_ref: str,
               payload: Mapping[str, Any]) -> Mapping[str, Any]:
        ...


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _canonical(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True).encode("utf-8")


def _validate_actor(actor_ref: str) -> None:
    if not isinstance(actor_ref, str) or not _ACTOR_REF.fullmatch(actor_ref):
        raise SafeguardingError("actor_ref must be an opaque actor_ reference")


def _validate_evidence_refs(values: Iterable[str]) -> Tuple[str, ...]:
    refs = tuple(values)
    if len(refs) > 20:
        raise SafeguardingError("at most 20 opaque evidence references are allowed")
    if len(set(refs)) != len(refs):
        raise SafeguardingError("evidence references must be unique")
    if any(not isinstance(item, str) or not _EVIDENCE_REF.fullmatch(item) for item in refs):
        raise SafeguardingError("evidence refs must be opaque evr_ identifiers, never URLs or paths")
    return refs


class HashChainJsonlLedger:
    """Local append-only JSONL ledger; stores event metadata, never case narratives."""

    def __init__(self, path: str):
        if not path:
            raise LedgerError("ledger path is required")
        self.path = os.path.abspath(path)
        self._lock = threading.RLock()
        parent = os.path.dirname(self.path)
        os.makedirs(parent, mode=0o700, exist_ok=True)
        if os.path.exists(self.path) and os.path.islink(self.path):
            raise LedgerError("ledger path must not be a symbolic link")
        if os.path.exists(self.path):
            self.verify()

    def _read_events(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.path):
            return []
        events: List[Dict[str, Any]] = []
        with open(self.path, "r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise LedgerError("malformed ledger line %d" % line_number) from exc
                if not isinstance(event, dict):
                    raise LedgerError("ledger line %d is not an object" % line_number)
                events.append(event)
        return events

    def verify(self) -> bool:
        with self._lock:
            previous = "0" * 64
            for index, event in enumerate(self._read_events(), 1):
                supplied_hash = event.get("event_hash")
                unsigned = {key: value for key, value in event.items() if key != "event_hash"}
                expected = hashlib.sha256(_canonical(unsigned)).hexdigest()
                if event.get("schema") != EVENT_SCHEMA:
                    raise LedgerError("unsupported event schema at line %d" % index)
                try:
                    _validate_actor(event.get("actor_ref"))
                    if not _CASE_REF.fullmatch(event.get("case_id", "")):
                        raise SafeguardingError("invalid case reference")
                    _validate_event_payload(event.get("event_type"), event.get("payload", {}))
                except (SafeguardingError, TypeError, KeyError) as exc:
                    raise LedgerError("invalid event payload at line %d" % index) from exc
                if event.get("previous_hash") != previous or supplied_hash != expected:
                    raise LedgerError("hash-chain integrity failure at line %d" % index)
                previous = supplied_hash
            return True

    def append(self, event_type: str, case_id: str, actor_ref: str,
               payload: Mapping[str, Any]) -> Mapping[str, Any]:
        _validate_actor(actor_ref)
        if not _CASE_REF.fullmatch(case_id):
            raise SafeguardingError("invalid case reference")
        _validate_event_payload(event_type, payload)
        with self._lock:
            self.verify()
            events = self._read_events()
            previous = events[-1]["event_hash"] if events else "0" * 64
            unsigned = {
                "schema": EVENT_SCHEMA,
                "event_id": "evt_" + uuid.uuid4().hex,
                "occurred_at": _utc_now(),
                "event_type": event_type,
                "case_id": case_id,
                "actor_ref": actor_ref,
                "payload": dict(payload),
                "previous_hash": previous,
            }
            event = dict(unsigned)
            event["event_hash"] = hashlib.sha256(_canonical(unsigned)).hexdigest()
            encoded = _canonical(event) + b"\n"
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            descriptor = os.open(self.path, flags, 0o600)
            try:
                remaining = memoryview(encoded)
                while remaining:
                    written = os.write(descriptor, remaining)
                    if written <= 0:
                        raise LedgerError("short write while appending ledger event")
                    remaining = remaining[written:]
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            return event


class TraffickingWatch:
    """Minimal case-state machine with deny-by-default role checks."""

    def __init__(self, ledger: EventSink, authorizer: Optional[Any] = None):
        self._ledger = ledger
        self._authorizer = authorizer
        self._cases: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()

    def _require_access(self, role: str, actor_ref: str, action: str, allowed: set) -> None:
        _validate_actor(actor_ref)
        if (role not in allowed or self._authorizer is None
                or not callable(self._authorizer)
                or not self._authorizer(actor_ref, role, action)):
            raise SafeguardingError("access denied: trusted authorization is required")

    def intake(self, *, role: str, actor_ref: str, signal_type: str,
               urgency: str, source: str,
               evidence_refs: Iterable[str] = ()) -> str:
        self._require_access(role, actor_ref, "intake",
                             {"trained_intake_worker", "safeguarding_supervisor"})
        if signal_type not in _SIGNAL_TYPES:
            raise SafeguardingError("unsupported signal type")
        if urgency not in _URGENCY:
            raise SafeguardingError("unsupported urgency")
        if source not in _SOURCES:
            raise SafeguardingError("unsupported source category")
        refs = _validate_evidence_refs(evidence_refs)
        case_id = "case_" + uuid.uuid4().hex
        record = {
            "status": "pending_review",
            "signal_type": signal_type,
            "urgency": urgency,
            "source": source,
            "evidence_refs": refs,
        }
        with self._lock:
            self._ledger.append("uf24.signal_received", case_id, actor_ref, {
                "signal_type": signal_type,
                "urgency": urgency,
                "source": source,
                "evidence_refs": list(refs),
                "status": "pending_review",
            })
            self._cases[case_id] = record
        return case_id

    def review(self, *, role: str, actor_ref: str, case_id: str,
               decision: str) -> str:
        self._require_access(role, actor_ref, "review", {"safeguarding_supervisor"})
        if decision not in _REVIEW_DECISIONS:
            raise SafeguardingError("unsupported review decision")
        with self._lock:
            case = self._cases.get(case_id)
            if case is None or case["status"] != "pending_review":
                raise SafeguardingError("case is unavailable or not pending review")
            self._ledger.append("uf24.human_reviewed", case_id, actor_ref, {
                "decision": decision,
            })
            case["status"] = "reviewed"
            case["review_decision"] = decision
        return case["status"]

    def record_referral(self, *, role: str, actor_ref: str, case_id: str,
                        route: str) -> str:
        self._require_access(role, actor_ref, "record_referral", {"safeguarding_supervisor"})
        if route not in _REFERRAL_ROUTES:
            raise SafeguardingError("unsupported referral route")
        with self._lock:
            case = self._cases.get(case_id)
            if (case is None or case["status"] != "reviewed"
                    or case.get("review_decision") != "accept_for_human_followup"):
                raise SafeguardingError("human acceptance is required before recording referral")
            self._ledger.append("uf24.referral_recorded", case_id, actor_ref, {
                "route": route,
                "action": "human_initiated_referral",
            })
            case["status"] = "referred"
        return case["status"]

    def status(self, *, role: str, actor_ref: str, case_id: str) -> str:
        self._require_access(role, actor_ref, "read_status",
                            {"safeguarding_supervisor", "safeguarding_auditor"})
        with self._lock:
            case = self._cases.get(case_id)
            if case is None:
                raise SafeguardingError("case not found")
            return str(case["status"])
