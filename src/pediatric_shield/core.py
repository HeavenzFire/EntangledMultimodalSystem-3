"""Pediatric Shield policy core: narrow, privacy-first decision support.

It does not monitor children, infer abuse or risk, diagnose, contact authorities,
or make care/enforcement decisions.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

EVENT_SCHEMA = "heavenzfire.event.v1"
POLICY_VERSION = "uf-23.1"
ALLOWED_ACTIONS = frozenset({
    "display_public_safety_resources",
    "create_human_review_task",
})
ALLOWED_DATA_CATEGORIES = frozenset({"policy_code", "risk_level_code"})
REASON_CODES = frozenset({
    "ALLOW_MINIMAL_SUPPORT", "DENY_UNSUPPORTED_ACTION", "DENY_UNAPPROVED_DATA",
    "DENY_MISSING_CONSENT", "DENY_INVALID_CONSENT", "DENY_EXPIRED_CONSENT",
    "DENY_REVOKED_CONSENT", "DENY_CHILD_ASSENT_REQUIRED",
    "DENY_HUMAN_REVIEW_REQUIRED", "DENY_LEDGER_UNAVAILABLE",
})


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamps must be timezone-aware")
    return value.astimezone(timezone.utc)


class Decision(str, Enum):
    ALLOW = "ALLOW"
    DENY = "DENY"
    ESCALATE = "ESCALATE"


@dataclass(frozen=True)
class ConsentGrant:
    """Minimal consent assertion; never store a child's identity here.

    guardian_verified must come from a trusted out-of-band process. This module
    does not perform identity, age, legal-authority, or legal-sufficiency checks.
    """
    purpose: str
    guardian_verified: bool
    granted_at: datetime
    expires_at: datetime
    revoked: bool = False
    child_assent_required: bool = True
    child_assent: bool = False

    def valid_for(self, purpose: str, now: datetime) -> Tuple[bool, str]:
        try:
            granted_at = _as_utc(self.granted_at)
            expires_at = _as_utc(self.expires_at)
            current = _as_utc(now)
        except (TypeError, ValueError):
            return False, "DENY_INVALID_CONSENT"
        if self.revoked:
            return False, "DENY_REVOKED_CONSENT"
        if not self.guardian_verified or not self.purpose or self.purpose != purpose:
            return False, "DENY_INVALID_CONSENT"
        if granted_at > current or expires_at <= current or expires_at <= granted_at:
            return False, "DENY_EXPIRED_CONSENT"
        if self.child_assent_required and not self.child_assent:
            return False, "DENY_CHILD_ASSENT_REQUIRED"
        return True, "ALLOW_MINIMAL_SUPPORT"


@dataclass(frozen=True)
class SafetyRequest:
    """Structured policy input only; do not pass names, narratives, or content."""
    purpose: str
    action: str
    data_categories: Tuple[str, ...] = ()
    consent: Optional[ConsentGrant] = None
    human_reviewed: bool = False
    requires_human_review: bool = True


@dataclass(frozen=True)
class ShieldResult:
    decision: Decision
    reason_code: str
    policy_version: str = POLICY_VERSION


class HashChainLedger:
    """Append-only JSONL reference sink with a verifiable SHA-256 hash chain.

    It is local-only, not a production shared-ledger service. Production
    transport must implement append(event), authenticated writers, append-only
    access, protected storage/keys, and verified durability/availability.
    """
    GENESIS = "0" * 64

    def __init__(self, path: os.PathLike[str] | str) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _canonical(value: Dict[str, Any]) -> bytes:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")

    def append(self, event: Dict[str, Any]) -> str:
        self._validate_event(event)
        with self._lock:
            if not self.verify():
                raise ValueError("ledger integrity check failed")
            previous = self._last_hash()
            record = {"event": event, "previous_hash": previous}
            digest = hashlib.sha256(self._canonical(record)).hexdigest()
            record["record_hash"] = digest
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            return digest

    def _last_hash(self) -> str:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return self.GENESIS
        last = None
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    last = json.loads(line)
        if not isinstance(last, dict) or not isinstance(last.get("record_hash"), str):
            raise ValueError("ledger tail is invalid")
        return last["record_hash"]

    @staticmethod
    def _validate_event(event: Dict[str, Any]) -> None:
        expected = {"schema", "event_id", "occurred_at", "source", "event_type", "payload"}
        if not isinstance(event, dict) or set(event) != expected or event.get("schema") != EVENT_SCHEMA:
            raise ValueError("event envelope does not match heavenzfire.event.v1")
        if event.get("source") != "pediatric-shield" or event.get("event_type") != "pediatric.shield.decision":
            raise ValueError("unsupported event source or type")
        try:
            uuid.UUID(str(event["event_id"]))
            timestamp = datetime.fromisoformat(str(event["occurred_at"]).replace("Z", "+00:00"))
            _as_utc(timestamp)
        except (ValueError, TypeError, KeyError):
            raise ValueError("invalid event identity or timestamp")
        payload = event.get("payload")
        if not isinstance(payload, dict) or set(payload) != {"decision", "reason_code", "policy_version"}:
            raise ValueError("event payload contains unsupported fields")
        if payload["decision"] not in {item.value for item in Decision}:
            raise ValueError("invalid decision")
        if payload["reason_code"] not in REASON_CODES or payload["policy_version"] != POLICY_VERSION:
            raise ValueError("invalid policy metadata")

    def verify(self) -> bool:
        previous = self.GENESIS
        if not self.path.exists():
            return True
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if not isinstance(record, dict) or set(record) != {"event", "previous_hash", "record_hash"}:
                        return False
                    if record["previous_hash"] != previous:
                        return False
                    self._validate_event(record["event"])
                    unsigned = {"event": record["event"], "previous_hash": previous}
                    expected = hashlib.sha256(self._canonical(unsigned)).hexdigest()
                    if not hmac.compare_digest(expected, str(record["record_hash"])):
                        return False
                    previous = expected
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            return False
        return True


class PediatricShield:
    """Fail-closed policy gate with a minimal, privacy-safe audit event."""

    def __init__(self, event_sink: Optional[Callable[[Dict[str, Any]], Any]]) -> None:
        self._event_sink = event_sink

    def evaluate(self, request: SafetyRequest, now: Optional[datetime] = None) -> ShieldResult:
        current = now or _utc_now()
        try:
            current = _as_utc(current)
            result = self._decide(request, current)
        except (AttributeError, TypeError, ValueError):
            result = ShieldResult(Decision.DENY, "DENY_INVALID_CONSENT")
            current = _utc_now()
        event = {
            "schema": EVENT_SCHEMA,
            "event_id": str(uuid.uuid4()),
            "occurred_at": current.isoformat().replace("+00:00", "Z"),
            "source": "pediatric-shield",
            "event_type": "pediatric.shield.decision",
            "payload": {
                "decision": result.decision.value,
                "reason_code": result.reason_code,
                "policy_version": result.policy_version,
            },
        }
        # Audit failure must never turn an unverified request into ALLOW.
        if self._event_sink is None:
            return ShieldResult(Decision.DENY, "DENY_LEDGER_UNAVAILABLE")
        try:
            self._event_sink(event)
        except Exception:
            return ShieldResult(Decision.DENY, "DENY_LEDGER_UNAVAILABLE")
        return result

    @staticmethod
    def _decide(request: SafetyRequest, now: datetime) -> ShieldResult:
        if not isinstance(request, SafetyRequest):
            return ShieldResult(Decision.DENY, "DENY_UNSUPPORTED_ACTION")
        if request.action not in ALLOWED_ACTIONS:
            return ShieldResult(Decision.DENY, "DENY_UNSUPPORTED_ACTION")
        if not isinstance(request.data_categories, tuple) or any(
            category not in ALLOWED_DATA_CATEGORIES for category in request.data_categories
        ):
            return ShieldResult(Decision.DENY, "DENY_UNAPPROVED_DATA")
        if request.consent is None:
            return ShieldResult(Decision.DENY, "DENY_MISSING_CONSENT")
        valid, reason = request.consent.valid_for(request.purpose, now)
        if not valid:
            return ShieldResult(Decision.DENY, reason)
        if request.requires_human_review and not request.human_reviewed:
            return ShieldResult(Decision.ESCALATE, "DENY_HUMAN_REVIEW_REQUIRED")
        return ShieldResult(Decision.ALLOW, "ALLOW_MINIMAL_SUPPORT")
