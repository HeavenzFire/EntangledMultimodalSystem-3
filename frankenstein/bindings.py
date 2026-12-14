"""Fail-closed capability binding gate with tamper-evident local audit events.

The gate authorizes only explicitly configured binding/capability pairs. It does
not execute tools, infer trust from model agreement, or persist binding values.
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import IntEnum
from pathlib import Path
from typing import Any, Mapping


EVENT_SCHEMA = "heavenzfire.event.v1"
GENESIS_HASH = "0" * 64


class GateDecision(IntEnum):
    DENY = -1
    ABSTAIN = 0
    ALLOW = 1


@dataclass(frozen=True)
class BindingRule:
    """An explicit binding/capability rule with trusted provenance identifiers."""

    capabilities: frozenset[str]
    provenance_sources: frozenset[str] = frozenset()
    require_provenance: bool = True

    def __post_init__(self) -> None:
        if not self.capabilities or any(not item.strip() for item in self.capabilities):
            raise ValueError("each binding rule needs non-empty capabilities")
        if self.require_provenance and not self.provenance_sources:
            raise ValueError("required provenance must have an explicit source allowlist")
        if any(not item.strip() for item in self.provenance_sources):
            raise ValueError("provenance source identifiers must be non-empty")


@dataclass(frozen=True)
class BindingRequest:
    binding: str
    capability: str
    principal: str
    provenance: str | None
    value: Any = None


@dataclass(frozen=True)
class GateResult:
    decision: GateDecision
    reason: str
    event: Mapping[str, Any] | None = None

    @property
    def allowed(self) -> bool:
        return self.decision is GateDecision.ALLOW


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _value_digest(value: Any) -> str:
    """Hash a JSON-compatible value without writing the value to the ledger."""
    try:
        encoded = _canonical_json({"value": value})
    except (TypeError, ValueError):
        encoded = repr(type(value).__name__).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class JsonlEventLedger:
    """Append-only, hash-chained JSONL ledger; use one writer per ledger path."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)

    def _last_hash(self) -> str:
        if not self.path.exists():
            return GENESIS_HASH
        previous = GENESIS_HASH
        with self.path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    event = json.loads(line)
                    claimed = event.pop("event_hash")
                except (json.JSONDecodeError, KeyError) as exc:
                    raise ValueError(f"invalid ledger event at line {line_number}") from exc
                if event.get("previous_hash") != previous:
                    raise ValueError(f"broken ledger chain at line {line_number}")
                actual = hashlib.sha256(_canonical_json(event)).hexdigest()
                if not isinstance(claimed, str) or claimed != actual:
                    raise ValueError(f"ledger hash mismatch at line {line_number}")
                previous = claimed
        return previous

    def append(self, fields: Mapping[str, Any]) -> dict[str, Any]:
        previous = self._last_hash()
        event = {
            **dict(fields),
            "schema": EVENT_SCHEMA,
            "event_id": str(uuid.uuid4()),
            "occurred_at": datetime.now(timezone.utc).isoformat(),
            "event_type": "binding.gate.decision",
            "previous_hash": previous,
        }
        event["event_hash"] = hashlib.sha256(_canonical_json(event)).hexdigest()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(self.path, flags, 0o600)
        try:
            payload = _canonical_json(event) + b"\n"
            offset = 0
            while offset < len(payload):
                offset += os.write(fd, payload[offset:])
            os.fsync(fd)
        finally:
            os.close(fd)
        return event


class BindingGate:
    """Deterministic ternary gate for model/tool binding authorization."""

    def __init__(
        self,
        rules: Mapping[str, BindingRule],
        ledger: JsonlEventLedger | None = None,
    ) -> None:
        self._rules = dict(rules)
        self._ledger = ledger

    def evaluate(self, request: BindingRequest) -> GateResult:
        decision, reason = self._decide(request)
        event = None
        if self._ledger is not None:
            valid_request = isinstance(request, BindingRequest)
            try:
                event = self._ledger.append(
                    {
                        "binding": request.binding if valid_request and isinstance(request.binding, str) else "<invalid>",
                        "capability": request.capability if valid_request and isinstance(request.capability, str) else "<invalid>",
                        "principal": request.principal if valid_request and isinstance(request.principal, str) else "<invalid>",
                        "decision": int(decision),
                        "reason": reason,
                        "provenance_present": bool(request.provenance) if valid_request else False,
                        "value_sha256": _value_digest(request.value) if valid_request else _value_digest(None),
                    }
                )
            except (OSError, ValueError):
                return GateResult(GateDecision.DENY, "audit_unavailable")
        return GateResult(decision, reason, event)

    def _decide(self, request: BindingRequest) -> tuple[GateDecision, str]:
        if not isinstance(request, BindingRequest):
            return GateDecision.DENY, "invalid_request_type"
        if not all(
            isinstance(item, str) and item.strip()
            for item in (request.binding, request.capability, request.principal)
        ):
            return GateDecision.DENY, "invalid_identity_or_scope"
        rule = self._rules.get(request.binding)
        if rule is None:
            return GateDecision.DENY, "binding_not_allowlisted"
        if request.capability not in rule.capabilities:
            return GateDecision.DENY, "capability_not_allowlisted"
        if rule.require_provenance:
            if not (isinstance(request.provenance, str) and request.provenance.strip()):
                return GateDecision.ABSTAIN, "provenance_required"
            if request.provenance not in rule.provenance_sources:
                return GateDecision.DENY, "provenance_not_allowlisted"
        try:
            _canonical_json({"value": request.value})
        except (TypeError, ValueError):
            return GateDecision.DENY, "non_json_binding_value"
        return GateDecision.ALLOW, "explicit_rule_match"
