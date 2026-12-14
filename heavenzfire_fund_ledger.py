"""Sovereign, append-only fund allocation ledger.

This module records proposals, human decisions, and externally evidenced
disbursements. It never initiates, schedules, or authorizes movement of money.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from functools import wraps
from pathlib import Path
from typing import Any

SCHEMA = "heavenzfire.event.v1"
GENESIS = "0" * 64
_ALLOWED_CURRENCIES = {
    "USD", "EUR", "GBP", "CAD", "AUD", "JPY", "CHF", "NZD", "MXN",
    "BRL", "INR", "ZAR", "SEK", "NOK", "DKK", "PLN", "SGD", "HKD",
}
_LOCK = threading.RLock()


def _synchronized(method):
    """Serialize state-check-plus-append operations within this process."""
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with _LOCK:
            return method(self, *args, **kwargs)
    return wrapper


class LedgerError(ValueError):
    """Raised when a ledger operation violates an invariant."""


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _money(value: Any) -> Decimal:
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise LedgerError("amount must be a valid decimal") from None
    if not amount.is_finite() or amount <= 0:
        raise LedgerError("amount must be finite and greater than zero")
    if amount.as_tuple().exponent < -2:
        raise LedgerError("amount supports at most two fractional digits")
    return amount


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _event_hash(event_without_hash: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(event_without_hash).encode("utf-8")).hexdigest()


class FundReallocationLedger:
    """JSONL event ledger with a SHA-256 hash chain and human approval gates."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _read_unlocked(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        events: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    raise LedgerError(f"blank line at {line_number}")
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise LedgerError(f"invalid JSON at line {line_number}: {exc}") from None
                if not isinstance(event, dict):
                    raise LedgerError(f"event at line {line_number} must be an object")
                events.append(event)
        return events

    def events(self) -> list[dict[str, Any]]:
        with _LOCK:
            return self._read_unlocked()

    def verify(self) -> dict[str, Any]:
        """Verify schema, sequence, unique IDs, and every hash-chain link."""
        with _LOCK:
            events = self._read_unlocked()
        previous = GENESIS
        seen: set[str] = set()
        for index, event in enumerate(events, 1):
            required = {"schema", "sequence", "event_id", "event_type", "occurred_at",
                        "actor_id", "payload", "previous_hash", "event_hash"}
            if set(event) != required:
                raise LedgerError(f"event {index} has unexpected or missing fields")
            if event["schema"] != SCHEMA or event["sequence"] != index:
                raise LedgerError(f"schema or sequence mismatch at event {index}")
            if event["event_id"] in seen:
                raise LedgerError(f"duplicate event_id at event {index}")
            if event["previous_hash"] != previous:
                raise LedgerError(f"broken previous_hash at event {index}")
            body = {key: value for key, value in event.items() if key != "event_hash"}
            actual = _event_hash(body)
            if event["event_hash"] != actual:
                raise LedgerError(f"event hash mismatch at event {index}")
            if not isinstance(event["payload"], dict) or not event["actor_id"]:
                raise LedgerError(f"invalid payload or actor at event {index}")
            seen.add(event["event_id"])
            previous = actual
        return {"valid": True, "schema": SCHEMA, "event_count": len(events),
                "head_hash": previous}

    def _append(self, event_type: str, actor_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        actor = str(actor_id).strip()
        if not actor:
            raise LedgerError("actor_id is required")
        with _LOCK:
            events = self._read_unlocked()
            # Never append to a ledger whose existing chain is invalid.
            self.verify()
            previous = events[-1]["event_hash"] if events else GENESIS
            body = {
                "schema": SCHEMA,
                "sequence": len(events) + 1,
                "event_id": str(uuid.uuid4()),
                "event_type": event_type,
                "occurred_at": _utc_now(),
                "actor_id": actor,
                "payload": payload,
                "previous_hash": previous,
            }
            event = {**body, "event_hash": _event_hash(body)}
            # Append + fsync: durable local record before returning success.
            with self.path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(_canonical(event) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            return event

    def _allocation_state(self, allocation_id: str) -> dict[str, Any]:
        matching = [e for e in self.events()
                    if e["payload"].get("allocation_id") == allocation_id]
        if not matching or matching[0]["event_type"] != "allocation.proposed":
            raise LedgerError("unknown allocation_id")
        proposal = matching[0]["payload"]
        decisions = [e for e in matching if e["event_type"] == "allocation.decision"]
        disbursements = [e for e in matching if e["event_type"] == "disbursement.evidenced"]
        reversals = [e for e in matching if e["event_type"] == "disbursement.reversed"]
        return {"proposal": proposal, "proposer": matching[0]["actor_id"],
                "decisions": decisions, "disbursements": disbursements,
                "reversals": reversals}

    @_synchronized
    def propose(self, *, actor_id: str, source: str, destination: str,
                amount: Any, currency: str, purpose: str,
                allocation_id: str | None = None) -> dict[str, Any]:
        source, destination = source.strip(), destination.strip()
        purpose = purpose.strip()
        currency = currency.strip().upper()
        allocation_id = (allocation_id or str(uuid.uuid4())).strip()
        value = _money(amount)
        if not source or not destination or source == destination:
            raise LedgerError("source and destination must be distinct non-empty identifiers")
        if currency not in _ALLOWED_CURRENCIES:
            raise LedgerError("currency must be a supported three-letter currency code")
        if not purpose:
            raise LedgerError("purpose is required")
        if any(e["payload"].get("allocation_id") == allocation_id for e in self.events()):
            raise LedgerError("allocation_id already exists")
        return self._append("allocation.proposed", actor_id, {
            "allocation_id": allocation_id, "source": source, "destination": destination,
            "amount": format(value, "f"), "currency": currency, "purpose": purpose,
        })

    @_synchronized
    def decide(self, *, allocation_id: str, actor_id: str, role: str,
               decision: str, rationale: str) -> dict[str, Any]:
        state = self._allocation_state(allocation_id)
        actor, role, decision = actor_id.strip(), role.strip().lower(), decision.strip().lower()
        if actor == state["proposer"]:
            raise LedgerError("separation of duties: proposer cannot approve their own allocation")
        if role not in {"finance_reviewer", "independent_trustee"}:
            raise LedgerError("decision role must be finance_reviewer or independent_trustee")
        if decision not in {"approve", "reject"}:
            raise LedgerError("decision must be approve or reject")
        if not rationale.strip():
            raise LedgerError("decision rationale is required")
        if state["decisions"]:
            raise LedgerError("allocation already has a decision; create a new proposal to change it")
        return self._append("allocation.decision", actor, {
            "allocation_id": allocation_id, "role": role,
            "decision": decision, "rationale": rationale.strip(),
        })

    @_synchronized
    def record_disbursement(self, *, allocation_id: str, actor_id: str,
                            evidence_ref: str, amount: Any | None = None) -> dict[str, Any]:
        state = self._allocation_state(allocation_id)
        if not state["decisions"] or state["decisions"][-1]["payload"]["decision"] != "approve":
            raise LedgerError("a recorded human approval is required before disbursement evidence")
        if state["disbursements"]:
            raise LedgerError("disbursement evidence already recorded")
        evidence_ref = evidence_ref.strip()
        if not evidence_ref:
            raise LedgerError("evidence_ref is required")
        approved = Decimal(state["proposal"]["amount"])
        actual = approved if amount is None else _money(amount)
        if actual != approved:
            raise LedgerError("evidenced amount must equal the approved amount; use a new proposal otherwise")
        if actor_id.strip() in {state["proposer"], state["decisions"][0]["actor_id"]}:
            raise LedgerError("disbursement recorder must be independent of proposer and approver")
        return self._append("disbursement.evidenced", actor_id, {
            "allocation_id": allocation_id, "amount": format(actual, "f"),
            "currency": state["proposal"]["currency"], "evidence_ref": evidence_ref,
            "note": "Evidence recorded only; no funds were moved by this ledger.",
        })

    @_synchronized
    def reverse_disbursement(self, *, allocation_id: str, actor_id: str,
                             reason: str, evidence_ref: str) -> dict[str, Any]:
        state = self._allocation_state(allocation_id)
        if not state["disbursements"]:
            raise LedgerError("cannot reverse without recorded disbursement evidence")
        if state["reversals"]:
            raise LedgerError("only one full reversal is supported; partial reversals require a new schema")
        if not reason.strip() or not evidence_ref.strip():
            raise LedgerError("reversal reason and evidence_ref are required")
        if actor_id.strip() == state["disbursements"][0]["actor_id"]:
            raise LedgerError("reversal recorder must be independent of disbursement recorder")
        return self._append("disbursement.reversed", actor_id, {
            "allocation_id": allocation_id, "amount": state["proposal"]["amount"],
            "currency": state["proposal"]["currency"], "reason": reason.strip(),
            "evidence_ref": evidence_ref.strip(),
            "note": "Reversal evidence recorded only; no funds were moved by this ledger.",
        })

    def allocation_summary(self, allocation_id: str) -> dict[str, Any]:
        state = self._allocation_state(allocation_id)
        decision = state["decisions"][-1]["payload"]["decision"] if state["decisions"] else "pending"
        status = ("reversed" if state["reversals"] else
                  "evidenced" if state["disbursements"] else
                  "approved" if decision == "approve" else
                  "rejected" if decision == "reject" else "pending")
        return {"allocation_id": allocation_id, "status": status,
                "proposal": state["proposal"], "decision": decision,
                "disbursement_evidenced": bool(state["disbursements"]),
                "reversal_evidenced": bool(state["reversals"])}

