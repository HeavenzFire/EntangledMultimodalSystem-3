"""Conservative de-escalation policy primitives.

This module does not infer intent, diagnose people, predict violence, or contact
authorities. Risk flags are explicit, caller-supplied observations. A human
operator remains responsible for interpreting context and choosing action.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

EVENT_SCHEMA = "heavenzfire.event.v1"
_ALLOWED_LEVELS = {"calm", "heated", "threatening", "immediate_danger"}


@dataclass(frozen=True)
class DeescalationInput:
    """Structured observations; do not put names or raw conversation text here."""
    level: str = "heated"
    immediate_physical_danger: bool = False
    child_or_dependent_at_risk: bool = False
    weapon_reported: bool = False
    safe_to_continue_conversation: bool = True
    user_requested_human_help: bool = False

    def __post_init__(self) -> None:
        if self.level not in _ALLOWED_LEVELS:
            raise ValueError(f"level must be one of {sorted(_ALLOWED_LEVELS)}")
        for name in (
            "immediate_physical_danger", "child_or_dependent_at_risk",
            "weapon_reported", "safe_to_continue_conversation",
            "user_requested_human_help",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a boolean")


@dataclass(frozen=True)
class GuardianDecision:
    status: str
    actions: tuple[str, ...]
    suggested_language: tuple[str, ...]
    requires_human: bool
    stop_automated_dialogue: bool
    rationale: str


@dataclass(frozen=True)
class DeescalationAssessment:
    decision: GuardianDecision
    policy_version: str = "uf31.guardian.v1"


def assess_situation(observation: DeescalationInput) -> DeescalationAssessment:
    """Return conservative guidance from explicit flags, never a prediction."""
    urgent = (
        observation.immediate_physical_danger
        or observation.level == "immediate_danger"
        or observation.weapon_reported
    )
    safeguarding = observation.child_or_dependent_at_risk
    human_requested = observation.user_requested_human_help

    if urgent:
        decision = GuardianDecision(
            status="urgent_human_response",
            actions=(
                "Stop automated mediation and do not encourage confrontation.",
                "Move to a safer location only if it can be done without increasing danger.",
                "Contact local emergency services when there is immediate danger.",
                "If safe, alert a trusted nearby person; do not approach or disarm anyone.",
            ),
            suggested_language=(
                "Your immediate safety matters more than continuing this conversation.",
                "Please move away from danger if you can do so safely and contact local emergency help.",
            ),
            requires_human=True,
            stop_automated_dialogue=True,
            rationale="An explicit immediate-danger, weapon, or emergency-level flag was supplied.",
        )
    elif safeguarding or human_requested:
        actions = [
            "Pause the conflict-focused exchange.",
            "Connect with a trusted, appropriate human support person.",
            "Do not ask a child or dependent to mediate, investigate, or keep secrets.",
        ]
        if safeguarding:
            actions.append("Prioritize the child or dependent's immediate safety and follow applicable safeguarding procedures.")
        decision = GuardianDecision(
            status="human_support_required",
            actions=tuple(actions),
            suggested_language=(
                "Let's pause and bring in a trusted person who can help safely.",
                "You do not have to handle this alone.",
            ),
            requires_human=True,
            stop_automated_dialogue=not observation.safe_to_continue_conversation,
            rationale="A safeguarding concern or explicit request for human help was supplied.",
        )
    elif observation.level == "threatening" or not observation.safe_to_continue_conversation:
        decision = GuardianDecision(
            status="pause_and_create_distance",
            actions=(
                "Pause the exchange; do not negotiate under threat.",
                "Create physical and conversational distance where safe.",
                "Offer a human mediator only when all parties can participate voluntarily and safely.",
            ),
            suggested_language=(
                "I want to understand, but I won't continue while anyone feels threatened.",
                "Let's take a break and return only if it is safe and voluntary.",
            ),
            requires_human=True,
            stop_automated_dialogue=True,
            rationale="The supplied context indicates threats or that continuing is not safe.",
        )
    elif observation.level == "heated":
        decision = GuardianDecision(
            status="deescalation_supported",
            actions=(
                "Slow the pace and acknowledge emotion without assigning blame.",
                "Ask one open question at a time; reflect back what was heard.",
                "Offer a voluntary pause and identify one small, practical next step.",
                "Avoid ultimatums, shame, threats, diagnosis, and claims of certainty.",
            ),
            suggested_language=(
                "I can hear this matters a lot. Would a short pause help?",
                "What is the most important thing you need understood right now?",
                "Can we agree on one small step that keeps everyone safe?",
            ),
            requires_human=False,
            stop_automated_dialogue=False,
            rationale="Heated interaction without an explicit danger or safeguarding flag.",
        )
    else:
        decision = GuardianDecision(
            status="low_intensity_support",
            actions=(
                "Listen and clarify the concern.",
                "Offer a voluntary pause or practical next step.",
                "Respect a person's choice to disengage.",
            ),
            suggested_language=(
                "What outcome would feel safe and workable to you?",
                "Would you prefer to pause or continue calmly?",
            ),
            requires_human=False,
            stop_automated_dialogue=False,
            rationale="No elevated risk flag was supplied.",
        )
    return DeescalationAssessment(decision=decision)


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def build_event(
    event_type: str,
    *,
    actor_role: str,
    action: str,
    previous_hash: str = "0" * 64,
    timestamp: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a hash-linked, content-minimizing event.

    Raw dialogue, names, contact details, location, and child identifiers are
    intentionally not accepted as fields. Store only the minimum operational
    metadata needed by the caller's retention policy.
    """
    if not event_type or not actor_role or not action:
        raise ValueError("event_type, actor_role, and action are required")
    if len(previous_hash) != 64 or any(c not in "0123456789abcdef" for c in previous_hash):
        raise ValueError("previous_hash must be a lowercase SHA-256 hex digest")
    safe_metadata = dict(metadata or {})
    forbidden = {"message", "transcript", "name", "email", "phone", "address", "location", "child_name"}
    if forbidden.intersection(k.lower() for k in safe_metadata):
        raise ValueError("metadata contains a prohibited personal-data key")
    event = {
        "schema": EVENT_SCHEMA,
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "actor_role": actor_role,
        "action": action,
        "metadata": safe_metadata,
        "previous_hash": previous_hash,
    }
    event["event_hash"] = hashlib.sha256(_canonical(event)).hexdigest()
    return event


def verify_event_chain(events: Iterable[Mapping[str, Any]]) -> bool:
    """Verify schema, event hashes, and parent linkage in order."""
    previous = "0" * 64
    for supplied in events:
        event = dict(supplied)
        digest = event.pop("event_hash", None)
        if event.get("schema") != EVENT_SCHEMA or event.get("previous_hash") != previous:
            return False
        if not isinstance(digest, str) or hashlib.sha256(_canonical(event)).hexdigest() != digest:
            return False
        previous = digest
    return True
