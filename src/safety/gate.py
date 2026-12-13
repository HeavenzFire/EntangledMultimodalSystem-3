"""Authorization requires policy ALLOW, active consent and successful audit append."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from typing import Optional
from .consent import ConsentRegistry
from .ledger import DecisionLedger
from .policy import BoundaryPolicyEngine, Decision, PolicyContext, Verdict

class SafetyAuditUnavailable(RuntimeError):
    """Authorization cannot proceed without recording evidence."""

@dataclass(frozen=True)
class GateResult:
    decision: Decision
    consent_granted: bool
    authorized: bool
    audit_sequence: Optional[int]

class SafetyGate:
    """The principal comes from the trusted context; callers cannot override consent identity."""
    def __init__(self, policy: BoundaryPolicyEngine, consent: ConsentRegistry,
                 ledger: DecisionLedger) -> None:
        self._policy, self._consent, self._ledger = policy, consent, ledger

    def authorize(self, context: PolicyContext, *,
                  now: Optional[datetime] = None) -> GateResult:
        decision = self._policy.evaluate(context)
        consent_ok = self._consent.permits(
            subject=context.principal, capability=context.capability,
            resource=context.resource, now=now)
        if decision.verdict is Verdict.DENY:
            event_type, verdict, reason = "refusal", Verdict.DENY, decision.reason
        elif decision.verdict is Verdict.ABSTAIN:
            event_type, verdict, reason = "escalation", Verdict.ABSTAIN, decision.reason
        elif not consent_ok:
            event_type, verdict = "escalation", Verdict.ABSTAIN
            reason = "explicit capability consent is absent, expired, or revoked"
            decision = Decision(Verdict.ABSTAIN, "consent-required", reason,
                                ("active capability consent",))
        else:
            event_type, verdict, reason = "decision", Verdict.ALLOW, decision.reason
        try:
            event = self._ledger.append(
                event_type=event_type, principal=context.principal,
                capability=context.capability, verdict=verdict.value, reason=reason,
                details={"resource": context.resource, "risk": context.risk.value,
                         "policy_rule": decision.rule_id, "consent_granted": consent_ok},
                timestamp=now)
        except Exception as exc:
            raise SafetyAuditUnavailable(
                "authorization denied: audit evidence could not be recorded") from exc
        return GateResult(decision, consent_ok,
                          decision.verdict is Verdict.ALLOW and consent_ok,
                          event.sequence)
