"""Authorization requires policy ALLOW, active consent and successful audit append."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
from .consent import ConsentRegistry
from .ledger import DecisionLedger
from .policy import BoundaryPolicyEngine, Decision, PolicyContext, Verdict
class SafetyAuditUnavailable(RuntimeError): pass
@dataclass(frozen=True)
class GateResult:
    decision:Decision; consent_granted:bool; authorized:bool; audit_sequence:Optional[int]
class SafetyGate:
    def __init__(self,policy:BoundaryPolicyEngine,consent:ConsentRegistry,ledger:DecisionLedger)->None:
        self._policy,self._consent,self._ledger=policy,consent,ledger
    def authorize(self,context:PolicyContext,*,consent_subject:Optional[str]=None,now=None)->GateResult:
        subject=consent_subject or context.principal
        d=self._policy.evaluate(context)
        c=self._consent.permits(subject=subject,capability=context.capability,resource=context.resource,now=now)
        if d.verdict is Verdict.DENY: et,v,reason="refusal",Verdict.DENY,d.reason
        elif d.verdict is Verdict.ABSTAIN: et,v,reason="escalation",Verdict.ABSTAIN,d.reason
        elif not c:
            et,v,reason="escalation",Verdict.ABSTAIN,"explicit capability consent is absent, expired, or revoked"
            d=Decision(Verdict.ABSTAIN,"consent-required",reason,("active capability consent",))
        else: et,v,reason="decision",Verdict.ALLOW,d.reason
        try:
            event=self._ledger.append(event_type=et,principal=context.principal,capability=context.capability,verdict=v.value,reason=reason,details={"resource":context.resource,"risk":context.risk.value,"policy_rule":d.rule_id,"consent_granted":c},timestamp=now)
        except Exception as exc: raise SafetyAuditUnavailable("authorization denied: audit evidence could not be recorded") from exc
        return GateResult(d,c,d.verdict is Verdict.ALLOW and c,event.sequence)
