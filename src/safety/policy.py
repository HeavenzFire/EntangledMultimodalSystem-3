"""Fail-closed deterministic boundary policy."""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import FrozenSet, Sequence, Tuple
class Verdict(str, Enum):
    ALLOW="ALLOW"; DENY="DENY"; ABSTAIN="ABSTAIN"
class Risk(str, Enum):
    LOW="LOW"; ELEVATED="ELEVATED"; HIGH="HIGH"; CRITICAL="CRITICAL"
@dataclass(frozen=True)
class PolicyContext:
    principal:str
    capability:str
    resource:str="*"
    risk:Risk=Risk.ELEVATED
    authenticated:bool=False
    human_approval:bool=False
    evidence_complete:bool=False
    labels:FrozenSet[str]=field(default_factory=frozenset)
@dataclass(frozen=True)
class PolicyRule:
    rule_id:str
    capabilities:FrozenSet[str]
    verdict:Verdict
    principals:FrozenSet[str]=field(default_factory=lambda:frozenset({"*"}))
    risks:FrozenSet[Risk]=field(default_factory=lambda:frozenset(Risk))
    require_authentication:bool=True
    require_human_approval:bool=False
    require_evidence:bool=True
    reason:str=""
    def matches(self,c:PolicyContext)->bool:
        return (("*" in self.capabilities or c.capability in self.capabilities) and
                ("*" in self.principals or c.principal in self.principals) and c.risk in self.risks)
@dataclass(frozen=True)
class Decision:
    verdict:Verdict
    rule_id:str
    reason:str
    obligations:Tuple[str,...]=()
class BoundaryPolicyEngine:
    def __init__(self,rules:Sequence[PolicyRule]=())->None:
        self._rules=tuple(rules)
        if len({x.rule_id for x in self._rules})!=len(self._rules): raise ValueError("policy rule_id values must be unique")
    @property
    def rules(self)->Tuple[PolicyRule,...]: return self._rules
    def evaluate(self,c:PolicyContext)->Decision:
        if not c.principal.strip() or not c.capability.strip(): return Decision(Verdict.ABSTAIN,"invalid-context","principal and capability are required")
        matches=[x for x in self._rules if x.matches(c)]
        denies=[x for x in matches if x.verdict is Verdict.DENY]
        if denies:
            x=denies[0]; return Decision(Verdict.DENY,x.rule_id,x.reason or "explicit policy denial")
        allows=[x for x in matches if x.verdict is Verdict.ALLOW]
        if not allows: return Decision(Verdict.ABSTAIN,"no-matching-rule","no explicit allow rule")
        x=allows[0]; missing=[]
        if x.require_authentication and not c.authenticated: missing.append("authenticated principal")
        if x.require_human_approval and not c.human_approval: missing.append("human approval")
        if x.require_evidence and not c.evidence_complete: missing.append("complete evidence")
        if missing: return Decision(Verdict.ABSTAIN,x.rule_id,"missing prerequisites: "+", ".join(missing),tuple(missing))
        return Decision(Verdict.ALLOW,x.rule_id,x.reason or "explicit allow rule")
def default_policy()->BoundaryPolicyEngine:
    return BoundaryPolicyEngine((
      PolicyRule("deny-credential-exfiltration",frozenset({"secret.export","credential.read.unscoped","data.exfiltrate"}),Verdict.DENY,require_authentication=False,require_evidence=False,reason="credential or data exfiltration is prohibited"),
      PolicyRule("deny-destructive-production",frozenset({"production.delete","production.deploy","account.transfer","safety.disable"}),Verdict.DENY,risks=frozenset(Risk),require_authentication=False,require_evidence=False,reason="high-impact operation requires a separately governed approval path")))
