"""Typed domain objects for social-engineering analysis."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

class RiskLevel(StrEnum):
    LOW="low"; GUARDED="guarded"; HIGH="high"; CRITICAL="critical"
class Evidence(StrEnum):
    UNVERIFIED="unverified"; CORROBORATED="corroborated"; VERIFIED="verified"; CONTRADICTED="contradicted"

@dataclass(frozen=True, slots=True)
class MessageContext:
    """Never include passwords, tokens, recovery codes, or payment details."""
    text: str
    claimed_name: str|None=None
    claimed_role: str|None=None
    claimed_organization: str|None=None
    sender_address: str|None=None
    expected_address: str|None=None
    channel: str|None=None
    expected_channel: str|None=None
    links_present: bool=False
    attachment_present: bool=False
    external_payment_request: bool=False
    credential_request: bool=False
    metadata: dict[str,Any]=field(default_factory=dict)

@dataclass(frozen=True, slots=True)
class Finding:
    code: str
    points: int
    rationale: str
    evidence: str="message_signal"

@dataclass(frozen=True, slots=True)
class Analysis:
    incident_id: str
    score: int
    level: RiskLevel
    findings: tuple[Finding,...]
    escalation_required: bool
    authority_status: Evidence
    recommended_actions: tuple[str,...]
    def to_dict(self)->dict[str,Any]:
        d=asdict(self); d["level"]=self.level.value; d["authority_status"]=self.authority_status.value
        d["findings"]=[asdict(x) for x in self.findings]
        return d
