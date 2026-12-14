"""Verify claimed authority against an independently maintained local registry."""
from __future__ import annotations
from dataclasses import dataclass
from .models import Evidence, MessageContext

@dataclass(frozen=True, slots=True)
class Principal:
    name: str
    role: str
    organization: str
    address: str
    approved_channels: tuple[str,...]=()
    enabled: bool=True

class AuthorityVerifier:
    def __init__(self, principals: tuple[Principal,...]=()):
        self._principals=tuple(principals)
    def verify(self, c: MessageContext)->tuple[Evidence,str]:
        if not (c.claimed_name or c.claimed_role or c.claimed_organization):
            return Evidence.UNVERIFIED,"No authority claim supplied; identity remains unverified."
        matches=[p for p in self._principals if p.enabled and
          p.name.casefold()==(c.claimed_name or "").casefold() and
          p.role.casefold()==(c.claimed_role or "").casefold() and
          p.organization.casefold()==(c.claimed_organization or "").casefold()]
        if not matches: return Evidence.UNVERIFIED,"Claim does not match an enabled registry entry."
        if len(matches) != 1: return Evidence.CONTRADICTED,"Registry contains ambiguous duplicate authority records."
        p=matches[0]
        if not c.sender_address or c.sender_address.casefold()!=p.address.casefold():
            return Evidence.CONTRADICTED,"Observed sender address does not match the registered address."
        if not p.approved_channels:
            return Evidence.UNVERIFIED,"Registry has no approved channel for this principal."
        if c.channel not in p.approved_channels:
            return Evidence.CONTRADICTED,"Message arrived through a channel not approved for this principal."
        if c.expected_address and c.expected_address.casefold()!=p.address.casefold():
            return Evidence.CONTRADICTED,"Expected address conflicts with the trust registry."
        return Evidence.VERIFIED,"Claim, sender address, and approved channel match the local registry."
