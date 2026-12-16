# Copyright (c) 2026 Zachary Dakota Hulse.
# HeavenzFire UnifiedField Authorization Security
"""Local-first, default-deny capability authorization primitives.

No network calls, telemetry, or third-party runtime dependencies are used.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Dict, FrozenSet, Optional, Set, Tuple


AUTHOR = "Zachary Dakota Hulse"
CONTRACT_VERSION = "1.0.0"


class AuthorizationError(Exception):
    """Base authorization failure."""


class GrantError(AuthorizationError):
    """A grant is invalid, expired, revoked, or incorrectly scoped."""


class ReplayError(AuthorizationError):
    """A request nonce has already been consumed."""


class DeniedError(AuthorizationError):
    """The policy enforcement point rejected an operation."""


@dataclass(frozen=True)
class Principal:
    principal_id: str
    device_id: str
    tool_id: str

    def __post_init__(self) -> None:
        if not all(isinstance(v, str) and v.strip() for v in
                   (self.principal_id, self.device_id, self.tool_id)):
            raise ValueError("principal, device, and tool identities are required")


@dataclass(frozen=True)
class GrantClaims:
    grant_id: str
    principal_id: str
    device_id: str
    tool_id: str
    capability: str
    resource: str
    issued_at: int
    expires_at: int
    issuer: str = AUTHOR


@dataclass(frozen=True)
class AuthorizationRequest:
    principal: Principal
    capability: str
    resource: str
    nonce: str


@dataclass(frozen=True)
class Decision:
    verdict: int  # -1 reject, 0 abstain/insufficient evidence, +1 approve
    reason: str
    grant_id: Optional[str] = None

    @property
    def approved(self) -> bool:
        return self.verdict == 1


class LocalGrantAuthority:
    """Issues and verifies narrowly scoped, expiring HMAC-authenticated grants."""

    def __init__(self, key: bytes, clock=time.time) -> None:
        if not isinstance(key, bytes) or len(key) < 32:
            raise ValueError("local signing key must contain at least 32 bytes")
        self._key = key
        self._clock = clock
        self._revoked: Set[str] = set()
        self._consumed_nonces: Set[str] = set()
        self._lock = threading.RLock()

    @staticmethod
    def _encode(data: bytes) -> str:
        return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")

    @staticmethod
    def _decode(value: str) -> bytes:
        return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))

    def issue(self, principal: Principal, capability: str, resource: str,
              ttl_seconds: int) -> str:
        if not capability or not resource:
            raise ValueError("capability and resource must be explicit")
        if not isinstance(ttl_seconds, int) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be a positive integer")
        now = int(self._clock())
        claims = GrantClaims(
            grant_id=secrets.token_urlsafe(18),
            principal_id=principal.principal_id,
            device_id=principal.device_id,
            tool_id=principal.tool_id,
            capability=capability,
            resource=resource,
            issued_at=now,
            expires_at=now + ttl_seconds,
        )
        payload = json.dumps(claims.__dict__, sort_keys=True,
                             separators=(",", ":")).encode("utf-8")
        body = self._encode(payload)
        signature = self._encode(hmac.new(self._key, body.encode("ascii"),
                                          hashlib.sha256).digest())
        return body + "." + signature

    def _verify(self, token: str) -> GrantClaims:
        try:
            body, signature = token.split(".", 1)
            expected = hmac.new(self._key, body.encode("ascii"),
                                hashlib.sha256).digest()
            if not hmac.compare_digest(expected, self._decode(signature)):
                raise GrantError("grant signature invalid")
            data = json.loads(self._decode(body).decode("utf-8"))
            claims = GrantClaims(**data)
        except GrantError:
            raise
        except Exception as exc:
            raise GrantError("grant malformed") from exc
        now = int(self._clock())
        if claims.expires_at <= now:
            raise GrantError("grant expired")
        if claims.issued_at > now:
            raise GrantError("grant issued in the future")
        if claims.issuer != AUTHOR:
            raise GrantError("untrusted grant issuer")
        with self._lock:
            if claims.grant_id in self._revoked:
                raise GrantError("grant revoked")
        return claims

    def revoke(self, grant_id: str) -> None:
        if not grant_id:
            raise ValueError("grant_id is required")
        with self._lock:
            self._revoked.add(grant_id)

    def authorize(self, request: AuthorizationRequest, token: str) -> Decision:
        # Missing evidence is abstention; explicit scope/identity mismatch is rejection.
        if not request.nonce or len(request.nonce) < 16:
            return Decision(0, "missing or insufficient replay nonce")
        try:
            claims = self._verify(token)
        except GrantError as exc:
            return Decision(-1, str(exc))
        identity = (claims.principal_id, claims.device_id, claims.tool_id)
        requested_identity = (request.principal.principal_id,
                             request.principal.device_id, request.principal.tool_id)
        if identity != requested_identity:
            return Decision(-1, "principal/device/tool binding mismatch")
        if claims.capability != request.capability or claims.resource != request.resource:
            return Decision(-1, "capability or resource scope mismatch")
        with self._lock:
            if request.nonce in self._consumed_nonces:
                return Decision(-1, "replayed request nonce", claims.grant_id)
            self._consumed_nonces.add(request.nonce)
        return Decision(1, "valid scoped grant; nonce consumed", claims.grant_id)


class PolicyDecisionPoint:
    """PDP wrapper: no matching grant means deny; missing request evidence abstains."""

    def __init__(self, authority: LocalGrantAuthority) -> None:
        self._authority = authority

    def decide(self, request: AuthorizationRequest,
               grant_token: Optional[str]) -> Decision:
        if grant_token is None:
            return Decision(-1, "no grant supplied")
        return self._authority.authorize(request, grant_token)


class PolicyEnforcementPoint:
    """PEP: enforce only +1; both -1 and 0 fail closed."""

    def __init__(self, pdp: PolicyDecisionPoint) -> None:
        self._pdp = pdp

    def enforce(self, request: AuthorizationRequest,
                grant_token: Optional[str]) -> Decision:
        decision = self._pdp.decide(request, grant_token)
        if decision.verdict != 1:
            raise DeniedError("operation blocked (%s): %s" %
                              (decision.verdict, decision.reason))
        return decision
