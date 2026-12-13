"""Capability-scoped, expiring and revocable consent."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from threading import RLock
from typing import Dict, Iterable, Optional
from uuid import uuid4

@dataclass(frozen=True)
class ConsentGrant:
    grant_id: str
    subject: str
    capability: str
    resource: str
    granted_at: datetime
    expires_at: datetime
    purpose: str
    issuer: str
    revoked_at: Optional[datetime] = None

    def active(self, now: datetime) -> bool:
        return self.revoked_at is None and self.granted_at <= now < self.expires_at

class ConsentRegistry:
    """In-memory registry; only configured trusted issuers may grant consent."""
    def __init__(self, trusted_issuers: Iterable[str] = ()) -> None:
        self._trusted_issuers = frozenset(x.strip() for x in trusted_issuers if x.strip())
        self._grants: Dict[str, ConsentGrant] = {}
        self._lock = RLock()

    def grant(self, *, subject: str, capability: str, resource: str = "*",
              purpose: str, issuer: str, ttl_seconds: int,
              now: Optional[datetime] = None) -> ConsentGrant:
        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("timestamps must be timezone-aware")
        if not all(x.strip() for x in (subject, capability, resource, purpose, issuer)):
            raise ValueError("all consent fields are required")
        if issuer not in self._trusted_issuers:
            raise PermissionError("consent issuer is not trusted by this registry")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        grant = ConsentGrant(str(uuid4()), subject, capability, resource, now,
                             now + timedelta(seconds=ttl_seconds), purpose, issuer)
        with self._lock:
            self._grants[grant.grant_id] = grant
        return grant

    def revoke(self, grant_id: str, *, now: Optional[datetime] = None) -> ConsentGrant:
        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("timestamps must be timezone-aware")
        with self._lock:
            current = self._grants.get(grant_id)
            if current is None:
                raise KeyError(grant_id)
            if current.revoked_at is not None:
                return current
            if now < current.granted_at:
                raise ValueError("revocation cannot predate the grant")
            updated = ConsentGrant(
                current.grant_id, current.subject, current.capability, current.resource,
                current.granted_at, current.expires_at, current.purpose, current.issuer, now)
            self._grants[grant_id] = updated
            return updated

    def permits(self, *, subject: str, capability: str, resource: str = "*",
                now: Optional[datetime] = None) -> bool:
        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None or now.utcoffset() is None:
            return False
        with self._lock:
            return any(g.subject == subject and g.capability == capability
                       and g.resource in ("*", resource) and g.active(now)
                       for g in self._grants.values())

    def get(self, grant_id: str) -> ConsentGrant:
        with self._lock:
            return self._grants[grant_id]
