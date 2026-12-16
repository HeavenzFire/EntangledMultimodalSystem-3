# Copyright (c) 2026 Zachary Dakota Hulse.
"""P01-P05 deterministic Ethernet resilience guard primitives.

These guards report health and preserve state. They do not configure interfaces,
rewrite routes, change resolver settings, authorize principals, or execute tools.
All operating-system observations and cryptographic verification are injected by
the caller so that this module remains offline-capable and dependency-free.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import time
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Callable, Iterable, Mapping, Sequence


class TernaryVerdict(IntEnum):
    REJECT = -1
    ABSTAIN = 0
    APPROVE = 1


@dataclass(frozen=True)
class GuardResult:
    guard: str
    verdict: TernaryVerdict
    reason: str
    evidence: Mapping[str, object] = field(default_factory=dict)

    @property
    def ready(self) -> bool:
        return self.verdict is TernaryVerdict.APPROVE


@dataclass(frozen=True)
class AuthorizationContinuity:
    """Opaque authorization identity; never reconstructed from network state."""
    principal_id: str
    policy_epoch: int
    capability_digest: str

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LinkGuard:
    """P01: assess link state, flapping, negotiated speed/duplex and path health."""

    @staticmethod
    def evaluate(
        *, link_up: bool | None, flap_count: int | None,
        speed_mbps: int | None, duplex: str | None,
        physical_path_ok: bool | None, max_flaps: int = 3,
        minimum_speed_mbps: int = 100,
    ) -> GuardResult:
        evidence = {
            "link_up": link_up, "flap_count": flap_count,
            "speed_mbps": speed_mbps, "duplex": duplex,
            "physical_path_ok": physical_path_ok,
        }
        if any(v is None for v in (link_up, flap_count, speed_mbps, duplex, physical_path_ok)):
            return GuardResult("P01-LinkGuard", TernaryVerdict.ABSTAIN,
                               "insufficient adapter or physical-path evidence", evidence)
        if not link_up or not physical_path_ok:
            return GuardResult("P01-LinkGuard", TernaryVerdict.REJECT,
                               "link or physical path is down", evidence)
        if flap_count < 0 or speed_mbps <= 0:
            return GuardResult("P01-LinkGuard", TernaryVerdict.REJECT,
                               "invalid link telemetry supplied by local observer", evidence)
        if flap_count > max_flaps:
            return GuardResult("P01-LinkGuard", TernaryVerdict.REJECT,
                               "link flapping exceeds configured threshold", evidence)
        if duplex.lower() != "full":
            return GuardResult("P01-LinkGuard", TernaryVerdict.REJECT,
                               "half-duplex or unknown duplex is not accepted", evidence)
        if speed_mbps < minimum_speed_mbps:
            return GuardResult("P01-LinkGuard", TernaryVerdict.REJECT,
                               "negotiated speed below configured minimum", evidence)
        return GuardResult("P01-LinkGuard", TernaryVerdict.APPROVE,
                           "link and physical path meet local policy", evidence)


class RouteGuard:
    """P02: detect absent routes, explicit blackholes, and next-hop loops."""

    @staticmethod
    def evaluate(
        *, route_present: bool | None, reachable: bool | None,
        route_path: Sequence[str] | None, failover_active: bool = False,
        expected_gateway: str | None = None,
    ) -> GuardResult:
        evidence = {
            "route_present": route_present, "reachable": reachable,
            "route_path": list(route_path) if route_path is not None else None,
            "failover_active": failover_active, "expected_gateway": expected_gateway,
        }
        if route_present is None or reachable is None or route_path is None:
            return GuardResult("P02-RouteGuard", TernaryVerdict.ABSTAIN,
                               "route table or path probe evidence unavailable", evidence)
        if not route_present or not reachable:
            return GuardResult("P02-RouteGuard", TernaryVerdict.REJECT,
                               "route missing or destination is a blackhole", evidence)
        if not route_path:
            return GuardResult("P02-RouteGuard", TernaryVerdict.REJECT,
                               "reachable route has no auditable hop path", evidence)
        if len(set(route_path)) != len(route_path):
            return GuardResult("P02-RouteGuard", TernaryVerdict.REJECT,
                               "repeated hop indicates a routing loop", evidence)
        if expected_gateway and route_path[0] != expected_gateway:
            return GuardResult("P02-RouteGuard", TernaryVerdict.REJECT,
                               "first hop differs from locally pinned gateway", evidence)
        return GuardResult("P02-RouteGuard", TernaryVerdict.APPROVE,
                           "route path is present, reachable and loop-free", evidence)


@dataclass(frozen=True)
class DNSCacheEntry:
    hostname: str
    addresses: tuple[str, ...]
    expires_at: float
    resolver_id: str


class DNSCache:
    """Bounded-by-caller, in-memory offline cache; no network or disk side effects."""

    def __init__(self) -> None:
        self._entries: dict[str, DNSCacheEntry] = {}

    @staticmethod
    def normalize(hostname: str) -> str:
        name = hostname.rstrip(".").lower()
        if not name or len(name) > 253 or any(not label for label in name.split(".")):
            raise ValueError("invalid hostname")
        return name

    def put(self, hostname: str, addresses: Iterable[str], *, ttl_seconds: float,
            resolver_id: str, now: float | None = None) -> None:
        if ttl_seconds <= 0 or not resolver_id:
            raise ValueError("positive TTL and resolver identity required")
        normalized = self.normalize(hostname)
        parsed = tuple(sorted({str(ipaddress.ip_address(a)) for a in addresses}))
        if not parsed:
            raise ValueError("DNS cache entry requires at least one address")
        self._entries[normalized] = DNSCacheEntry(
            normalized, parsed, (time.time() if now is None else now) + ttl_seconds,
            resolver_id,
        )

    def get(self, hostname: str, *, now: float | None = None) -> DNSCacheEntry | None:
        key = self.normalize(hostname)
        entry = self._entries.get(key)
        current = time.time() if now is None else now
        if entry is None or entry.expires_at <= current:
            self._entries.pop(key, None)
            return None
        return entry


class DNSGuard:
    """P03: enforce resolver trust, offline cache validity and rebinding checks."""

    @staticmethod
    def evaluate(
        *, hostname: str, resolver_id: str | None, trusted_resolvers: set[str],
        answers: Sequence[str] | None, cache: DNSCache | None = None,
        offline: bool = False, previous_addresses: Sequence[str] = (),
        now: float | None = None,
    ) -> GuardResult:
        try:
            normalized = DNSCache.normalize(hostname)
            current = tuple(sorted({str(ipaddress.ip_address(a)) for a in answers or ()}))
            previous = tuple(str(ipaddress.ip_address(a)) for a in previous_addresses)
        except ValueError:
            return GuardResult("P03-DNSGuard", TernaryVerdict.REJECT,
                               "invalid hostname or DNS address evidence")
        evidence: dict[str, object] = {
            "hostname": normalized, "resolver_id": resolver_id,
            "offline": offline, "answers": current, "previous_addresses": previous,
        }
        if offline:
            entry = cache.get(normalized, now=now) if cache else None
            if entry is None:
                return GuardResult("P03-DNSGuard", TernaryVerdict.ABSTAIN,
                                   "no unexpired local cache entry; do not query WAN", evidence)
            evidence["cache_resolver_id"] = entry.resolver_id
            evidence["cache_expires_at"] = entry.expires_at
            return GuardResult("P03-DNSGuard", TernaryVerdict.APPROVE,
                               "using unexpired locally cached resolution", evidence)
        if not resolver_id or resolver_id not in trusted_resolvers:
            return GuardResult("P03-DNSGuard", TernaryVerdict.REJECT,
                               "resolver is not in the locally trusted resolver set", evidence)
        if not current:
            return GuardResult("P03-DNSGuard", TernaryVerdict.ABSTAIN,
                               "trusted resolver supplied no address evidence", evidence)
        current_private = {ipaddress.ip_address(a).is_private for a in current}
        previous_private = {ipaddress.ip_address(a).is_private for a in previous}
        if len(current_private) > 1 or (previous and current_private != previous_private):
            return GuardResult("P03-DNSGuard", TernaryVerdict.REJECT,
                               "mixed-scope answer or address-scope change indicates rebinding risk", evidence)
        return GuardResult("P03-DNSGuard", TernaryVerdict.APPROVE,
                           "trusted resolver and address scope accepted", evidence)


@dataclass(frozen=True)
class QueueRecord:
    record_id: str
    payload_digest: str
    authorization_fingerprint: str
    sequence: int


class ContinuityGuard:
    """P04: append-only local queue/checkpoints with authorization-bound resume."""

    def __init__(self) -> None:
        self._queue: dict[str, QueueRecord] = {}
        self._checkpoint: tuple[int, str] | None = None
        self._sequence = 0

    def enqueue(self, record_id: str, payload: bytes,
                authorization: AuthorizationContinuity) -> QueueRecord:
        if not record_id or not payload:
            raise ValueError("record id and payload are required")
        digest = hashlib.sha256(payload).hexdigest()
        auth = authorization.fingerprint()
        prior = self._queue.get(record_id)
        if prior:
            if prior.payload_digest != digest or prior.authorization_fingerprint != auth:
                raise ValueError("idempotency key collision or authorization context changed")
            return prior
        self._sequence += 1
        record = QueueRecord(record_id, digest, auth, self._sequence)
        self._queue[record_id] = record
        return record

    def checkpoint(self, authorization: AuthorizationContinuity) -> tuple[int, str]:
        fingerprint = authorization.fingerprint()
        self._checkpoint = (self._sequence, fingerprint)
        return self._checkpoint

    def resume(self, authorization: AuthorizationContinuity) -> GuardResult:
        if self._checkpoint is None:
            return GuardResult("P04-ContinuityGuard", TernaryVerdict.ABSTAIN,
                               "no durable checkpoint exists")
        sequence, fingerprint = self._checkpoint
        current = authorization.fingerprint()
        evidence = {"checkpoint_sequence": sequence, "queued_records": len(self._queue)}
        if current != fingerprint:
            return GuardResult("P04-ContinuityGuard", TernaryVerdict.REJECT,
                               "authorization context changed; reauthorization required", evidence)
        if any(r.sequence > sequence for r in self._queue.values()):
            return GuardResult("P04-ContinuityGuard", TernaryVerdict.ABSTAIN,
                               "queue contains work after checkpoint; reconcile before resume", evidence)
        return GuardResult("P04-ContinuityGuard", TernaryVerdict.APPROVE,
                           "checkpoint resumes under identical authorization context", evidence)

    def pending(self) -> tuple[QueueRecord, ...]:
        return tuple(sorted(self._queue.values(), key=lambda item: item.sequence))


@dataclass(frozen=True)
class MeshEvent:
    event_id: str
    peer_id: str
    counter: int
    payload_digest: str


class MeshGuard:
    """P05: authenticated peer admission and deterministic partition reconciliation."""

    def __init__(self, trusted_peers: set[str],
                 verify_signature: Callable[[str, bytes, bytes], bool]) -> None:
        self._trusted = frozenset(trusted_peers)
        self._verify = verify_signature
        self._events: dict[str, MeshEvent] = {}

    def admit_peer(self, peer_id: str, message: bytes, signature: bytes) -> GuardResult:
        if peer_id not in self._trusted:
            return GuardResult("P05-MeshGuard", TernaryVerdict.REJECT,
                               "peer is not locally trusted")
        if not self._verify(peer_id, message, signature):
            return GuardResult("P05-MeshGuard", TernaryVerdict.REJECT,
                               "peer signature verification failed")
        return GuardResult("P05-MeshGuard", TernaryVerdict.APPROVE,
                           "peer authenticated against pre-existing local trust")

    def reconcile(self, events: Sequence[MeshEvent]) -> GuardResult:
        accepted = 0
        for event in events:
            if event.peer_id not in self._trusted or event.counter < 1 or not event.event_id:
                return GuardResult("P05-MeshGuard", TernaryVerdict.REJECT,
                                   "untrusted peer or malformed mesh event")
            prior = self._events.get(event.event_id)
            if prior and prior != event:
                return GuardResult("P05-MeshGuard", TernaryVerdict.REJECT,
                                   "event-id collision with conflicting content")
            if not prior:
                self._events[event.event_id] = event
                accepted += 1
        return GuardResult("P05-MeshGuard", TernaryVerdict.APPROVE,
                           "partition events merged idempotently; no trust escalation",
                           {"accepted": accepted, "total_events": len(self._events),
                            "ordering": "event_id;peer_id;counter"})
