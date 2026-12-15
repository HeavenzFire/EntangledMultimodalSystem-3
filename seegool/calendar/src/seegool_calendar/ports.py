"""Typed, transport-neutral ports for Seegool Calendar.

Created by Zachary Dakota Hulse.
Worker W07 — Calendar.

Implementations must enforce least privilege and must not emit event payloads
to telemetry or unrelated services.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, Sequence

from .domain import CalendarEvent


@dataclass(frozen=True, slots=True)
class CalendarCapability:
    subject_id: str
    calendar_id: str
    actions: frozenset[str]
    expires_at: datetime | None = None
    revoked: bool = False

    def permits(self, action: str, now: datetime) -> bool:
        if self.revoked or action not in self.actions:
            return False
        if self.expires_at is not None:
            if self.expires_at.tzinfo is None or now.tzinfo is None:
                return False
            if now >= self.expires_at:
                return False
        return True


@dataclass(frozen=True, slots=True)
class CalendarSearchQuery:
    text: str
    calendar_ids: tuple[str, ...]
    include_descriptions: bool = False
    limit: int = 50


class ActorIdentityProvider(Protocol):
    def verify_actor(self, opaque_subject_id: str) -> bool: ...


class PrivacyPolicyEvaluator(Protocol):
    def authorize(
        self, subject_id: str, calendar_id: str, action: str
    ) -> bool: ...


class CalendarSearchProvider(Protocol):
    def search_events(
        self, query: CalendarSearchQuery, actor_id: str
    ) -> Sequence[CalendarEvent]: ...


class CalendarReplicaTransport(Protocol):
    def push_changes(self, peer_id: str, changes: Sequence[bytes]) -> Sequence[bytes]: ...

    def pull_changes(self, peer_id: str, checkpoint: str | None) -> Sequence[bytes]: ...


class CalendarRestoreProvider(Protocol):
    def create_backup(self, destination_id: str) -> str: ...

    def restore_backup(self, backup_id: str, dry_run: bool = True) -> bool: ...
