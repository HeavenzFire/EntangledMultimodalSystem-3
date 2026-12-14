"""Thread-safe process-local idempotency reference implementation."""
from __future__ import annotations
import copy
import hashlib
import json
import re
import threading
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional

_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,199}$")

class ClaimState(str, Enum):
    EXECUTE = "execute"
    IN_PROGRESS = "in_progress"
    REPLAY = "replay"
    CONFLICT = "conflict"

@dataclass(frozen=True)
class Claim:
    state: ClaimState
    key: str
    request_digest: str
    token: Optional[str] = None
    response: Any = None

@dataclass
class _Entry:
    request_digest: str
    token: str
    created_at: float
    completed_at: Optional[float] = None
    response: Any = None

class IdempotencyRegistry:
    """In-memory reference only; not a distributed or exactly-once store.

    Keys bind to canonical JSON request digests. Pending claims never expire
    automatically because that could permit duplicate side effects for slow
    handlers. Abandon only when no side effect has committed.
    """
    def __init__(self, ttl_seconds: float = 86400.0, clock=time.monotonic):
        if not isinstance(ttl_seconds, (int, float)) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._ttl = float(ttl_seconds)
        self._clock = clock
        self._lock = threading.RLock()
        self._entries: Dict[str, _Entry] = {}

    @staticmethod
    def _validate_key(key: str) -> str:
        if not isinstance(key, str) or not _KEY_RE.fullmatch(key):
            raise ValueError("key must be 1-200 safe ASCII characters")
        return key

    @staticmethod
    def _digest(request: Any) -> str:
        try:
            data = json.dumps(request, sort_keys=True, separators=(",", ":"),
                              ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError("request must be finite JSON-serializable data") from exc
        return hashlib.sha256(data).hexdigest()

    def _expire_completed(self, now: float) -> None:
        expired = [k for k, e in self._entries.items()
                   if e.completed_at is not None and now - e.completed_at >= self._ttl]
        for key in expired:
            del self._entries[key]

    def begin(self, key: str, request: Any) -> Claim:
        key = self._validate_key(key)
        digest = self._digest(request)
        with self._lock:
            self._expire_completed(self._clock())
            entry = self._entries.get(key)
            if entry is None:
                token = uuid.uuid4().hex
                self._entries[key] = _Entry(digest, token, self._clock())
                return Claim(ClaimState.EXECUTE, key, digest, token=token)
            if entry.request_digest != digest:
                return Claim(ClaimState.CONFLICT, key, digest)
            if entry.completed_at is None:
                return Claim(ClaimState.IN_PROGRESS, key, digest)
            return Claim(ClaimState.REPLAY, key, digest,
                         response=copy.deepcopy(entry.response))

    def complete(self, claim: Claim, response: Any) -> bool:
        if claim.state is not ClaimState.EXECUTE or not claim.token:
            raise ValueError("complete requires an EXECUTE claim")
        try:
            safe = json.loads(json.dumps(response, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError("response must be finite JSON-serializable data") from exc
        with self._lock:
            entry = self._entries.get(claim.key)
            if entry is None or entry.token != claim.token:
                return False
            entry.response = safe
            entry.completed_at = self._clock()
            return True

    def abandon(self, claim: Claim) -> bool:
        """Release only when the caller knows no side effect committed."""
        if claim.state is not ClaimState.EXECUTE or not claim.token:
            raise ValueError("abandon requires an EXECUTE claim")
        with self._lock:
            entry = self._entries.get(claim.key)
            if entry is None or entry.token != claim.token or entry.completed_at is not None:
                return False
            del self._entries[claim.key]
            return True

    def __len__(self) -> int:
        with self._lock:
            self._expire_completed(self._clock())
            return len(self._entries)
