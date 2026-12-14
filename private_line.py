"""Private Line policy core.

Cryptography is deliberately injected: production deployments MUST supply an
audited AEAD provider (for example libsodium/XChaCha20-Poly1305). This module
never invents encryption, silently falls back to plaintext, or logs message
content. The included tests use a fake provider only to test policy behavior.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Mapping, Protocol
from urllib.parse import urlparse


EVENT_SCHEMA = "heavenzfire.event.v1"
MAX_MESSAGE_BYTES = 64 * 1024
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


class PrivateLineError(ValueError):
    """A fail-closed Private Line policy violation."""


class AeadProvider(Protocol):
    """Audited authenticated-encryption adapter; ciphertext includes nonce/tag."""

    def encrypt(self, plaintext: bytes, associated_data: bytes) -> bytes: ...
    def decrypt(self, ciphertext: bytes, associated_data: bytes) -> bytes: ...


@dataclass(frozen=True)
class Route:
    kind: str  # offline | local | online
    endpoint: str | None = None
    user_approved_remote: bool = False


@dataclass(frozen=True)
class PrivateMessage:
    schema: str
    message_id: str
    channel_id: str
    sender_id: str
    recipient_id: str
    created_at: int
    ciphertext_b64: str
    ciphertext_sha256: str


def _identifier(value: str, label: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise PrivateLineError(f"invalid_{label}")
    return value


def _associated_data(message_id: str, channel_id: str, sender_id: str,
                     recipient_id: str, created_at: int) -> bytes:
    # Canonical, content-free metadata is authenticated, not encrypted.
    value = {
        "schema": EVENT_SCHEMA,
        "message_id": message_id,
        "channel_id": channel_id,
        "sender_id": sender_id,
        "recipient_id": recipient_id,
        "created_at": created_at,
    }
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def validate_route(route: Route) -> None:
    if route.kind == "offline":
        if route.endpoint:
            raise PrivateLineError("offline_route_must_not_have_endpoint")
        return
    if route.kind == "local":
        if not route.endpoint:
            raise PrivateLineError("local_endpoint_required")
        parsed = urlparse(route.endpoint)
        if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise PrivateLineError("local_route_must_use_loopback_http")
        return
    if route.kind == "online":
        if not route.user_approved_remote:
            raise PrivateLineError("remote_route_requires_explicit_consent")
        parsed = urlparse(route.endpoint or "")
        if parsed.scheme != "https" or not parsed.hostname:
            raise PrivateLineError("online_route_requires_https")
        return
    raise PrivateLineError("unknown_route_kind")


class PrivateLine:
    """Small, fail-closed envelope service; networking is supplied by caller."""

    def __init__(
        self,
        *,
        identity: str,
        trusted_peers: set[str],
        crypto: AeadProvider,
        event_sink: Callable[[dict], None] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.identity = _identifier(identity, "identity")
        self.trusted_peers = {_identifier(p, "peer") for p in trusted_peers}
        self.crypto = crypto
        self.event_sink = event_sink or (lambda event: None)
        self.clock = clock
        self._seen: set[tuple[str, str]] = set()

    def _record(self, action: str, message: PrivateMessage) -> None:
        # Never include plaintext, ciphertext, names, or endpoint in the ledger.
        self.event_sink({
            "schema": EVENT_SCHEMA,
            "event_type": "private_line." + action,
            "message_id": message.message_id,
            "channel_id": message.channel_id,
            "sender_id": message.sender_id,
            "recipient_id": message.recipient_id,
            "created_at": message.created_at,
            "ciphertext_sha256": message.ciphertext_sha256,
        })

    def seal(self, *, channel_id: str, recipient_id: str, plaintext: str,
             route: Route) -> PrivateMessage:
        validate_route(route)
        channel_id = _identifier(channel_id, "channel")
        recipient_id = _identifier(recipient_id, "recipient")
        if recipient_id not in self.trusted_peers:
            raise PrivateLineError("recipient_not_trusted")
        if not isinstance(plaintext, str) or not plaintext:
            raise PrivateLineError("message_must_not_be_empty")
        raw = plaintext.encode("utf-8")
        if len(raw) > MAX_MESSAGE_BYTES:
            raise PrivateLineError("message_too_large")

        message_id = str(uuid.uuid4())
        created_at = int(self.clock())
        aad = _associated_data(message_id, channel_id, self.identity,
                               recipient_id, created_at)
        # No plaintext fallback: provider errors propagate and no envelope is emitted.
        ciphertext = self.crypto.encrypt(raw, aad)
        if not isinstance(ciphertext, bytes) or not ciphertext:
            raise PrivateLineError("crypto_provider_returned_invalid_ciphertext")
        digest = hashlib.sha256(ciphertext).hexdigest()
        message = PrivateMessage(
            schema=EVENT_SCHEMA,
            message_id=message_id,
            channel_id=channel_id,
            sender_id=self.identity,
            recipient_id=recipient_id,
            created_at=created_at,
            ciphertext_b64=base64.b64encode(ciphertext).decode("ascii"),
            ciphertext_sha256=digest,
        )
        self._record("sealed", message)
        return message

    def open(self, message: PrivateMessage) -> str:
        if message.schema != EVENT_SCHEMA:
            raise PrivateLineError("unsupported_event_schema")
        _identifier(message.message_id, "message_id")
        _identifier(message.channel_id, "channel")
        _identifier(message.sender_id, "sender")
        _identifier(message.recipient_id, "recipient")
        if message.recipient_id != self.identity:
            raise PrivateLineError("wrong_recipient")
        if message.sender_id not in self.trusted_peers:
            raise PrivateLineError("sender_not_trusted")
        replay_key = (message.sender_id, message.message_id)
        if replay_key in self._seen:
            raise PrivateLineError("replayed_message")
        try:
            ciphertext = base64.b64decode(message.ciphertext_b64, validate=True)
        except (ValueError, TypeError):
            raise PrivateLineError("invalid_ciphertext_encoding") from None
        if hashlib.sha256(ciphertext).hexdigest() != message.ciphertext_sha256:
            raise PrivateLineError("ciphertext_integrity_mismatch")
        aad = _associated_data(message.message_id, message.channel_id,
                               message.sender_id, message.recipient_id,
                               message.created_at)
        plaintext = self.crypto.decrypt(ciphertext, aad)
        if not isinstance(plaintext, bytes) or len(plaintext) > MAX_MESSAGE_BYTES:
            raise PrivateLineError("invalid_decrypted_payload")
        try:
            result = plaintext.decode("utf-8")
        except UnicodeDecodeError:
            raise PrivateLineError("invalid_plaintext_encoding") from None
        self._seen.add(replay_key)
        self._record("opened", message)
        return result
