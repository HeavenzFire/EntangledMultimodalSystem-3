# Copyright (c) 2026 Zachary Dakota Hulse. All rights reserved.
"""Default-deny privacy policy primitives for HeavenzFire UnifiedField."""
from __future__ import annotations
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional
from urllib.parse import parse_qsl, urlsplit

class PrivacyDenied(PermissionError):
    """A privacy-sensitive operation lacks explicit authorization."""

@dataclass(frozen=True)
class EgressRule:
    """Exact-host egress allowance; wildcard hosts are forbidden."""
    host: str
    ports: tuple[int, ...] = (443,)
    schemes: tuple[str, ...] = ("https",)
    def __post_init__(self) -> None:
        normalized = self.host.lower().rstrip(".")
        if not normalized or "*" in normalized or "/" in normalized:
            raise ValueError("EgressRule.host must be one exact DNS hostname")
        if any(port < 1 or port > 65535 for port in self.ports):
            raise ValueError("EgressRule ports must be valid TCP ports")
        if any(scheme != "https" for scheme in self.schemes):
            raise ValueError("Only HTTPS egress rules are supported")
        object.__setattr__(self, "host", normalized)

@dataclass(frozen=True)
class ConsentGrant:
    """Narrow, expiring, explicit consent for one purpose and destination."""
    consent_id: str
    subject: str
    purpose: str
    destination: str
    data_categories: tuple[str, ...]
    granted_at: datetime
    expires_at: datetime
    explicit: bool = False

    def valid_for(self, *, purpose: str, destination: str,
                  data_categories: Iterable[str],
                  now: Optional[datetime] = None) -> bool:
        now = now or datetime.now(timezone.utc)
        if not self.explicit or not self.consent_id.strip() or not self.subject.strip():
            return False
        if self.granted_at.tzinfo is None or self.expires_at.tzinfo is None:
            return False
        if now < self.granted_at or now >= self.expires_at:
            return False
        if self.purpose != purpose or self.destination.lower().rstrip(".") != destination:
            return False
        return set(data_categories).issubset(set(self.data_categories))

@dataclass
class PrivacyPolicy:
    """Default-deny policy; telemetry, analytics, and crash upload are disabled."""
    offline: bool = True
    telemetry_enabled: bool = False
    analytics_enabled: bool = False
    crash_upload_enabled: bool = False
    egress_rules: tuple[EgressRule, ...] = field(default_factory=tuple)

    def authorize_egress(self, url: str, *, purpose: str,
                         data_categories: Iterable[str] = (),
                         consent: Optional[ConsentGrant] = None,
                         now: Optional[datetime] = None) -> bool:
        """Allow only exact-host HTTPS with matching, live, explicit consent."""
        if self.offline:
            raise PrivacyDenied("Offline mode denies all network egress")
        purpose_key = purpose.strip().lower().replace("_", "-")
        if purpose_key in {"telemetry", "analytics", "crash-reporting", "crash-upload"}:
            raise PrivacyDenied("Telemetry, analytics, and crash uploads are disabled")
        if not purpose.strip():
            raise PrivacyDenied("A non-empty purpose is required")
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname:
            raise PrivacyDenied("Only absolute HTTPS destinations are eligible")
        if parsed.username or parsed.password or parsed.fragment:
            raise PrivacyDenied("Credentials and fragments are forbidden in egress URLs")
        sensitive_query_names = re.compile(
            r"^(?:key|api[_-]?key|token|access[_-]?token|auth|authorization|secret|password|signature|credential)$",
            re.IGNORECASE,
        )
        if any(sensitive_query_names.match(name) for name, _ in parse_qsl(parsed.query, keep_blank_values=True)):
            raise PrivacyDenied("Credential-like query parameters are forbidden")
        host = parsed.hostname.lower().rstrip(".")
        try:
            port = parsed.port or 443
        except ValueError as exc:
            raise PrivacyDenied("Invalid destination port") from exc
        allowed = any(rule.host == host and port in rule.ports and "https" in rule.schemes
                      for rule in self.egress_rules)
        if not allowed:
            raise PrivacyDenied("Destination is not on the exact-host egress allowlist")
        categories = tuple(data_categories)
        if any("telemetry" in item.lower() or "analytics" in item.lower()
               for item in categories):
            raise PrivacyDenied("Telemetry and analytics data categories are prohibited")
        if consent is None or not consent.valid_for(
            purpose=purpose, destination=host, data_categories=categories, now=now
        ):
            raise PrivacyDenied("Matching explicit, unexpired export consent is required")
        return True

_SECRET_KEY = re.compile(
    r"(?:password|passwd|secret|token|api[_-]?key|authorization|cookie|private[_-]?key)",
    re.IGNORECASE,
)
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_KEY_VALUE = re.compile(
    r"""(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret)(\s*[:=]\s*)["']?[^\s,;:"']+"""
)

def redact(value: Any, replacement: str = "[REDACTED]") -> Any:
    """Return a redacted copy; never mutates caller-owned structures."""
    if isinstance(value, Mapping):
        return {str(key): replacement if _SECRET_KEY.search(str(key))
                else redact(item, replacement) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item, replacement) for item in value]
    if isinstance(value, tuple):
        return tuple(redact(item, replacement) for item in value)
    if isinstance(value, str):
        return _KEY_VALUE.sub(lambda match: match.group(1) + match.group(2) + replacement,
                              _BEARER.sub("Bearer " + replacement, value))
    return value

def encrypt_at_rest(plaintext: bytes, key: bytes) -> bytes:
    """AES-256-GCM authenticated encryption; caller owns key storage and rotation."""
    if len(key) != 32:
        raise ValueError("AES-256-GCM requires a 32-byte key")
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError as exc:
        raise RuntimeError("Install the declared cryptography dependency") from exc
    nonce = os.urandom(12)
    return b"HF1" + nonce + AESGCM(key).encrypt(
        nonce, plaintext, b"HeavenzFire:UnifiedField:v1"
    )

def decrypt_at_rest(ciphertext: bytes, key: bytes) -> bytes:
    """Authenticate and decrypt an encrypt_at_rest payload."""
    if len(key) != 32 or not ciphertext.startswith(b"HF1") or len(ciphertext) < 31:
        raise ValueError("Invalid encrypted payload or key")
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError as exc:
        raise RuntimeError("Install the declared cryptography dependency") from exc
    return AESGCM(key).decrypt(ciphertext[3:15], ciphertext[15:],
                               b"HeavenzFire:UnifiedField:v1")

def secure_delete(path: str | Path, *, allowed_root: str | Path) -> bool:
    """Unlink one regular file beneath an approved root; not forensic erasure."""
    root = Path(allowed_root).resolve(strict=True)
    target = Path(path)
    if target.is_symlink():
        raise PrivacyDenied("Refusing to delete through a symbolic link")
    resolved = target.resolve(strict=True)
    if resolved == root or root not in resolved.parents or not resolved.is_file():
        raise PrivacyDenied("Deletion target must be a regular file beneath allowed_root")
    resolved.unlink()
    return not resolved.exists()

def canonical_data_digest(data: Any) -> str:
    """Stable local integrity digest; not anonymization or encryption."""
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()
