"""Safe, local-first llms.txt discovery primitives.

Authored by Zachary Dakota Hulse for HeavenzFire UnifiedField.
Discovered content is untrusted data, never authorization.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit

AUTHOR = "Zachary Dakota Hulse"
MAX_DOCUMENT_BYTES = 262_144
_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


class DiscoveryError(ValueError):
    """Malformed or policy-incompatible discovery input."""


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DiscoveryError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _strict_json(data: bytes, limit: int) -> dict[str, Any]:
    if len(data) > limit:
        raise DiscoveryError("document exceeds configured size limit")
    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=_no_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DiscoveryError("invalid UTF-8 JSON") from exc
    if not isinstance(value, dict):
        raise DiscoveryError("JSON root must be an object")
    return value


def _safe_link(target: str) -> bool:
    if any(ord(ch) < 32 for ch in target) or "\\" in target:
        return False
    try:
        parsed = urlsplit(target)
        if parsed.scheme:
            return parsed.scheme.lower() == "https" and bool(parsed.netloc) and not parsed.username and not parsed.password
        return not parsed.netloc and not target.startswith(("//", "/", ".."))
    except ValueError:
        return False


def parse_llms_text(text: str, max_bytes: int = MAX_DOCUMENT_BYTES) -> dict[str, Any]:
    """Parse bounded Markdown links; never follows, evaluates, or executes content."""
    if not isinstance(text, str):
        raise DiscoveryError("llms content must be text")
    if len(text.encode("utf-8")) > max_bytes:
        raise DiscoveryError("llms document exceeds configured size limit")
    if "\x00" in text or any(ord(c) < 32 and c not in "\n\r\t" for c in text):
        raise DiscoveryError("llms document contains control characters")
    links = []
    for target in _LINK_RE.findall(text):
        target = target.strip()
        if not _safe_link(target):
            raise DiscoveryError(f"unsafe discovery link: {target[:80]}")
        links.append(target)
    title = next((line[2:].strip() for line in text.splitlines() if line.startswith("# ")), "")
    return {"title": title, "links": links, "text": text, "trusted": False}


def validate_manifest(manifest: dict[str, Any]) -> None:
    """Validate metadata while refusing to confer authority."""
    if manifest.get("schema") != "heavenzfire.unifiedfield.discovery.v1":
        raise DiscoveryError("unsupported discovery manifest schema")
    if manifest.get("author") != AUTHOR:
        raise DiscoveryError("manifest author mismatch")
    if manifest.get("discovery_only") is not True or manifest.get("execution_authority") is not False:
        raise DiscoveryError("discovery must be descriptive and non-authoritative")
    capabilities = manifest.get("capabilities")
    if not isinstance(capabilities, list):
        raise DiscoveryError("capabilities must be a list")
    for capability in capabilities:
        if not isinstance(capability, dict) or capability.get("authorization_status") != "approved":
            raise DiscoveryError("only explicitly approved capabilities may be advertised")
        if not capability.get("authorization_evidence"):
            raise DiscoveryError("approved capability requires authorization evidence")
    layers = manifest.get("layer_verification")
    if not isinstance(layers, list):
        raise DiscoveryError("layer_verification must be a list")
    for layer in layers:
        verdict = layer.get("verdict") if isinstance(layer, dict) else None
        if isinstance(verdict, bool) or verdict not in (-1, 0, 1):
            raise DiscoveryError("layer verdict must be integer -1, 0, or +1")


def evaluate_consensus(verdicts: Iterable[dict[str, Any]], self_id: str) -> dict[str, Any]:
    """Require two independent +1s with evidence; deduplicate worker IDs; any -1 blocks."""
    independent = [v for v in verdicts if v.get("worker_id") != self_id]
    rejects = [v for v in independent if not isinstance(v.get("verdict"), bool) and v.get("verdict") == -1]
    approval_ids = {
        v.get("worker_id") for v in independent
        if not isinstance(v.get("verdict"), bool)
        and v.get("verdict") == 1 and v.get("evidence_ref") and v.get("worker_id")
    }
    return {
        "ready": len(approval_ids) >= 2 and not rejects,
        "independent_approvals": len(approval_ids),
        "unresolved_rejections": len(rejects),
        "abstentions": sum(v.get("verdict") == 0 for v in independent),
    }


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def write_offline_cache(source: Path, cache_path: Path) -> dict[str, Any]:
    """Write a local cache pair; no network, telemetry, or cloud dependency."""
    payload = source.read_bytes()
    if len(payload) > MAX_DOCUMENT_BYTES:
        raise DiscoveryError("source exceeds cache size limit")
    metadata = {
        "schema": "heavenzfire.unifiedfield.cache.v1", "author": AUTHOR,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "cached_at_epoch": int(time.time()), "source_name": source.name,
        "network_required": False,
    }
    _atomic_write(cache_path, payload)
    meta_path = cache_path.with_name(cache_path.name + ".meta.json")
    _atomic_write(meta_path, (json.dumps(metadata, sort_keys=True, separators=(",", ":")) + "\n").encode())
    return metadata


def verify_cache(cache_path: Path, max_age_seconds: int | None = None, now: int | None = None) -> dict[str, Any]:
    """Detect missing, modified, malformed, or stale offline cache entries."""
    meta_path = cache_path.with_name(cache_path.name + ".meta.json")
    try:
        payload = cache_path.read_bytes()
        metadata = _strict_json(meta_path.read_bytes(), 16_384)
    except OSError as exc:
        return {"valid": False, "reason": "cache_missing", "error": str(exc)}
    except DiscoveryError:
        return {"valid": False, "reason": "metadata_invalid"}
    actual = hashlib.sha256(payload).hexdigest()
    if metadata.get("author") != AUTHOR or metadata.get("schema") != "heavenzfire.unifiedfield.cache.v1":
        return {"valid": False, "reason": "metadata_invalid"}
    if actual != metadata.get("sha256"):
        return {"valid": False, "reason": "tampered_or_corrupt"}
    age = (int(time.time()) if now is None else now) - int(metadata.get("cached_at_epoch", 0))
    stale = max_age_seconds is not None and age > max_age_seconds
    return {"valid": not stale, "reason": "stale" if stale else "ok", "sha256": actual, "age_seconds": age}


def canonical_manifest_payload(manifest: dict[str, Any]) -> bytes:
    """Canonical signing bytes; detached signature metadata is excluded entirely."""
    unsigned = {key: value for key, value in manifest.items() if key != "signature"}
    return json.dumps(unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_manifest_file(manifest_path: Path, private_key_path: Path, signature_path: Path, key_id: str) -> dict[str, Any]:
    """Sign a manifest with an operator-owned Ed25519 PEM key; key never enters repo."""
    manifest = _strict_json(manifest_path.read_bytes(), 131_072)
    validate_manifest(manifest)
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        key = serialization.load_pem_private_key(private_key_path.read_bytes(), password=None)
        if not isinstance(key, Ed25519PrivateKey):
            raise DiscoveryError("signing key must be Ed25519")
        signature = key.sign(canonical_manifest_payload(manifest))
    except ImportError as exc:
        raise DiscoveryError("cryptography package required for Ed25519 signing") from exc
    _atomic_write(signature_path, signature)
    manifest["signature"] = {
        "algorithm": "Ed25519", "status": "signed",
        "signature_file": signature_path.name, "public_key_id": key_id,
        "key_provisioning": "trusted public key supplied out-of-band",
    }
    _atomic_write(manifest_path, (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return manifest["signature"]


def verify_ed25519_signature(payload: bytes, signature: bytes, public_key_pem: bytes) -> bool:
    """Verify detached Ed25519 when cryptography is installed; otherwise fail closed."""
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        key = serialization.load_pem_public_key(public_key_pem)
        if not isinstance(key, Ed25519PublicKey):
            return False
        key.verify(signature, payload)
        return True
    except Exception:
        return False


def verify_manifest_signature(manifest: dict[str, Any], signature: bytes, public_key_pem: bytes) -> bool:
    """Verify signed manifest against a caller-provisioned trusted public key."""
    metadata = manifest.get("signature", {})
    if metadata.get("algorithm") != "Ed25519" or metadata.get("status") != "signed":
        return False
    return verify_ed25519_signature(canonical_manifest_payload(manifest), signature, public_key_pem)
