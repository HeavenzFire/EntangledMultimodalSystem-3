"""AES-256-GCM vault with externally supplied master key and per-entry wrapped DEKs.

The master key is never written by this module. Load it from an OS keychain,
TPM-backed secret store, or another protected secret provider.
"""
from __future__ import annotations

import base64
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .core import _validate_envelope


class LocalWrappedKeyVault:
    """Encrypt reflections with unique DEKs; persist only master-key-wrapped DEKs."""

    def __init__(self, key_directory: str | os.PathLike[str], master_key: bytes):
        if not isinstance(master_key, bytes) or len(master_key) != 32:
            raise ValueError("master_key must be exactly 32 bytes (AES-256)")
        self._master = AESGCM(master_key)
        self.key_directory = Path(key_directory)
        self.key_directory.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.key_directory, 0o700)
        except OSError:
            pass

    def _path(self, key_id: str) -> Path:
        try:
            normalized = str(uuid.UUID(key_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("key_id must be a UUID") from exc
        if normalized != key_id:
            raise ValueError("key_id must use canonical UUID format")
        return self.key_directory / (normalized + ".wrapped.json")

    def create_envelope(self, plaintext: str | bytes) -> dict[str, str]:
        raw = plaintext.encode("utf-8") if isinstance(plaintext, str) else plaintext
        if not isinstance(raw, bytes):
            raise TypeError("plaintext must be str or bytes")
        key_id = str(uuid.uuid4())
        dek = AESGCM.generate_key(bit_length=256)
        nonce = os.urandom(12)
        wrap_nonce = os.urandom(12)
        aad = key_id.encode("ascii")
        ciphertext = AESGCM(dek).encrypt(nonce, raw, aad)
        wrapped_key = self._master.encrypt(wrap_nonce, dek, aad)
        record = {
            "wrap_nonce": base64.b64encode(wrap_nonce).decode("ascii"),
            "wrapped_key": base64.b64encode(wrapped_key).decode("ascii"),
        }
        path = self._path(key_id)
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            encoded = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
            view = memoryview(encoded)
            while view:
                written = os.write(fd, view)
                view = view[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
        return {
            "algorithm": "AES-256-GCM",
            "key_id": key_id,
            "nonce": base64.b64encode(nonce).decode("ascii"),
            "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
        }

    def _unwrap(self, key_id: str) -> bytes:
        path = self._path(key_id)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            wrap_nonce = base64.b64decode(record["wrap_nonce"], validate=True)
            wrapped_key = base64.b64decode(record["wrapped_key"], validate=True)
            if len(wrap_nonce) != 12:
                raise ValueError("invalid wrapped-key nonce")
            return self._master.decrypt(wrap_nonce, wrapped_key, key_id.encode("ascii"))
        except FileNotFoundError:
            raise KeyError("reflection key has been destroyed or is unavailable") from None
        except Exception as exc:
            raise ValueError("wrapped reflection key is corrupt or cannot be unwrapped") from exc

    def decrypt(self, key_id: str, envelope: dict[str, str]) -> bytes:
        safe = _validate_envelope(envelope)
        if safe["key_id"] != key_id:
            raise ValueError("key_id does not match encrypted envelope")
        dek = self._unwrap(key_id)
        nonce = base64.b64decode(safe["nonce"], validate=True)
        ciphertext = base64.b64decode(safe["ciphertext"], validate=True)
        try:
            return AESGCM(dek).decrypt(nonce, ciphertext, key_id.encode("ascii"))
        except Exception as exc:
            raise ValueError("reflection authentication failed") from exc

    def destroy_key(self, key_id: str) -> dict[str, object]:
        path = self._path(key_id)
        existed = path.exists()
        try:
            path.unlink()
        except FileNotFoundError:
            existed = False
        if os.name != "nt":
            directory_fd = os.open(self.key_directory, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        return {
            "key_id": key_id,
            "destroyed": True,
            "already_absent": not existed,
            "method": "delete_wrapped_dek",
            "at": datetime.now(timezone.utc).isoformat(),
        }
