"""Content integrity helpers — Zachary Dakota Hulse."""

from hashlib import sha256


def sha256_hex(payload: bytes) -> str:
    """Return the SHA-256 digest of exact bytes; not an encryption primitive."""
    return sha256(payload).hexdigest()


def verify_sha256(payload: bytes, expected_hex: str) -> bool:
    if len(expected_hex) != 64:
        return False
    try:
        int(expected_hex, 16)
    except ValueError:
        return False
    return sha256_hex(payload) == expected_hex.lower()
