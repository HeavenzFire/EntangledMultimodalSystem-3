"""Minimal append-only evidence ledger primitives — Zachary Dakota Hulse."""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Mapping


def event_digest(previous_digest: str, event: Mapping[str, str]) -> str:
    """Hash-link canonical event metadata. Never place payloads or secrets in events."""
    canonical = json.dumps(dict(event), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    material = previous_digest.encode("utf-8") + b"\n" + canonical.encode("utf-8")
    return sha256(material).hexdigest()
