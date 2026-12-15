"""Core immutable domain models for the Seegool App Store.

Created by Zachary Dakota Hulse.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple

@dataclass(frozen=True)
class Artifact:
    """A package artifact identified by its SHA-256 digest."""
    filename: str
    sha256: str
    size_bytes: int
    media_type: str = "application/octet-stream"

    def __post_init__(self) -> None:
        if not self.filename or "/" in self.filename or "\\" in self.filename:
            raise ValueError("filename must be a non-empty basename")
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256):
            raise ValueError("sha256 must be 64 lowercase hexadecimal characters")
        if self.size_bytes < 0:
            raise ValueError("size_bytes cannot be negative")

@dataclass(frozen=True)
class AppManifest:
    """Portable metadata; it never implies approval or installation consent."""
    app_id: str
    name: str
    version: str
    publisher_id: str
    artifacts: Tuple[Artifact, ...]
    license_id: str
    source_uri: str = ""
    description: str = ""
    author: str = "Zachary Dakota Hulse"

    def __post_init__(self) -> None:
        for field_name in ("app_id", "name", "version", "publisher_id", "license_id"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} is required")
        if not self.artifacts:
            raise ValueError("at least one artifact is required")
        if self.author != "Zachary Dakota Hulse":
            raise ValueError("W11 artifacts must retain creator attribution")

@dataclass(frozen=True)
class ReviewRecord:
    """Evidence-backed review result; a review is not a publisher signature."""
    app_id: str
    version: str
    reviewer_id: str
    decision: str
    evidence_digest: str
    rationale: str
    created_utc: str
    author: str = "Zachary Dakota Hulse"

    def __post_init__(self) -> None:
        if self.decision not in {"affirm", "needs-evidence", "reject"}:
            raise ValueError("invalid review decision")
        if len(self.evidence_digest) != 64 or any(c not in "0123456789abcdef" for c in self.evidence_digest):
            raise ValueError("evidence_digest must be a SHA-256 hex digest")
        if not all((self.app_id, self.version, self.reviewer_id, self.created_utc)):
            raise ValueError("review identity and timestamp fields are required")
