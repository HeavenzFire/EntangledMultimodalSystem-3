"""Portable W15 records. Created by Zachary Dakota Hulse."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Tuple


class Decision(str, Enum):
    AFFIRM = "affirm"
    NEEDS_EVIDENCE = "needs-evidence"
    REJECT = "reject"


@dataclass(frozen=True)
class BackupManifest:
    format_id: str
    format_version: int
    snapshot_id: str
    source_worker: str
    source_schema: str
    created_at: str
    encryption: str
    payload_digest: str
    payload_size: int
    parent_snapshot_id: str | None = None

    def validate(self) -> None:
        if self.format_id != "seegool.backup":
            raise ValueError("unsupported backup format")
        if self.format_version != 1:
            raise ValueError("unsupported backup version")
        for name, value in (
            ("snapshot_id", self.snapshot_id),
            ("source_worker", self.source_worker),
            ("source_schema", self.source_schema),
            ("created_at", self.created_at),
            ("encryption", self.encryption),
            ("payload_digest", self.payload_digest),
        ):
            if not value or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        if self.payload_size < 0:
            raise ValueError("payload_size cannot be negative")
        if self.encryption.lower() in {"none", "plaintext", "cleartext"}:
            raise ValueError("unencrypted backups are prohibited")


@dataclass(frozen=True)
class WorkerVote:
    worker_id: str
    proposal_id: str
    proposal_version: str
    evidence_digest: str
    decision: Decision
    rationale_code: str
    evidence_refs: Tuple[str, ...] = ()
    signature: str = ""


@dataclass(frozen=True)
class ConsensusResult:
    decision: Decision
    affirm_count: int
    needs_evidence_count: int
    reject_count: int
    missing_workers: Tuple[str, ...]
    reason: str
