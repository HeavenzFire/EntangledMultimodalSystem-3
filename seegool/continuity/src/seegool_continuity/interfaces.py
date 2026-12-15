"""Worker and infrastructure ports — Zachary Dakota Hulse."""

from __future__ import annotations

from typing import Protocol, Iterable, Mapping

from .models import BackupManifest, WorkerVote


class WorkerContinuityPort(Protocol):
    """Explicit, least-privilege boundary implemented by each Seegool worker."""

    worker_id: str

    def describe_export(self) -> Mapping[str, str]: ...
    def export_snapshot(self, *, user_authorized: bool, snapshot_id: str) -> Iterable[bytes]: ...
    def validate_import(self, package: bytes, *, dry_run: bool) -> Mapping[str, str]: ...
    def stage_import(self, package: bytes, *, idempotency_key: str) -> str: ...
    def activate_import(self, staging_id: str, *, user_authorized: bool) -> None: ...
    def verify_restored(self, snapshot_id: str) -> Mapping[str, str]: ...


class ExportSource(Protocol):
    worker_id: str
    schema_version: str

    def export_snapshot(self, *, user_authorized: bool) -> Iterable[bytes]: ...


class ImportTarget(Protocol):
    worker_id: str

    def stage_import(self, package: bytes, *, idempotency_key: str) -> str: ...
    def validate_staged(self, staging_id: str) -> Mapping[str, str]: ...
    def activate_staged(self, staging_id: str, *, user_authorized: bool) -> None: ...


class EncryptionProvider(Protocol):
    algorithm_id: str

    def encrypt(self, plaintext: bytes, *, associated_data: bytes) -> bytes: ...
    def decrypt(self, ciphertext: bytes, *, associated_data: bytes) -> bytes: ...


class KeyProvider(Protocol):
    def get_user_authorized_key(self, *, purpose: str) -> bytes: ...


class BackupStore(Protocol):
    def put(self, snapshot_id: str, encrypted_package: bytes) -> None: ...
    def get(self, snapshot_id: str) -> bytes: ...
    def list_snapshots(self) -> Iterable[BackupManifest]: ...


class MigrationAdapter(Protocol):
    source_platform: str
    target_worker: str

    def transform(self, source_package: bytes, *, mapping_version: str) -> bytes: ...


class VoteVerifier(Protocol):
    def verify(self, vote: WorkerVote) -> bool: ...


class EvidenceLedger(Protocol):
    def append(self, event: Mapping[str, str]) -> str: ...
    def verify_chain(self) -> bool: ...
