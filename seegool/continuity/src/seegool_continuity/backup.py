"""Backup orchestration boundary — Zachary Dakota Hulse."""

from .integrity import sha256_hex
from .models import BackupManifest


def build_manifest(*, snapshot_id: str, source_worker: str, source_schema: str,
                   created_at: str, encryption: str, encrypted_payload: bytes,
                   parent_snapshot_id: str | None = None) -> BackupManifest:
    if encryption.lower() in {"none", "plaintext", "cleartext"}:
        raise ValueError("refusing to manifest plaintext backup")
    manifest = BackupManifest(
        format_id="seegool.backup",
        format_version=1,
        snapshot_id=snapshot_id,
        source_worker=source_worker,
        source_schema=source_schema,
        created_at=created_at,
        encryption=encryption,
        payload_digest=sha256_hex(encrypted_payload),
        payload_size=len(encrypted_payload),
        parent_snapshot_id=parent_snapshot_id,
    )
    manifest.validate()
    return manifest
