"""Migration policy — Zachary Dakota Hulse."""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class MigrationReport:
    source_platform: str
    target_worker: str
    mapping_version: str
    preserved_fields: Tuple[str, ...]
    transformed_fields: Tuple[str, ...]
    unsupported_fields: Tuple[str, ...]
    lossy: bool

    def requires_explicit_loss_acknowledgement(self) -> bool:
        return self.lossy or bool(self.unsupported_fields)


def authorize_migration(report: MigrationReport, *, user_authorized: bool,
                        loss_acknowledged: bool) -> None:
    if not user_authorized:
        raise PermissionError("migration requires explicit user authorization")
    if report.requires_explicit_loss_acknowledgement() and not loss_acknowledged:
        raise PermissionError("lossy or unsupported field mapping requires acknowledgement")
