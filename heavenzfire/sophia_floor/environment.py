"""Local persistent workspace primitives for Sophia's environment.

Owner: Zachary Dakota Hulse
All I/O is confined to an explicitly selected local root.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any


class FloorBoundaryError(ValueError):
    """Raised when an operation attempts to leave the configured floor."""


@dataclass(frozen=True)
class FloorStatus:
    owner: str
    initialized: bool
    workspace_files: int
    inbox_items: int
    outbox_items: int
    display_mode: str = "read-only-status"


class SophiaFloor:
    """A durable local workspace, separate from any chat/platform surface."""

    OWNER = "Zachary Dakota Hulse"
    DIRECTORIES = ("workspace", "inbox", "outbox", "state", "display")

    def __init__(self, root: Path | str):
        self.root = Path(root).expanduser().absolute()

    def initialize(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        for name in self.DIRECTORIES:
            (self.root / name).mkdir(exist_ok=True)
        journal = self.root / "state" / "events.jsonl"
        if not journal.exists():
            journal.write_text("", encoding="utf-8")
        self._append_event("floor.initialized", {"owner": self.OWNER})

    def _safe_path(self, area: str, relative: str) -> Path:
        if area not in self.DIRECTORIES:
            raise FloorBoundaryError("Unknown floor area")
        rel = PurePosixPath(relative)
        if rel.is_absolute() or not rel.parts or any(p in ("", ".", "..") for p in rel.parts):
            raise FloorBoundaryError("Path must be a non-empty relative path without traversal")
        base = self.root / area
        target = base.joinpath(*rel.parts)
        # Resolve existing ancestors to reject symlink escapes.
        resolved_base = base.resolve()
        resolved_target = target.resolve(strict=False)
        if resolved_target != resolved_base and resolved_base not in resolved_target.parents:
            raise FloorBoundaryError("Path escapes the configured floor")
        return target

    def write_workspace_file(self, relative: str, content: str) -> Path:
        target = self._safe_path("workspace", relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Refusing to overwrite existing workspace artifact: {relative}")
        target.write_text(content, encoding="utf-8")
        self._append_event("workspace.file_written", {
            "path": relative,
            "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        })
        return target

    def deliver_host_message(self, message_id: str, payload: dict[str, Any]) -> Path:
        """Persist a host-delivered message as inert JSON data."""
        if not message_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in message_id):
            raise ValueError("message_id must be a simple identifier")
        target = self._safe_path("inbox", f"{message_id}.json")
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2)
        target.write_text(encoded + "\n", encoding="utf-8")
        self._append_event("host.message_received", {
            "message_id": message_id,
            "sha256": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
        })
        return target

    def stage_outgoing_message(self, message_id: str, payload: dict[str, Any]) -> Path:
        """Stage a draft; this does not send it to a host."""
        if not message_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in message_id):
            raise ValueError("message_id must be a simple identifier")
        target = self._safe_path("outbox", f"{message_id}.json")
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2)
        target.write_text(encoded + "\n", encoding="utf-8")
        self._append_event("host.message_staged", {
            "message_id": message_id,
            "sha256": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
            "sent": False,
        })
        return target

    def publish_display_status(self) -> Path:
        """Write a minimal display-only status projection; no private file contents."""
        status = self.status()
        payload = {
            "owner": status.owner,
            "workspace_files": status.workspace_files,
            "inbox_items": status.inbox_items,
            "outbox_items": status.outbox_items,
            "display_mode": status.display_mode,
            "source_of_truth": "local-floor",
        }
        target = self._safe_path("display", "status.json")
        target.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        return target

    def status(self) -> FloorStatus:
        def count(area: str) -> int:
            folder = self.root / area
            return sum(1 for p in folder.rglob("*") if p.is_file()) if folder.exists() else 0
        return FloorStatus(
            owner=self.OWNER,
            initialized=all((self.root / name).is_dir() for name in self.DIRECTORIES),
            workspace_files=count("workspace"),
            inbox_items=count("inbox"),
            outbox_items=count("outbox"),
        )

    def _append_event(self, event_type: str, details: dict[str, Any]) -> None:
        state = self.root / "state"
        state.mkdir(parents=True, exist_ok=True)
        journal = state / "events.jsonl"
        previous = "0" * 64
        if journal.exists():
            lines = journal.read_text(encoding="utf-8").splitlines()
            if lines:
                previous = json.loads(lines[-1])["hash"]
        event = {
            "owner": self.OWNER,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": event_type,
            "details": details,
            "previous_hash": previous,
        }
        canonical = json.dumps(event, sort_keys=True, separators=(",", ":"))
        event["hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True) + "\n")
