"""Append-only Merkle checkpoints for the UF-02 SQLite memory ledger.

Authored for HeavenzFire by Zachary Dakota Hulse.
Checkpoints are local integrity commitments, not signatures or external timestamps.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .memory_ledger import (
    GENESIS_HASH,
    LedgerIntegrityError,
    _canonical_json,
    _entry_hash,
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _leaf_hash(entry_hash: str) -> str:
    return _sha256(b"\x00" + bytes.fromhex(entry_hash))


def _parent_hash(left: str, right: str) -> str:
    return _sha256(b"\x01" + bytes.fromhex(left) + bytes.fromhex(right))


def _merkle_root(leaves: List[str]) -> str:
    if not leaves:
        raise ValueError("a Merkle tree requires at least one leaf")
    level = list(leaves)
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [
            _parent_hash(level[index], level[index + 1])
            for index in range(0, len(level), 2)
        ]
    return level[0]


def _merkle_proof(leaves: List[str], leaf_index: int) -> List[Dict[str, str]]:
    if not leaves or not 0 <= leaf_index < len(leaves):
        raise ValueError("leaf_index is outside the Merkle tree")
    proof: List[Dict[str, str]] = []
    level = list(leaves)
    index = leaf_index
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        sibling_index = index - 1 if index % 2 else index + 1
        proof.append({
            "side": "left" if index % 2 else "right",
            "hash": level[sibling_index],
        })
        level = [
            _parent_hash(level[offset], level[offset + 1])
            for offset in range(0, len(level), 2)
        ]
        index //= 2
    return proof


def _verify_proof(leaf: str, proof: List[Dict[str, str]], root: str) -> bool:
    current = leaf
    for item in proof:
        if item.get("side") == "left":
            current = _parent_hash(item["hash"], current)
        elif item.get("side") == "right":
            current = _parent_hash(current, item["hash"])
        else:
            return False
    return current == root


class MerkleCheckpointStore:
    """Persist immutable Merkle roots alongside the existing ledger database."""

    def __init__(self, ledger_path: Union[str, Path]) -> None:
        self.path = str(ledger_path)
        if self.path == ":memory:":
            raise ValueError("checkpoints require the file-backed UF-02 ledger")
        Path(self.path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS memory_checkpoints (
                    checkpoint_sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    start_sequence INTEGER NOT NULL,
                    end_sequence INTEGER NOT NULL,
                    leaf_count INTEGER NOT NULL,
                    root_hash TEXT NOT NULL,
                    previous_checkpoint_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    checkpoint_hash TEXT NOT NULL UNIQUE
                );
                CREATE TRIGGER IF NOT EXISTS memory_checkpoints_no_update
                BEFORE UPDATE ON memory_checkpoints
                BEGIN SELECT RAISE(ABORT, 'memory checkpoints are append-only'); END;
                CREATE TRIGGER IF NOT EXISTS memory_checkpoints_no_delete
                BEFORE DELETE ON memory_checkpoints
                BEGIN SELECT RAISE(ABORT, 'memory checkpoints are append-only'); END;
                """
            )

    def _connection(self):
        db = sqlite3.connect(self.path, timeout=10.0, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout = 10000")
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA synchronous = FULL")
        return db

    @staticmethod
    def _verify_entry_rows(rows: List[sqlite3.Row]) -> None:
        previous = GENESIS_HASH
        for expected, row in enumerate(rows, start=1):
            record = dict(row)
            if record["sequence"] != expected:
                raise LedgerIntegrityError(f"sequence gap at {expected}")
            if record["previous_hash"] != previous:
                raise LedgerIntegrityError(f"previous_hash mismatch at sequence {expected}")
            material = {
                "entry_id": record["entry_id"],
                "created_at": record["created_at"],
                "subject_ref": record["subject_ref"],
                "memory_type": record["memory_type"],
                "payload_json": _canonical_json(json.loads(record["payload_json"])),
                "previous_hash": record["previous_hash"],
            }
            digest = _entry_hash(material)
            if digest != record["entry_hash"]:
                raise LedgerIntegrityError(f"entry hash mismatch at sequence {expected}")
            previous = digest

    @staticmethod
    def _checkpoint_material(
        start_sequence: int,
        end_sequence: int,
        leaf_count: int,
        root_hash: str,
        previous_checkpoint_hash: str,
        created_at: str,
    ) -> Dict[str, Any]:
        return {
            "schema": "heavenzfire.merkle-checkpoint.v1",
            "start_sequence": start_sequence,
            "end_sequence": end_sequence,
            "leaf_count": leaf_count,
            "root_hash": root_hash,
            "previous_checkpoint_hash": previous_checkpoint_hash,
            "created_at": created_at,
        }

    def create_checkpoint(self) -> Dict[str, Any]:
        """Atomically checkpoint all entries since the previous checkpoint."""
        db = self._connection()
        try:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute(
                "SELECT * FROM memory_entries ORDER BY sequence"
            ).fetchall()
            self._verify_entry_rows(rows)
            previous = db.execute(
                "SELECT end_sequence, checkpoint_hash FROM memory_checkpoints "
                "ORDER BY checkpoint_sequence DESC LIMIT 1"
            ).fetchone()
            start = (previous["end_sequence"] + 1) if previous else 1
            pending = [row for row in rows if row["sequence"] >= start]
            if not pending:
                raise ValueError("no new ledger entries to checkpoint")
            leaf_hashes = [_leaf_hash(row["entry_hash"]) for row in pending]
            root = _merkle_root(leaf_hashes)
            end = pending[-1]["sequence"]
            previous_hash = previous["checkpoint_hash"] if previous else GENESIS_HASH
            created_at = datetime.now(timezone.utc).isoformat(
                timespec="microseconds"
            ).replace("+00:00", "Z")
            material = self._checkpoint_material(
                start, end, len(pending), root, previous_hash, created_at
            )
            checkpoint_hash = _sha256(_canonical_json(material).encode("utf-8"))
            cursor = db.execute(
                """INSERT INTO memory_checkpoints
                (start_sequence, end_sequence, leaf_count, root_hash,
                 previous_checkpoint_hash, created_at, checkpoint_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (start, end, len(pending), root, previous_hash, created_at, checkpoint_hash),
            )
            db.commit()
            return {
                "checkpoint_sequence": cursor.lastrowid,
                **material,
                "checkpoint_hash": checkpoint_hash,
            }
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def checkpoints(self) -> List[Dict[str, Any]]:
        db = self._connection()
        try:
            rows = db.execute(
                "SELECT * FROM memory_checkpoints ORDER BY checkpoint_sequence"
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            db.close()

    def verify(self) -> Dict[str, Any]:
        """Verify the ledger, every checkpoint link, and every committed Merkle root."""
        db = self._connection()
        try:
            rows = db.execute(
                "SELECT * FROM memory_entries ORDER BY sequence"
            ).fetchall()
            checkpoint_rows = db.execute(
                "SELECT * FROM memory_checkpoints ORDER BY checkpoint_sequence"
            ).fetchall()
        finally:
            db.close()
        self._verify_entry_rows(rows)
        expected_start = 1
        previous_checkpoint_hash = GENESIS_HASH
        for expected_checkpoint, checkpoint in enumerate(checkpoint_rows, start=1):
            item = dict(checkpoint)
            if item["checkpoint_sequence"] != expected_checkpoint:
                raise LedgerIntegrityError("checkpoint sequence gap")
            if item["start_sequence"] != expected_start:
                raise LedgerIntegrityError("checkpoint range gap or overlap")
            if item["end_sequence"] < item["start_sequence"]:
                raise LedgerIntegrityError("invalid checkpoint range")
            selected = [
                row for row in rows
                if item["start_sequence"] <= row["sequence"] <= item["end_sequence"]
            ]
            if len(selected) != item["leaf_count"] or not selected:
                raise LedgerIntegrityError("checkpoint leaf count mismatch")
            if selected[0]["sequence"] != item["start_sequence"] or selected[-1]["sequence"] != item["end_sequence"]:
                raise LedgerIntegrityError("checkpoint does not cover a contiguous range")
            root = _merkle_root([_leaf_hash(row["entry_hash"]) for row in selected])
            if root != item["root_hash"]:
                raise LedgerIntegrityError("Merkle root mismatch")
            if item["previous_checkpoint_hash"] != previous_checkpoint_hash:
                raise LedgerIntegrityError("checkpoint predecessor mismatch")
            material = self._checkpoint_material(
                item["start_sequence"], item["end_sequence"], item["leaf_count"],
                item["root_hash"], item["previous_checkpoint_hash"], item["created_at"],
            )
            digest = _sha256(_canonical_json(material).encode("utf-8"))
            if digest != item["checkpoint_hash"]:
                raise LedgerIntegrityError("checkpoint hash mismatch")
            previous_checkpoint_hash = digest
            expected_start = item["end_sequence"] + 1
        return {
            "valid": True,
            "ledger_entries": len(rows),
            "checkpoints": len(checkpoint_rows),
            "checkpoint_head_hash": previous_checkpoint_hash,
        }

    def inclusion_proof(self, entry_sequence: int) -> Dict[str, Any]:
        """Return an inclusion proof for an entry covered by a stored checkpoint."""
        if not isinstance(entry_sequence, int) or entry_sequence < 1:
            raise ValueError("entry_sequence must be a positive integer")
        db = self._connection()
        try:
            checkpoint = db.execute(
                "SELECT * FROM memory_checkpoints WHERE start_sequence <= ? "
                "AND end_sequence >= ? ORDER BY checkpoint_sequence LIMIT 1",
                (entry_sequence, entry_sequence),
            ).fetchone()
            if checkpoint is None:
                raise KeyError(entry_sequence)
            rows = db.execute(
                "SELECT sequence, entry_hash FROM memory_entries "
                "WHERE sequence BETWEEN ? AND ? ORDER BY sequence",
                (checkpoint["start_sequence"], checkpoint["end_sequence"]),
            ).fetchall()
        finally:
            db.close()
        leaves = [_leaf_hash(row["entry_hash"]) for row in rows]
        offset = entry_sequence - checkpoint["start_sequence"]
        return {
            "schema": "heavenzfire.merkle-proof.v1",
            "entry_sequence": entry_sequence,
            "entry_hash": rows[offset]["entry_hash"],
            "checkpoint_sequence": checkpoint["checkpoint_sequence"],
            "checkpoint_hash": checkpoint["checkpoint_hash"],
            "root_hash": checkpoint["root_hash"],
            "proof": _merkle_proof(leaves, offset),
        }

    @staticmethod
    def verify_inclusion_proof(proof: Dict[str, Any]) -> bool:
        """Verify a proof against its supplied root; trust in that root is external."""
        if not isinstance(proof, dict) or proof.get("schema") != "heavenzfire.merkle-proof.v1":
            return False
        try:
            leaf = _leaf_hash(proof["entry_hash"])
            return _verify_proof(leaf, proof["proof"], proof["root_hash"])
        except (KeyError, TypeError, ValueError):
            return False
