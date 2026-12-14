"""Append-only reflection journal with consent gates and crypto-erasure workflow.

The journal stores encrypted envelopes, never plaintext reflections. Encryption and
key custody are deliberately delegated to a caller-owned KeyVault implementation.
Each reflection MUST use a unique data-encryption key so retraction cannot erase
unrelated entries. Hash chaining detects modification; it is not a signature and
does not authenticate the writer.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Protocol


class JournalError(Exception):
    """Base journal exception."""


class ConsentError(JournalError):
    """An operation is not covered by current, explicit consent."""


class RetractionError(JournalError):
    """A retraction workflow transition is invalid."""


class JournalIntegrityError(JournalError):
    """The append-only event chain is malformed or has been altered."""


class KeyVault(Protocol):
    """Caller-owned key custody boundary; implementations must be durable."""

    def decrypt(self, key_id: str, envelope: Mapping[str, str]) -> bytes:
        """Decrypt one envelope or raise if its key is unavailable."""

    def destroy_key(self, key_id: str) -> Mapping[str, Any]:
        """Irreversibly destroy a single-entry DEK and return an auditable receipt."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _digest(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _validate_envelope(envelope: Mapping[str, Any]) -> dict[str, str]:
    required = ("algorithm", "key_id", "nonce", "ciphertext")
    if not isinstance(envelope, Mapping) or any(k not in envelope for k in required):
        raise ValueError("encrypted envelope requires algorithm, key_id, nonce, ciphertext")
    result = {k: envelope[k] for k in required}
    if result["algorithm"] != "AES-256-GCM":
        raise ValueError("only AES-256-GCM envelopes are accepted")
    if not all(isinstance(v, str) and v for v in result.values()):
        raise ValueError("envelope fields must be non-empty strings")
    if len(result["key_id"]) > 256 or len(result["nonce"]) > 128:
        raise ValueError("envelope identifier or nonce exceeds limit")
    try:
        nonce = base64.b64decode(result["nonce"], validate=True)
        ciphertext = base64.b64decode(result["ciphertext"], validate=True)
    except Exception as exc:
        raise ValueError("nonce and ciphertext must be valid base64") from exc
    if len(nonce) != 12 or len(ciphertext) < 16:
        raise ValueError("AES-256-GCM requires a 12-byte nonce and authentication tag")
    return result


class Journal:
    """Thread-safe JSONL event ledger; content remains encrypted outside this module."""

    VERSION = 1
    WRITE_SCOPE = "reflection.write"
    READ_SCOPE = "reflection.read"
    EXPORT_SCOPE = "reflection.export"

    def __init__(self, path: str | os.PathLike[str], vault: KeyVault):
        self.path = Path(path)
        self.vault = vault
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._mutex = threading.RLock()
        if not self.path.exists():
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass
        self.verify()

    @contextmanager
    def _locked_file(self) -> Iterator[int]:
        """Cross-process advisory lock around the append/read critical section."""
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if os.name == "nt":
                import msvcrt
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"0")
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX)
            yield fd
        finally:
            try:
                if os.name == "nt":
                    import msvcrt
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def _events(self) -> list[dict[str, Any]]:
        with self._mutex, self._locked_file():
            return self._read_unlocked()

    def _read_unlocked(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        previous = "0" * 64
        try:
            raw_lines = self.path.read_bytes().splitlines()
        except OSError as exc:
            raise JournalIntegrityError("journal cannot be read") from exc
        for expected_seq, raw in enumerate(raw_lines, start=1):
            try:
                event = json.loads(raw)
                supplied_hash = event.pop("event_hash")
                if event.get("version") != self.VERSION or event.get("seq") != expected_seq:
                    raise ValueError("version or sequence mismatch")
                if event.get("prev_hash") != previous:
                    raise ValueError("previous hash mismatch")
                calculated = _digest(event)
                if not isinstance(supplied_hash, str) or supplied_hash != calculated:
                    raise ValueError("event hash mismatch")
                event["event_hash"] = supplied_hash
                events.append(event)
                previous = supplied_hash
            except Exception as exc:
                raise JournalIntegrityError(
                    f"journal integrity failure at event {expected_seq}"
                ) from exc
        return events

    def verify(self) -> dict[str, Any]:
        with self._mutex, self._locked_file():
            events = self._read_unlocked()
        return {
            "valid": True,
            "events": len(events),
            "head": events[-1]["event_hash"] if events else "0" * 64,
        }

    def _append(self, actor: str, action: str, data: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(actor, str) or not actor.strip() or len(actor) > 256:
            raise ValueError("actor must be a non-empty authenticated principal identifier")
        with self._mutex, self._locked_file():
            events = self._read_unlocked()
            if action == "reflection.recorded":
                grants = {
                    e["data"]["consent_id"]: e["data"] for e in events
                    if e["action"] == "consent.granted"
                }
                consent_id = data["consent_id"]
                consent = grants.get(consent_id)
                revoked = any(
                    e["action"] == "consent.revoked"
                    and e["data"]["consent_id"] == consent_id for e in events
                )
                if (
                    consent is None or revoked or actor != consent.get("owner")
                    or self.WRITE_SCOPE not in consent["scopes"]
                ):
                    raise ConsentError("active owner write consent is required")
                expiry = consent.get("expires_at")
                if expiry and datetime.fromisoformat(expiry.replace("Z", "+00:00")) <= datetime.now(timezone.utc):
                    raise ConsentError("consent has expired")
                key_id = data["envelope"]["key_id"]
                if any(
                    e["action"] == "reflection.recorded"
                    and e["data"]["envelope"]["key_id"] == key_id
                    for e in events
                ):
                    raise ValueError("each reflection must have a unique data-encryption key")
            if action == "consent.revoked":
                consent = next(
                    (e["data"] for e in events
                     if e["action"] == "consent.granted"
                     and e["data"]["consent_id"] == data["consent_id"]),
                    None,
                )
                if consent is None or actor != consent.get("owner") or any(
                    e["action"] == "consent.revoked"
                    and e["data"]["consent_id"] == data["consent_id"] for e in events
                ):
                    raise ConsentError("consent revocation is not authorized")
            if action == "retraction.requested":
                entry = next(
                    (e["data"] for e in events
                     if e["action"] == "reflection.recorded"
                     and e["data"]["entry_id"] == data["entry_id"]),
                    None,
                )
                consent = next(
                    (e["data"] for e in events
                     if e["action"] == "consent.granted" and entry
                     and e["data"]["consent_id"] == entry["consent_id"]),
                    None,
                )
                if entry is None or consent is None or actor != consent.get("owner"):
                    raise RetractionError("only the reflection subject may request retraction")
                if any(
                    e["action"] == "retraction.completed"
                    and e["data"]["entry_id"] == data["entry_id"] for e in events
                ):
                    raise RetractionError("reflection has already been retracted")
                pending_ids = {
                    e["data"]["request_id"] for e in events
                    if e["action"] == "retraction.requested"
                    and e["data"]["entry_id"] == data["entry_id"]
                }
                terminal_ids = {
                    e["data"]["request_id"] for e in events
                    if e["action"] in {"retraction.rejected", "retraction.completed"}
                }
                if pending_ids - terminal_ids:
                    raise RetractionError("a retraction request is already pending")
            if action in {"retraction.approved", "retraction.rejected"}:
                request_id = data["request_id"]
                request = next(
                    (e for e in events if e["action"] == "retraction.requested"
                     and e["data"]["request_id"] == request_id),
                    None,
                )
                if request is None or actor == request["actor"]:
                    raise RetractionError("independent review is required")
                prior = [e for e in events if e["data"].get("request_id") == request_id]
                if any(e["action"] in {"retraction.rejected", "retraction.completed"} for e in prior):
                    raise RetractionError("retraction request is already terminal")
                if action == "retraction.rejected" and any(
                    e["action"] == "retraction.approved" for e in prior
                ):
                    raise RetractionError("an approved retraction cannot be rejected")
                if action == "retraction.approved" and any(
                    e["action"] == "retraction.approved" for e in prior
                ):
                    raise RetractionError("retraction approval already recorded")
            if action == "retraction.completed":
                request_id = data["request_id"]
                prior = [e for e in events if e["data"].get("request_id") == request_id]
                if not any(e["action"] == "retraction.approved" for e in prior) or any(
                    e["action"] == "retraction.completed" for e in prior
                ):
                    raise RetractionError("completion requires one prior approval")
            previous = events[-1]["event_hash"] if events else "0" * 64
            body = {
                "version": self.VERSION,
                "seq": len(events) + 1,
                "event_id": str(uuid.uuid4()),
                "at": _utc_now(),
                "actor": actor,
                "action": action,
                "prev_hash": previous,
                "data": dict(data),
            }
            event = {**body, "event_hash": _digest(body)}
            encoded = _canonical(event) + b"\n"
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND)
            try:
                view = memoryview(encoded)
                while view:
                    written = os.write(fd, view)
                    view = view[written:]
                os.fsync(fd)
            finally:
                os.close(fd)
            return event

    def _state(self) -> tuple[dict[str, dict[str, Any]], set[str], dict[str, dict[str, Any]]]:
        consents: dict[str, dict[str, Any]] = {}
        revoked: set[str] = set()
        reflections: dict[str, dict[str, Any]] = {}
        for event in self._events():
            data = event["data"]
            if event["action"] == "consent.granted":
                consents[data["consent_id"]] = data
            elif event["action"] == "consent.revoked":
                revoked.add(data["consent_id"])
            elif event["action"] == "reflection.recorded":
                reflections[data["entry_id"]] = data
            elif event["action"] == "retraction.completed":
                reflections[data["entry_id"]]["retracted"] = True
        return consents, revoked, reflections

    def grant_consent(
        self, actor: str, *, scopes: set[str] | frozenset[str], purpose: str,
        expires_at: str | None = None,
    ) -> str:
        allowed = {self.WRITE_SCOPE, self.READ_SCOPE, self.EXPORT_SCOPE}
        if not scopes or not set(scopes) <= allowed:
            raise ConsentError("consent must explicitly name supported scopes")
        if not purpose.strip() or len(purpose) > 1000:
            raise ValueError("a bounded purpose statement is required")
        if expires_at:
            try:
                expiry = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError("expires_at must be an ISO-8601 timestamp") from exc
            if expiry.tzinfo is None or expiry <= datetime.now(timezone.utc):
                raise ValueError("consent expiry must be future-dated and timezone-aware")
        consent_id = str(uuid.uuid4())
        self._append(actor, "consent.granted", {
            "consent_id": consent_id, "owner": actor, "scopes": sorted(scopes),
            "purpose": purpose, "expires_at": expires_at,
        })
        return consent_id

    def revoke_consent(self, actor: str, consent_id: str, reason: str) -> None:
        consents, revoked, _ = self._state()
        consent = consents.get(consent_id)
        if consent is None or consent_id in revoked:
            raise ConsentError("unknown or already revoked consent")
        if actor != consent.get("owner"):
            raise ConsentError("only the consent owner may revoke consent")
        if not reason.strip():
            raise ValueError("revocation reason is required")
        self._append(actor, "consent.revoked", {
            "consent_id": consent_id, "reason": reason[:1000],
        })

    def _require_consent(self, consent_id: str, scope: str, actor: str | None = None) -> dict[str, Any]:
        consents, revoked, _ = self._state()
        consent = consents.get(consent_id)
        if consent is None or consent_id in revoked or scope not in consent["scopes"]:
            raise ConsentError(f"active consent for {scope} is required")
        if actor is not None and actor != consent.get("owner"):
            raise ConsentError("only the consent owner may access this reflection journal")
        expiry = consent.get("expires_at")
        if expiry and datetime.fromisoformat(expiry.replace("Z", "+00:00")) <= datetime.now(timezone.utc):
            raise ConsentError("consent has expired")
        return consent

    def record_reflection(
        self, actor: str, consent_id: str, envelope: Mapping[str, Any],
        *, labels: Mapping[str, str] | None = None,
    ) -> str:
        self._require_consent(consent_id, self.WRITE_SCOPE, actor)
        safe_envelope = _validate_envelope(envelope)
        # Unique-DEK enforcement is repeated atomically inside _append under file lock.
        safe_labels = dict(labels or {})
        if len(safe_labels) > 32 or any(
            not isinstance(k, str) or not isinstance(v, str) or len(k) > 64 or len(v) > 256
            for k, v in safe_labels.items()
        ):
            raise ValueError("labels must be a small mapping of short strings")
        entry_id = str(uuid.uuid4())
        self._append(actor, "reflection.recorded", {
            "entry_id": entry_id, "consent_id": consent_id,
            "envelope": safe_envelope, "labels": safe_labels,
        })
        return entry_id

    def list_reflections(self, actor: str, consent_id: str) -> list[dict[str, Any]]:
        self._require_consent(consent_id, self.READ_SCOPE, actor)
        _, _, reflections = self._state()
        output = []
        for entry_id, item in reflections.items():
            if item["consent_id"] != consent_id or item.get("retracted"):
                continue
            plaintext = self.vault.decrypt(item["envelope"]["key_id"], item["envelope"])
            output.append({
                "entry_id": entry_id, "labels": dict(item["labels"]),
                "reflection": plaintext.decode("utf-8"),
            })
        return output

    def request_retraction(self, actor: str, entry_id: str, reason: str) -> str:
        _, _, reflections = self._state()
        item = reflections.get(entry_id)
        if item is None or item.get("retracted"):
            raise RetractionError("reflection does not exist or is already retracted")
        consents, _, _ = self._state()
        if actor != consents[item["consent_id"]].get("owner"):
            raise RetractionError("only the reflection subject may request retraction")
        # Retraction remains available after consent withdrawal or expiry.
        if not reason.strip():
            raise ValueError("retraction reason is required")
        # Pending-request uniqueness is enforced atomically by _append.
        request_id = str(uuid.uuid4())
        self._append(actor, "retraction.requested", {
            "request_id": request_id, "entry_id": entry_id, "reason": reason[:1000],
        })
        return request_id

    def review_retraction(self, reviewer: str, request_id: str, *, decision: str) -> None:
        if decision not in {"approve", "reject"}:
            raise ValueError("decision must be approve or reject")
        events = self._events()
        requests = {
            e["data"]["request_id"]: e for e in events
            if e["action"] == "retraction.requested"
        }
        terminal = {
            e["data"]["request_id"] for e in events
            if e["action"] in {"retraction.rejected", "retraction.completed"}
        }
        already_approved = any(
            e["action"] == "retraction.approved" and e["data"]["request_id"] == request_id
            for e in events
        )
        request = requests.get(request_id)
        if request is None or request_id in terminal:
            raise RetractionError("unknown or already reviewed retraction request")
        requester = request["actor"]
        if reviewer == requester:
            raise RetractionError("requester cannot review their own retraction")
        entry_id = request["data"]["entry_id"]
        _, _, current_reflections = self._state()
        if current_reflections[entry_id].get("retracted"):
            raise RetractionError("reflection has already been retracted")
        if decision == "reject":
            if already_approved:
                raise RetractionError("an approved retraction cannot be rejected")
            self._append(reviewer, "retraction.rejected", {
                "request_id": request_id, "entry_id": entry_id,
            })
            return
        if not already_approved:
            self._append(reviewer, "retraction.approved", {
                "request_id": request_id, "entry_id": entry_id,
            })
        _, _, reflections = self._state()
        envelope = reflections[entry_id]["envelope"]
        receipt = self.vault.destroy_key(envelope["key_id"])
        if not isinstance(receipt, Mapping) or not receipt:
            raise RetractionError("key vault did not return a destruction receipt")
        self._append(reviewer, "retraction.completed", {
            "request_id": request_id, "entry_id": entry_id,
            "key_id": envelope["key_id"], "key_destruction_receipt": dict(receipt),
        })

    def export_metadata(self, actor: str, consent_id: str) -> list[dict[str, Any]]:
        self._require_consent(consent_id, self.EXPORT_SCOPE, actor)
        return [
            {k: v for k, v in event.items() if k != "data"}
            for event in self._read_unlocked()
            if event["action"].startswith(("reflection.", "retraction."))
        ]
