"""Open-format state portability with validation before restoration."""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import re
import zipfile
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional

CURRENT_SCHEMA_VERSION = "1.0.0"
SCHEMA_ID = "https://heavenzfire.org/schemas/portability/state-export-1.0.0.json"
SUPPORTED_FORMATS = ("json", "jsonl", "zip")
MAX_IMPORT_BYTES = 64 * 1024 * 1024
MAX_ZIP_MEMBER_BYTES = 32 * 1024 * 1024
MAX_JSON_DEPTH = 128
_HEX_256 = re.compile(r"^[0-9a-f]{64}$")
_REQUIRED_MANIFEST_KEYS = {"schema_id", "schema_version", "exported_at", "producer"}


class PortabilityError(ValueError):
    """Malformed, unsupported, or integrity-invalid portability data."""


def _canonical_json(value: Any) -> bytes:
    try:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise PortabilityError("State must contain only finite JSON values.") from exc


def _check_json_tree(value: Any, depth: int = 0) -> None:
    if depth > MAX_JSON_DEPTH:
        raise PortabilityError("JSON nesting exceeds the maximum depth.")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise PortabilityError("Non-finite numbers are not valid portable JSON.")
        return
    if isinstance(value, list):
        for item in value:
            _check_json_tree(item, depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise PortabilityError("JSON object keys must be strings.")
            _check_json_tree(item, depth + 1)
        return
    raise PortabilityError("Unsupported value type: " + type(value).__name__)


def _reject_duplicate_keys(pairs: Any) -> Dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise PortabilityError("Duplicate JSON object key: " + key)
        result[key] = value
    return result


def _parse_json(raw: bytes) -> Any:
    if len(raw) > MAX_IMPORT_BYTES:
        raise PortabilityError("Import exceeds the maximum allowed size.")
    try:
        value = json.loads(
            raw.decode("utf-8-sig"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=lambda token: (_ for _ in ()).throw(
                PortabilityError("Invalid JSON numeric constant: " + token)
            ),
        )
    except PortabilityError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PortabilityError("Import is not valid UTF-8 JSON.") from exc
    _check_json_tree(value)
    return value


def _timestamp(value: Optional[str]) -> str:
    if value is None:
        parsed = datetime.now(timezone.utc)
    else:
        if not isinstance(value, str):
            raise PortabilityError("exported_at must be an RFC 3339 string.")
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise PortabilityError("exported_at must be an RFC 3339 timestamp.") from exc
        if parsed.tzinfo is None:
            raise PortabilityError("exported_at must include a timezone.")
    return parsed.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _manifest(
    producer: Optional[Mapping[str, str]], exported_at: Optional[str]
) -> Dict[str, Any]:
    producer_data = dict(producer or {"name": "HeavenzFire", "version": "unknown"})
    if set(producer_data) - {"name", "version"}:
        raise PortabilityError("producer accepts only name and version.")
    if any(not isinstance(v, str) or not v.strip() for v in producer_data.values()):
        raise PortabilityError("producer values must be non-empty strings.")
    producer_data.setdefault("name", "unknown")
    producer_data.setdefault("version", "unknown")
    return {
        "schema_id": SCHEMA_ID,
        "schema_version": CURRENT_SCHEMA_VERSION,
        "exported_at": _timestamp(exported_at),
        "producer": producer_data,
    }


def _integrity(state: Any) -> Dict[str, str]:
    digest = hashlib.sha256(_canonical_json(state)).hexdigest()
    return {"algorithm": "sha-256", "digest": digest}


def _envelope(
    state: Any, producer: Optional[Mapping[str, str]], exported_at: Optional[str]
) -> Dict[str, Any]:
    _check_json_tree(state)
    if not isinstance(state, dict):
        raise PortabilityError("Top-level application state must be a JSON object.")
    return {"manifest": _manifest(producer, exported_at), "state": state, "integrity": _integrity(state)}


def export_state(
    state: Mapping[str, Any],
    format: str = "json",
    producer: Optional[Mapping[str, str]] = None,
    exported_at: Optional[str] = None,
) -> bytes:
    """Serialize a JSON-compatible state snapshot as JSON, JSONL, or ZIP."""
    fmt = format.lower()
    if fmt not in SUPPORTED_FORMATS:
        raise PortabilityError("Unsupported format. Choose: " + ", ".join(SUPPORTED_FORMATS))
    if not isinstance(state, Mapping):
        raise PortabilityError("Top-level application state must be a mapping.")
    envelope = _envelope(dict(state), producer, exported_at)
    if fmt == "json":
        return _canonical_json(envelope) + b"\n"
    if fmt == "jsonl":
        records = (
            {"record": "manifest", "value": envelope["manifest"]},
            {"record": "state", "value": envelope["state"]},
            {"record": "integrity", "value": envelope["integrity"]},
        )
        return b"".join(_canonical_json(record) + b"\n" for record in records)
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, value in (
            ("manifest.json", envelope["manifest"]),
            ("state.json", envelope["state"]),
            ("integrity.json", envelope["integrity"]),
        ):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, _canonical_json(value))
    return output.getvalue()


def _validate_envelope(envelope: Any) -> Dict[str, Any]:
    if not isinstance(envelope, dict) or set(envelope) != {"manifest", "state", "integrity"}:
        raise PortabilityError("Export must contain exactly manifest, state, and integrity.")
    manifest = envelope["manifest"]
    if not isinstance(manifest, dict) or set(manifest) != _REQUIRED_MANIFEST_KEYS:
        raise PortabilityError("Manifest has missing or unknown fields.")
    if manifest["schema_id"] != SCHEMA_ID:
        raise PortabilityError("Unrecognized portability schema identifier.")
    if manifest["schema_version"] != CURRENT_SCHEMA_VERSION:
        raise PortabilityError("Unsupported schema version: " + str(manifest["schema_version"]))
    _timestamp(manifest["exported_at"])
    producer = manifest["producer"]
    if not isinstance(producer, dict) or not producer or set(producer) - {"name", "version"}:
        raise PortabilityError("Invalid producer metadata.")
    if any(not isinstance(v, str) or not v.strip() for v in producer.values()):
        raise PortabilityError("Producer metadata values must be non-empty strings.")
    state = envelope["state"]
    _check_json_tree(state)
    if not isinstance(state, dict):
        raise PortabilityError("Imported application state must be a JSON object.")
    integrity = envelope["integrity"]
    if not isinstance(integrity, dict) or set(integrity) != {"algorithm", "digest"}:
        raise PortabilityError("Invalid integrity record.")
    if integrity["algorithm"] != "sha-256" or not isinstance(integrity["digest"], str):
        raise PortabilityError("Unsupported integrity algorithm or digest.")
    if not _HEX_256.fullmatch(integrity["digest"]):
        raise PortabilityError("Integrity digest must be 64 lowercase hexadecimal characters.")
    if not hmac.compare_digest(integrity["digest"], _integrity(state)["digest"]):
        raise PortabilityError("State integrity check failed.")
    return {"manifest": manifest, "state": state, "integrity": integrity}


def _decode_jsonl(raw: bytes) -> Dict[str, Any]:
    if len(raw) > MAX_IMPORT_BYTES:
        raise PortabilityError("Import exceeds the maximum allowed size.")
    try:
        lines = [line for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    except UnicodeDecodeError as exc:
        raise PortabilityError("JSONL import must be UTF-8.") from exc
    if len(lines) != 3:
        raise PortabilityError("JSONL requires exactly three records.")
    envelope = {}
    for line, expected in zip(lines, ("manifest", "state", "integrity")):
        record = _parse_json(line.encode("utf-8"))
        if not isinstance(record, dict) or set(record) != {"record", "value"} or record["record"] != expected:
            raise PortabilityError("JSONL records must be ordered manifest, state, integrity.")
        envelope[expected] = record["value"]
    return envelope


def _decode_zip(raw: bytes) -> Dict[str, Any]:
    try:
        with zipfile.ZipFile(io.BytesIO(raw), "r") as archive:
            names = archive.namelist()
            expected = ["manifest.json", "state.json", "integrity.json"]
            if sorted(names) != sorted(expected) or len(names) != len(set(names)):
                raise PortabilityError("ZIP must contain exactly the three documented JSON files.")
            total = 0
            for info in archive.infolist():
                if info.is_dir() or info.file_size > MAX_ZIP_MEMBER_BYTES or info.flag_bits & 0x1:
                    raise PortabilityError("ZIP contains an invalid, encrypted, or oversized member.")
                total += info.file_size
            if total > MAX_IMPORT_BYTES:
                raise PortabilityError("Uncompressed ZIP exceeds the maximum allowed size.")
            return {
                "manifest": _parse_json(archive.read("manifest.json")),
                "state": _parse_json(archive.read("state.json")),
                "integrity": _parse_json(archive.read("integrity.json")),
            }
    except PortabilityError:
        raise
    except (zipfile.BadZipFile, KeyError, OSError, RuntimeError) as exc:
        raise PortabilityError("Import is not a valid supported ZIP archive.") from exc


def validate_export(data: Any, format: Optional[str] = None) -> Dict[str, Any]:
    """Validate without side effects and return a detached state snapshot."""
    if isinstance(data, str):
        raw = data.encode("utf-8")
    elif isinstance(data, (bytes, bytearray, memoryview)):
        raw = bytes(data)
    else:
        raise PortabilityError("Import data must be bytes or text.")
    if len(raw) > MAX_IMPORT_BYTES:
        raise PortabilityError("Import exceeds the maximum allowed size.")
    fmt = (format or "").lower()
    if not fmt:
        if raw.startswith(b"PK\x03\x04"):
            fmt = "zip"
        else:
            first_line = raw.lstrip().splitlines()[0] if raw.strip() else b""
            try:
                first_record = _parse_json(first_line)
            except PortabilityError:
                first_record = None
            fmt = "jsonl" if isinstance(first_record, dict) and "record" in first_record else "json"
    if fmt == "json":
        envelope = _parse_json(raw)
    elif fmt == "jsonl":
        envelope = _decode_jsonl(raw)
    elif fmt == "zip":
        envelope = _decode_zip(raw)
    else:
        raise PortabilityError("Unsupported format. Choose: " + ", ".join(SUPPORTED_FORMATS))
    validated = _validate_envelope(envelope)
    return json.loads(_canonical_json(validated["state"]).decode("utf-8"))


def import_state(data: Any, format: Optional[str] = None) -> Dict[str, Any]:
    """Validate an export and return state; persistence remains caller-controlled.

    Apply the returned snapshot only inside the application's atomic transaction.
    """
    return validate_export(data, format=format)
