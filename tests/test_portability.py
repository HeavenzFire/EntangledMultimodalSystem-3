"""Independent portability contract tests."""
import hashlib
import io
import json
import zipfile

import pytest

from src.portability import PortabilityError, export_state, import_state, validate_export

FIXED_TIME = "2026-12-13T12:00:00Z"
STATE = {
    "identity": {"id": "node-α", "labels": ["primary", "backup"], "enabled": True},
    "runtime": {"workers": 72, "ratio": 0.125, "nullable": None},
    "opaque_extension": {"vendor": "third-party", "payload": [1, {"x": "y"}]},
}


@pytest.mark.parametrize("fmt", ["json", "jsonl", "zip"])
def test_round_trip_nested_unicode_and_unknown_fields(fmt):
    encoded = export_state(STATE, format=fmt, exported_at=FIXED_TIME)
    assert import_state(encoded, format=fmt) == STATE


@pytest.mark.parametrize("fmt", ["json", "jsonl", "zip"])
def test_deterministic_export_for_fixed_metadata(fmt):
    args = {"format": fmt, "exported_at": FIXED_TIME}
    assert export_state(STATE, **args) == export_state(STATE, **args)


def test_digest_matches_canonical_state_bytes():
    envelope = json.loads(export_state(STATE, exported_at=FIXED_TIME))
    canonical = json.dumps(STATE, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    assert envelope["integrity"]["digest"] == hashlib.sha256(canonical).hexdigest()


def test_import_returns_detached_snapshot_without_mutating_source():
    result = import_state(export_state(STATE, exported_at=FIXED_TIME))
    result["identity"]["id"] = "mutated"
    assert STATE["identity"]["id"] == "node-α"


def test_tampered_state_is_rejected():
    envelope = json.loads(export_state(STATE, exported_at=FIXED_TIME))
    envelope["state"]["runtime"]["workers"] = 999
    with pytest.raises(PortabilityError, match="integrity"):
        validate_export(json.dumps(envelope), format="json")


def test_unsupported_schema_version_is_rejected():
    envelope = json.loads(export_state(STATE, exported_at=FIXED_TIME))
    envelope["manifest"]["schema_version"] = "2.0.0"
    with pytest.raises(PortabilityError, match="Unsupported schema version"):
        validate_export(json.dumps(envelope), format="json")


def test_unknown_manifest_fields_are_rejected():
    envelope = json.loads(export_state(STATE, exported_at=FIXED_TIME))
    envelope["manifest"]["extension"] = True
    with pytest.raises(PortabilityError, match="Manifest"):
        validate_export(json.dumps(envelope), format="json")


def test_duplicate_json_keys_are_rejected():
    raw = b'{"manifest":{},"manifest":{},"state":{},"integrity":{}}'
    with pytest.raises(PortabilityError, match="Duplicate"):
        validate_export(raw, format="json")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), object()])
def test_nonportable_values_are_rejected(bad):
    with pytest.raises(PortabilityError):
        export_state({"bad": bad}, exported_at=FIXED_TIME)


def test_top_level_state_must_be_object():
    with pytest.raises(PortabilityError, match="JSON object"):
        export_state(["not", "an", "object"], exported_at=FIXED_TIME)


def test_timestamp_must_include_timezone():
    with pytest.raises(PortabilityError, match="timezone"):
        export_state(STATE, exported_at="2026-12-13T12:00:00")


def test_jsonl_requires_ordered_three_records():
    raw = export_state(STATE, format="jsonl", exported_at=FIXED_TIME)
    lines = raw.splitlines()
    with pytest.raises(PortabilityError, match="ordered"):
        validate_export(b"\n".join([lines[1], lines[0], lines[2]]), format="jsonl")
    with pytest.raises(PortabilityError, match="exactly three"):
        validate_export(raw + lines[2] + b"\n", format="jsonl")


def test_zip_member_allowlist_blocks_path_traversal():
    source = zipfile.ZipFile(io.BytesIO(export_state(STATE, format="zip", exported_at=FIXED_TIME)))
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as target:
        for name in source.namelist():
            target.writestr(name, source.read(name))
        target.writestr("../escape.txt", b"blocked")
    with pytest.raises(PortabilityError, match="exactly"):
        validate_export(output.getvalue(), format="zip")


def test_corrupt_zip_is_rejected():
    with pytest.raises(PortabilityError, match="ZIP"):
        validate_export(b"PK-not-a-zip", format="zip")


def test_import_size_limit_is_enforced(monkeypatch):
    import src.portability.formats as formats
    monkeypatch.setattr(formats, "MAX_IMPORT_BYTES", 16)
    with pytest.raises(PortabilityError, match="maximum"):
        validate_export(b" " * 17, format="json")


def test_unsupported_format_is_rejected():
    with pytest.raises(PortabilityError, match="Unsupported format"):
        export_state(STATE, format="pickle", exported_at=FIXED_TIME)


def test_invalid_digest_shape_is_rejected():
    envelope = json.loads(export_state(STATE, exported_at=FIXED_TIME))
    envelope["integrity"]["digest"] = "ABC"
    with pytest.raises(PortabilityError, match="64 lowercase"):
        validate_export(json.dumps(envelope), format="json")


def test_auto_detection_supports_all_formats():
    for fmt in ("json", "jsonl", "zip"):
        assert validate_export(export_state(STATE, format=fmt, exported_at=FIXED_TIME)) == STATE
