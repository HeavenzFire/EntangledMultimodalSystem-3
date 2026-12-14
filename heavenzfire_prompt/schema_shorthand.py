"""Lossless, deterministic JSON-Schema key shorthand.

Only well-known schema *keys* are shortened. Values, descriptions, examples,
and unknown extension keys are preserved verbatim. This is not natural-language
prompt summarization and never drops information.
"""
from __future__ import annotations

import json
from typing import Any

VERSION = 1

# Long JSON Schema keys -> compact wire aliases. Keep aliases unique.
ALIASES = {
    "$schema": "$s",
    "$id": "$id1",
    "$ref": "$ref1",
    "additionalProperties": "$ap",
    "description": "$d",
    "default": "$def",
    "definitions": "$defs",
    "deprecated": "$dep",
    "examples": "$ex",
    "format": "$f",
    "items": "$i",
    "maximum": "$max",
    "minimum": "$min",
    "multipleOf": "$mo",
    "oneOf": "$oo",
    "anyOf": "$ao",
    "allOf": "$al",
    "pattern": "$pt",
    "properties": "$p",
    "required": "$r",
    "title": "$ti",
    "type": "$t",
    "enum": "$e",
    "const": "$c",
}
REVERSE_ALIASES = {short: long for long, short in ALIASES.items()}
if len(REVERSE_ALIASES) != len(ALIASES):  # pragma: no cover - static invariant
    raise RuntimeError("Schema shorthand aliases must be unique")


class ShorthandError(ValueError):
    """Raised when shorthand data is malformed or ambiguous."""


def _rewrite(value: Any, mapping: dict[str, str]) -> Any:
    if isinstance(value, dict):
        rewritten: dict[str, Any] = {}
        for key, child in value.items():
            new_key = mapping.get(key, key)
            if new_key in rewritten:
                raise ShorthandError(f"Key collision after shorthand mapping: {new_key}")
            rewritten[new_key] = _rewrite(child, mapping)
        return rewritten
    if isinstance(value, list):
        return [_rewrite(item, mapping) for item in value]
    return value


def encode_schema(schema: dict[str, Any]) -> str:
    """Encode a schema as canonical compact JSON with reversible short keys."""
    if not isinstance(schema, dict):
        raise TypeError("schema must be a dictionary")
    payload = {"v": VERSION, "schema": _rewrite(schema, ALIASES)}
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def decode_schema(encoded: str) -> dict[str, Any]:
    """Decode a versioned shorthand document back to the original schema."""
    try:
        payload = json.loads(encoded)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ShorthandError("Invalid shorthand JSON") from exc
    if not isinstance(payload, dict) or payload.get("v") != VERSION:
        raise ShorthandError("Unsupported or missing shorthand version")
    if set(payload) != {"v", "schema"} or not isinstance(payload["schema"], dict):
        raise ShorthandError("Malformed shorthand envelope")
    return _rewrite(payload["schema"], REVERSE_ALIASES)


def canonical_json(value: Any) -> str:
    """Canonical baseline representation used for reproducible comparisons."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
