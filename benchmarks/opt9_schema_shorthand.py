"""Reproducible size benchmark; byte counts are exact, token counts are estimates.

Run: python benchmarks/opt9_schema_shorthand.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from heavenzfire_prompt.schema_shorthand import canonical_json, encode_schema

SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "AgentTask",
    "description": "A structured task envelope passed between isolated workers.",
    "type": "object",
    "properties": {
        "task_id": {"type": "string", "description": "Stable identifier"},
        "worker_id": {"type": "string", "description": "Assigned worker"},
        "budget": {"type": "integer", "minimum": 0, "default": 8},
        "timeout_ms": {"type": "integer", "minimum": 1, "default": 30000},
        "status": {"type": "string", "enum": ["pending", "allow", "abstain", "deny"]},
        "payload": {"oneOf": [
            {"type": "object", "additionalProperties": True},
            {"type": "array", "items": {"type": "string"}},
        ]},
        "metadata": {"type": "object", "properties": {
            "source": {"type": "string"},
            "trace_id": {"type": "string"},
            "created_at": {"type": "string", "format": "date-time"},
        }, "required": ["source", "trace_id"]},
    },
    "required": ["task_id", "worker_id", "payload", "status"],
    "additionalProperties": False,
}


def lexical_token_estimate(text: str) -> int:
    """Stable tokenizer-independent proxy; not a model tokenizer measurement."""
    return len(re.findall(r"[A-Za-z0-9_]+|[^\w\s]", text, flags=re.UNICODE))


def main() -> None:
    baseline = canonical_json(SCHEMA)
    compact = encode_schema(SCHEMA)
    before = len(baseline.encode("utf-8"))
    after = len(compact.encode("utf-8"))
    before_lex = lexical_token_estimate(baseline)
    after_lex = lexical_token_estimate(compact)
    report = {
        "benchmark": "OPT-9 JSON Schema shorthand",
        "method": "same schema, canonical JSON vs reversible aliased-key envelope",
        "before_bytes": before,
        "after_bytes": after,
        "bytes_saved": before - after,
        "byte_reduction_percent": round((before - after) * 100 / before, 2),
        "before_lexical_token_estimate": before_lex,
        "after_lexical_token_estimate": after_lex,
        "lexical_estimate_change_percent": round((after_lex - before_lex) * 100 / before_lex, 2),
        "token_estimate_warning": "Lexical proxy only; no model tokenizer was run. Do not interpret as model-token savings.",
        "lossless_round_trip_required": True,
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
