"""Deterministic, loss-aware conversation checkpoint primitives."""
from __future__ import annotations
import hashlib
import json
import math
import hmac
from typing import Callable, Dict, Iterable, List, Mapping, Sequence

def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

def estimate_tokens(text: str) -> int:
    """Rough ceil(chars/4) estimate; not a model tokenizer measurement."""
    return math.ceil(len(text) / 4)

def build_checkpoint(messages: Sequence[Mapping[str, str]], *, summary: str,
                     pinned_facts: Iterable[str] = (), recent_count: int = 8,
                     max_tokens: int = 4096,
                     token_counter: Callable[[str], int] | None = None) -> Dict[str, object]:
    """Build stable checkpoint; fail closed rather than silently truncate."""
    if not isinstance(summary, str):
        raise TypeError("summary must be a string")
    if recent_count < 0 or max_tokens <= 0:
        raise ValueError("recent_count must be non-negative and max_tokens positive")
    normalized: List[Dict[str, str]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise TypeError("each message must be a mapping")
        role, content = message.get("role"), message.get("content")
        if not isinstance(role, str) or not role or not isinstance(content, str):
            raise ValueError("each message requires a non-empty role and string content")
        normalized.append({"role": role, "content": content, "source_index": str(index)})
    facts = list(pinned_facts)
    if any(not isinstance(fact, str) or not fact for fact in facts):
        raise ValueError("pinned facts must be non-empty strings")
    retained: List[Dict[str, str]] = []
    if summary:
        retained.append({"role": "system", "content": "CHECKPOINT SUMMARY\n" + summary})
    if facts:
        retained.append({"role": "system", "content": "PINNED FACTS\n" + "\n".join("- " + f for f in facts)})
    retained.extend(normalized[-recent_count:] if recent_count else [])
    payload: Dict[str, object] = {
        "schema_version": 1, "messages": retained,
        "source_message_count": len(normalized),
        "retained_recent_count": min(recent_count, len(normalized)),
        "pinned_fact_count": len(facts),
        "token_count_kind": "exact" if token_counter else "estimate_chars_div_4",
    }
    serialized = _canonical_json(payload)
    count = token_counter(serialized) if token_counter else estimate_tokens(serialized)
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("token_counter must return a non-negative integer")
    if count > max_tokens:
        raise ValueError("checkpoint exceeds max_tokens; no source content was truncated")
    payload["token_count"] = count
    payload["max_tokens"] = max_tokens
    payload["sha256"] = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    return payload

def verify_checkpoint(checkpoint: Mapping[str, object]) -> bool:
    """Return false for malformed or modified checkpoints."""
    try:
        supplied = checkpoint["sha256"]
        if not isinstance(supplied, str):
            return False
        unsigned = {k: v for k, v in checkpoint.items() if k != "sha256"}
        expected = hashlib.sha256(_canonical_json(unsigned).encode("utf-8")).hexdigest()
        return hmac.compare_digest(supplied, expected)
    except (KeyError, TypeError, ValueError):
        return False
