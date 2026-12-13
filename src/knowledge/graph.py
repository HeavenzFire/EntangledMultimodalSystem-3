"""Provenance-first, local-only knowledge graph.

Assertions are append-only: conflicting evidence is retained, never silently overwritten.
The module uses only the Python standard library.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable
from uuid import uuid4


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


@dataclass(frozen=True)
class Provenance:
    source: str
    locator: str = ""
    observed_at: str = field(default_factory=_now)
    method: str = "user"
    evidence: str = ""
    license: str = ""
    def __post_init__(self):
        if not self.source.strip():
            raise ValueError("provenance.source is required")
        if self.method not in {"user", "document", "api", "inference", "import", "measurement"}:
            raise ValueError("unsupported provenance method")


@dataclass(frozen=True)
class Entity:
    id: str
    label: str
    entity_type: str
    aliases: tuple[str, ...] = ()
    attributes: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_now)
    def __post_init__(self):
        if not self.id.strip() or not self.label.strip() or not self.entity_type.strip():
            raise ValueError("entity id, label and entity_type are required")


@dataclass(frozen=True)
class Assertion:
    id: str
    subject: str
    predicate: str
    object: Any
    provenance: Provenance
    confidence: float = 1.0
    polarity: bool = True
    valid_from: str | None = None
    valid_until: str | None = None
    created_at: str = field(default_factory=_now)
    def __post_init__(self):
        if not self.subject.strip() or not self.predicate.strip():
            raise ValueError("assertion subject and predicate are required")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if self.valid_from and self.valid_until and self.valid_from > self.valid_until:
            raise ValueError("valid_from must not be after valid_until")


@dataclass(frozen=True)
class Resolution:
    status: str
    query: str
    entity_id: str | None = None
    candidates: tuple[str, ...] = ()


class KnowledgeGraph:
    """In-memory graph with append-only assertions and optional JSON persistence."""

    FUNCTIONAL_PREDICATES = {
        "date_of_birth", "capital_of", "headquarters_of", "legal_name",
        "parent_of", "version_of", "located_in"
    }

    def __init__(self):
        self.entities: dict[str, Entity] = {}
        self.assertions: dict[str, Assertion] = {}
        self._aliases: dict[str, set[str]] = {}

    def add_entity(self, entity: Entity) -> Entity:
        if entity.id in self.entities and self.entities[entity.id] != entity:
            raise ValueError(f"entity id already exists with different content: {entity.id}")
        self.entities[entity.id] = entity
        for alias in {entity.label, *entity.aliases, entity.id}:
            key = _norm(alias)
            if key:
                self._aliases.setdefault(key, set()).add(entity.id)
        return entity

    def add_assertion(self, assertion: Assertion) -> Assertion:
        if assertion.subject not in self.entities:
            raise KeyError(f"unknown subject entity: {assertion.subject}")
        if isinstance(assertion.object, str) and assertion.predicate not in {"description", "note", "quote"}:
            # Entity references are explicit; literals should use a typed value or a descriptive predicate.
            if assertion.object.startswith("entity:") and assertion.object[7:] not in self.entities:
                raise KeyError(f"unknown object entity: {assertion.object[7:]}")
        if assertion.id in self.assertions and self.assertions[assertion.id] != assertion:
            raise ValueError(f"assertion id already exists: {assertion.id}")
        self.assertions[assertion.id] = assertion
        return assertion

    def assert_fact(self, subject: str, predicate: str, object: Any, provenance: Provenance,
                    confidence: float = 1.0, polarity: bool = True,
                    valid_from: str | None = None, valid_until: str | None = None) -> Assertion:
        assertion = Assertion(str(uuid4()), subject, predicate, object, provenance,
                              confidence, polarity, valid_from, valid_until)
        return self.add_assertion(assertion)

    def resolve(self, query: str) -> Resolution:
        key = _norm(query)
        candidates = tuple(sorted(self._aliases.get(key, ())))
        if len(candidates) == 1:
            return Resolution("resolved", query, candidates[0], candidates)
        if len(candidates) > 1:
            return Resolution("ambiguous", query, None, candidates)
        return Resolution("unresolved", query)

    def contradictions(self, subject: str | None = None) -> list[dict[str, Any]]:
        """Find explicit polarity conflicts and competing values for functional predicates."""
        rows = [a for a in self.assertions.values() if subject is None or a.subject == subject]
        groups: dict[tuple[str, str], list[Assertion]] = {}
        for row in rows:
            groups.setdefault((row.subject, row.predicate), []).append(row)
        found = []
        for (sid, predicate), claims in groups.items():
            for i, left in enumerate(claims):
                for right in claims[i + 1:]:
                    if left.object == right.object and left.polarity != right.polarity:
                        kind = "polarity_conflict"
                    elif predicate in self.FUNCTIONAL_PREDICATES and left.object != right.object:
                        kind = "competing_values"
                    else:
                        continue
                    # Claims with disjoint validity windows are not simultaneous contradictions.
                    if left.valid_until and right.valid_from and left.valid_until < right.valid_from:
                        continue
                    if right.valid_until and left.valid_from and right.valid_until < left.valid_from:
                        continue
                    found.append({
                        "kind": kind, "subject": sid, "predicate": predicate,
                        "left": left.id, "right": right.id,
                        "left_value": left.object, "right_value": right.object,
                        "left_polarity": left.polarity, "right_polarity": right.polarity,
                        "provenance": [asdict(left.provenance), asdict(right.provenance)]
                    })
        return found

    def query(self, entity_id: str, predicate: str | None = None,
              depth: int = 1, include_negative: bool = True) -> dict[str, Any]:
        if entity_id not in self.entities:
            raise KeyError(entity_id)
        if depth < 0 or depth > 8:
            raise ValueError("depth must be between 0 and 8")
        visited = {entity_id}
        frontier = {entity_id}
        edges = []
        for _ in range(depth + 1):
            next_frontier = set()
            for assertion in self.assertions.values():
                if assertion.subject not in frontier:
                    continue
                if predicate and assertion.predicate != predicate:
                    continue
                if not include_negative and not assertion.polarity:
                    continue
                edges.append(assertion)
                if isinstance(assertion.object, str) and assertion.object.startswith("entity:"):
                    target = assertion.object[7:]
                    if target in self.entities and target not in visited:
                        visited.add(target)
                        next_frontier.add(target)
            frontier = next_frontier
            if not frontier:
                break
        return {
            "root": entity_id,
            "entities": [asdict(self.entities[eid]) for eid in sorted(visited)],
            "assertions": [asdict(a) for a in edges],
            "contradictions": self.contradictions(entity_id)
        }

    def search(self, text: str, limit: int = 20) -> list[dict[str, Any]]:
        if limit < 1 or limit > 500:
            raise ValueError("limit must be between 1 and 500")
        needle = _norm(text)
        results = []
        for entity in self.entities.values():
            haystack = _norm(" ".join([entity.label, entity.entity_type, *entity.aliases]))
            if needle in haystack:
                results.append({"id": entity.id, "label": entity.label, "entity_type": entity.entity_type})
        return sorted(results, key=lambda row: (row["label"].casefold(), row["id"]))[:limit]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "entities": [asdict(e) for e in sorted(self.entities.values(), key=lambda x: x.id)],
            "assertions": [asdict(a) for a in sorted(self.assertions.values(), key=lambda x: x.id)]
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KnowledgeGraph":
        if data.get("schema_version") != 1:
            raise ValueError("unsupported knowledge graph schema_version")
        graph = cls()
        for raw in data.get("entities", []):
            raw["aliases"] = tuple(raw.get("aliases", ()))
            graph.add_entity(Entity(**raw))
        for raw in data.get("assertions", []):
            raw["provenance"] = Provenance(**raw["provenance"])
            graph.add_assertion(Assertion(**raw))
        return graph

    def save(self, path: str | Path) -> None:
        """Atomic local write; never contacts a network service."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, indent=2)
        fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        except Exception:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise

    @classmethod
    def load(cls, path: str | Path) -> "KnowledgeGraph":
        with Path(path).open("r", encoding="utf-8") as stream:
            return cls.from_dict(json.load(stream))
