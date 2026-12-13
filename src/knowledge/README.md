# Agent 39 — Provenance-first Knowledge Graph

A dependency-free, local-first entity and relationship graph.

## Guarantees
- Entities have stable caller-supplied IDs, types, labels and aliases.
- Assertions are append-only and retain source, locator, evidence, method, confidence, polarity and optional validity windows.
- Alias collisions resolve to an explicit `ambiguous` result; the resolver never guesses.
- Contradictions are surfaced, not auto-corrected or deleted.
- JSON persistence uses an atomic replace and performs no network access.
- WSGI API binds to `127.0.0.1` by default and is read-only.

## Use

```python
from src.knowledge import Entity, KnowledgeGraph, Provenance

graph = KnowledgeGraph()
graph.add_entity(Entity("hf:earth", "Earth", "planet", ("Terra",)))
graph.add_entity(Entity("hf:system", "Solar System", "system"))
graph.assert_fact(
    "hf:earth", "member_of", "entity:hf:system",
    Provenance("Local astronomy notes", method="document", evidence="Entry 17"),
    confidence=0.98,
)
print(graph.resolve("Terra"))
print(graph.query("hf:earth", depth=1))
print(graph.contradictions())
graph.save("data/knowledge/graph.json")
```

## API

```python
from src.knowledge import KnowledgeGraph, serve
serve(KnowledgeGraph(), host="127.0.0.1", port=8765)
```

GET endpoints: `/health`, `/resolve?q=...`, `/search?q=...`,
`/query?entity=...&depth=1`, and `/contradictions?subject=...`.

The API deliberately exposes no unauthenticated mutation endpoint. Do not bind it to a public interface without adding authentication, authorization, rate limiting and transport security.

## Tests

```bash
python -m unittest discover -s tests -p "test_knowledge_graph.py" -v
```

No third-party dependencies are required. Tests include alias ambiguity, conflicting evidence,
polarity conflict, referential integrity, confidence validation, persistence round-trip,
graph traversal and WSGI health response.
