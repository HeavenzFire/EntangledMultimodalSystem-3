"""Offline-first deterministic lexical search. Zachary Dakota Hulse — Seegool W01."""
from __future__ import annotations
from dataclasses import dataclass
import re
from typing import Iterable
_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)

@dataclass(frozen=True, slots=True)
class SearchQuery:
    raw: str
    terms: tuple[str, ...]
    phrase: str = ""

@dataclass(frozen=True, slots=True)
class SearchDocument:
    document_id: str
    title: str
    text: str
    source_uri: str
    source_kind: str = "unknown"
    retrieved_at: str | None = None

@dataclass(frozen=True, slots=True)
class SearchHit:
    document: SearchDocument
    score: float
    matched_terms: tuple[str, ...]

def tokenize(value: str) -> tuple[str, ...]:
    """Return case-folded Unicode word tokens."""
    return tuple(token.casefold() for token in _TOKEN_RE.findall(value))

def parse_query(raw: str) -> SearchQuery:
    """Parse a plain-text query locally; this function has no side effects."""
    terms = tokenize(raw)
    return SearchQuery(raw=raw, terms=terms, phrase=" ".join(terms))

def rank_documents(query: SearchQuery, documents: Iterable[SearchDocument]) -> list[SearchHit]:
    """Rank by deterministic term coverage and title weighting; not production relevance yet."""
    if not query.terms:
        return []
    terms = tuple(dict.fromkeys(query.terms))
    hits: list[SearchHit] = []
    for doc in documents:
        title = tokenize(doc.title)
        body = tokenize(doc.text)
        title_set, body_set = set(title), set(body)
        matched = tuple(t for t in terms if t in title_set or t in body_set)
        if not matched:
            continue
        title_count = sum(t in title_set for t in terms)
        body_count = sum(t in body_set for t in terms)
        score = len(matched) / len(terms) + 0.5 * title_count / len(terms) + 0.1 * body_count / len(terms)
        if query.phrase and query.phrase in " ".join(title):
            score += 0.25
        hits.append(SearchHit(doc, score, matched))
    return sorted(hits, key=lambda hit: (-hit.score, hit.document.document_id))