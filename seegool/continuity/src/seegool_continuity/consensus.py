"""Fail-closed 15-worker ternary consensus — Zachary Dakota Hulse."""

from __future__ import annotations

from collections import Counter
from typing import Callable, Iterable, Sequence

from .models import ConsensusResult, Decision, WorkerVote

EXPECTED_WORKERS = tuple(f"W{i:02d}" for i in range(1, 16))
SignatureVerifier = Callable[[WorkerVote], bool]


def evaluate_consensus(
    votes: Iterable[WorkerVote],
    *,
    proposal_id: str,
    proposal_version: str,
    evidence_digest: str,
    signature_verifier: SignatureVerifier,
    expected_workers: Sequence[str] = EXPECTED_WORKERS,
) -> ConsensusResult:
    """Evaluate votes only after cryptographic signature verification.

    The verifier must validate the signature against the registered public key
    for the worker identity. A missing verifier, invalid signature, duplicate,
    unknown worker, or mismatched proposal/evidence cannot affirm consensus.
    """
    if signature_verifier is None:
        raise ValueError("a registered-key signature verifier is mandatory")
    expected = tuple(expected_workers)
    if len(set(expected)) != len(expected):
        raise ValueError("expected worker identities must be unique")

    accepted: dict[str, WorkerVote] = {}
    invalid_seen = False
    for vote in votes:
        if (
            vote.worker_id not in expected
            or vote.worker_id in accepted
            or vote.proposal_id != proposal_id
            or vote.proposal_version != proposal_version
            or vote.evidence_digest != evidence_digest
        ):
            invalid_seen = True
            continue
        try:
            valid_signature = bool(signature_verifier(vote))
        except Exception:
            valid_signature = False
        if not valid_signature:
            invalid_seen = True
            continue
        accepted[vote.worker_id] = vote

    counts = Counter(v.decision for v in accepted.values())
    missing = tuple(w for w in expected if w not in accepted)
    affirm = counts[Decision.AFFIRM]
    needs = counts[Decision.NEEDS_EVIDENCE]
    reject = counts[Decision.REJECT]

    if reject:
        decision, reason = Decision.REJECT, "at least one authenticated worker rejected the evidence set"
    elif missing or needs or invalid_seen:
        decision, reason = Decision.NEEDS_EVIDENCE, "consensus incomplete or invalid evidence/votes present"
    elif affirm == len(expected):
        decision, reason = Decision.AFFIRM, "all expected workers authenticated and affirmed the identical evidence set"
    else:
        decision, reason = Decision.NEEDS_EVIDENCE, "affirmative consensus not established"

    return ConsensusResult(decision, affirm, needs, reject, missing, reason)
