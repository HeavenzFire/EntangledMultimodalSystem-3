"""Deterministic parallel verification for independently framed shards.

OPT#15 consumes complete shard payloads. OPT#14 remains responsible for
incremental JSONL parsing and per-record memory bounds; this module does not
split parser state or alter record framing.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from enum import IntEnum
from hashlib import sha256
from typing import Callable, Sequence, Tuple, Union


class Verdict(IntEnum):
    DENY = -1
    ABSTAIN = 0
    ALLOW = 1


Verifier = Callable[[bytes], Union[bool, Verdict]]


@dataclass(frozen=True)
class ShardResult:
    index: int
    byte_count: int
    sha256: str
    verdicts: Tuple[Verdict, ...]
    errors: Tuple[str, ...]
    consensus: Verdict


@dataclass(frozen=True)
class VerificationReport:
    shards: Tuple[ShardResult, ...]
    consensus: Verdict
    shard_count: int
    verifier_count: int
    total_bytes: int


def _normalize(value: Union[bool, Verdict]) -> Verdict:
    if isinstance(value, bool):
        return Verdict.ALLOW if value else Verdict.DENY
    if isinstance(value, Verdict):
        return value
    raise TypeError("verifier must return bool or Verdict")


def _consensus(verdicts: Sequence[Verdict]) -> Verdict:
    if not verdicts:
        return Verdict.ABSTAIN
    if Verdict.DENY in verdicts:
        return Verdict.DENY
    if Verdict.ABSTAIN in verdicts:
        return Verdict.ABSTAIN
    return Verdict.ALLOW


def verify_shards(
    shards: Sequence[bytes],
    verifiers: Sequence[Verifier],
    max_workers: int = 4,
) -> VerificationReport:
    """Cross-verify shards concurrently and return results in input order.

    A verifier exception is converted to ABSTAIN, never ALLOW. A DENY from
    any verifier dominates; otherwise any ABSTAIN prevents acceptance.
    Inputs are immutable byte snapshots before worker dispatch.
    """
    if not isinstance(max_workers, int) or isinstance(max_workers, bool):
        raise TypeError("max_workers must be an integer")
    if max_workers < 1:
        raise ValueError("max_workers must be positive")
    if not verifiers:
        raise ValueError("at least one verifier is required")

    payloads = []
    for index, shard in enumerate(shards):
        if not isinstance(shard, (bytes, bytearray, memoryview)):
            raise TypeError("shard {} must be bytes-like".format(index))
        payloads.append(bytes(shard))

    if not payloads:
        return VerificationReport((), Verdict.ABSTAIN, 0, len(verifiers), 0)

    outcomes = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_run_verifier, verifier, payload): (
                shard_index,
                verifier_index,
            )
            for shard_index, payload in enumerate(payloads)
            for verifier_index, verifier in enumerate(verifiers)
        }
        for future in as_completed(futures):
            shard_index, verifier_index = futures[future]
            outcomes[(shard_index, verifier_index)] = future.result()

    results = []
    for shard_index, payload in enumerate(payloads):
        verdicts = []
        errors = []
        for verifier_index in range(len(verifiers)):
            verdict, error = outcomes[(shard_index, verifier_index)]
            verdicts.append(verdict)
            if error is not None:
                errors.append("verifier {}: {}".format(verifier_index, error))
        results.append(
            ShardResult(
                index=shard_index,
                byte_count=len(payload),
                sha256=sha256(payload).hexdigest(),
                verdicts=tuple(verdicts),
                errors=tuple(errors),
                consensus=_consensus(verdicts),
            )
        )

    all_verdicts = [
        verdict for result in results for verdict in result.verdicts
    ]
    return VerificationReport(
        shards=tuple(results),
        consensus=_consensus(all_verdicts),
        shard_count=len(results),
        verifier_count=len(verifiers),
        total_bytes=sum(len(payload) for payload in payloads),
    )


def _run_verifier(
    verifier: Verifier, payload: bytes
) -> Tuple[Verdict, Union[str, None]]:
    try:
        return _normalize(verifier(payload)), None
    except Exception as exc:  # fail closed: an unavailable verifier is ABSTAIN
        return Verdict.ABSTAIN, "{}: {}".format(type(exc).__name__, str(exc))
