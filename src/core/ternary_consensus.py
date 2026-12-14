"""Dependency-free deterministic ternary vote aggregation.

Authored for OPT#26 by Zachary Dakota Hulse.
Votes are -1 (deny), 0 (abstain), or +1 (allow). A tie or an
insufficient number of decisive votes fails closed to 0.
"""
from typing import Iterable

DENY = -1
ABSTAIN = 0
ALLOW = 1


def ternary_consensus(votes: Iterable[int], min_decisive_votes: int = 8) -> int:
    """Return the strict-majority decision, or ABSTAIN when inconclusive.

    The iterable is consumed once. Invalid values and invalid quorum settings
    raise ValueError rather than being silently coerced.
    """
    if isinstance(min_decisive_votes, bool) or not isinstance(min_decisive_votes, int):
        raise ValueError("min_decisive_votes must be an integer")
    if min_decisive_votes < 1:
        raise ValueError("min_decisive_votes must be positive")

    allow = 0
    deny = 0
    for vote in votes:
        if isinstance(vote, bool) or not isinstance(vote, int) or vote not in (DENY, ABSTAIN, ALLOW):
            raise ValueError("each vote must be -1, 0, or +1")
        if vote == ALLOW:
            allow += 1
        elif vote == DENY:
            deny += 1

    decisive = allow + deny
    if decisive < min_decisive_votes or allow == deny:
        return ABSTAIN
    return ALLOW if allow > deny else DENY
