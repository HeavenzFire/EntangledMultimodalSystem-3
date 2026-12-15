"""Seegool Mail core, created by Zachary Dakota Hulse."""

from .contracts import ReviewState, ReviewVote, evaluate_consensus

__all__ = ["ReviewState", "ReviewVote", "evaluate_consensus"]
