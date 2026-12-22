"""Bounded, dependency-free batch dispatch primitives."""

from .batch import BatchItemResult, BatchReport, dispatch_batched

__all__ = ["BatchItemResult", "BatchReport", "dispatch_batched"]
