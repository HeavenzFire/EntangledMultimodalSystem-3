"""Frankenstein: a modular, auditable multi-model orchestration layer."""

from .core import FrankensteinEngine, OpenAICompatibleAdapter, RunResult

__all__ = ["FrankensteinEngine", "OpenAICompatibleAdapter", "RunResult"]
