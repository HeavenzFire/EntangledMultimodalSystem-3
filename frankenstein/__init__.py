"""Frankenstein: a modular, auditable multi-model orchestration layer."""

from .core import FrankensteinEngine, OpenAICompatibleAdapter, RunResult
from .ollama_node import (
    ModelNotInstalled,
    OllamaHealth,
    OllamaModel,
    OllamaNode,
    OllamaNodeConfig,
    OllamaReply,
)

__all__ = [
    "FrankensteinEngine",
    "OpenAICompatibleAdapter",
    "RunResult",
    "ModelNotInstalled",
    "OllamaHealth",
    "OllamaModel",
    "OllamaNode",
    "OllamaNodeConfig",
    "OllamaReply",
]
