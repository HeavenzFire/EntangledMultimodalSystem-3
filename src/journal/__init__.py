"""Consent-gated, tamper-evident reflection journal."""

from .core import (
    ConsentError,
    Journal,
    JournalIntegrityError,
    KeyVault,
    RetractionError,
)

from .vault import LocalWrappedKeyVault

__all__ = [
    "ConsentError",
    "Journal",
    "LocalWrappedKeyVault",
    "JournalIntegrityError",
    "KeyVault",
    "RetractionError",
]
