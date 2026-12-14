"""Consent-gated, tamper-evident reflection journal."""

from .vault import LocalWrappedKeyVault

from .core import (
    ConsentError,
    Journal,
    JournalIntegrityError,
    KeyVault,
    RetractionError,
)

__all__ = [
    "ConsentError",
    "Journal",
    "LocalWrappedKeyVault",
    "JournalIntegrityError",
    "KeyVault",
    "RetractionError",
]
