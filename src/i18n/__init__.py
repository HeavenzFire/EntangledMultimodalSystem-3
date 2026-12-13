"""Locale-aware localization primitives for the Entangled Multimodal System."""
from .runtime import (
    DEFAULT_LOCALE,
    SUPPORTED_LOCALES,
    I18n,
    I18nError,
    LocaleProfile,
    get_locale_profile,
    normalize_locale,
)

__all__ = [
    "DEFAULT_LOCALE", "SUPPORTED_LOCALES", "I18n", "I18nError",
    "LocaleProfile", "get_locale_profile", "normalize_locale",
]
