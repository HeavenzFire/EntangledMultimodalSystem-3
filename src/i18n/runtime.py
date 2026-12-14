"""Deterministic, request-scoped internationalization runtime.

Babel is used for CLDR plural rules and locale formatting. No process-global
locale mutation is performed; each I18n instance owns an explicit locale.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping

try:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
except ImportError:  # Python 3.8 support
    from backports.zoneinfo import ZoneInfo, ZoneInfoNotFoundError

try:
    from babel import Locale
    from babel.dates import format_date as babel_format_date
    from babel.dates import format_datetime as babel_format_datetime
    from babel.dates import format_time as babel_format_time
    from babel.numbers import format_decimal, format_percent
except ImportError as exc:  # pragma: no cover - exercised in minimal installs
    Locale = None
    _BABEL_IMPORT_ERROR = exc
else:
    _BABEL_IMPORT_ERROR = None

DEFAULT_LOCALE = "en"
SUPPORTED_LOCALES = ("en", "es", "ar")
RTL_LANGUAGES = frozenset({"ar", "fa", "he", "ur", "ps", "dv", "ku", "yi"})
_LOCALE_RE = re.compile(r"^[A-Za-z]{2,3}(?:[-_][A-Za-z0-9]{2,8})*$")
_PLACEHOLDER_RE = re.compile(r"{([A-Za-z_][A-Za-z0-9_]*)}")


class I18nError(ValueError):
    """Raised for invalid locale, catalog, or formatting configuration."""


@dataclass(frozen=True)
class LocaleProfile:
    tag: str
    language: str
    territory: str | None
    script: str | None
    direction: str
    text_direction: str
    number_system: str


def normalize_locale(locale: str | None, *, default: str = DEFAULT_LOCALE) -> str:
    """Normalize a BCP-47-like locale tag without consulting machine settings."""
    candidate = (
        default if locale is None or not str(locale).strip() else str(locale).strip()
    )
    if not _LOCALE_RE.fullmatch(candidate):
        raise I18nError(f"Invalid locale tag: {candidate!r}")
    parts = candidate.replace("_", "-").split("-")
    normalized = [parts[0].lower()]
    for part in parts[1:]:
        if len(part) == 4 and part.isalpha():
            normalized.append(part.title())
        elif (len(part) == 2 and part.isalpha()) or (len(part) == 3 and part.isdigit()):
            normalized.append(part.upper())
        else:
            normalized.append(part.lower())
    return "-".join(normalized)


def get_locale_profile(locale: str) -> LocaleProfile:
    tag = normalize_locale(locale)
    parts = tag.split("-")
    language = parts[0]
    script = next((p for p in parts[1:] if len(p) == 4 and p.isalpha()), None)
    territory = next(
        (
            p
            for p in parts[1:]
            if (len(p) == 2 and p.isalpha()) or (len(p) == 3 and p.isdigit())
        ),
        None,
    )
    direction = "rtl" if language in RTL_LANGUAGES else "ltr"
    return LocaleProfile(
        tag=tag,
        language=language,
        territory=territory,
        script=script,
        direction=direction,
        text_direction=direction,
        number_system="arab" if language == "ar" else "latn",
    )


def _flatten(value: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise I18nError("Catalog keys must be non-empty strings")
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(item, dict) and not ({"one", "other"} & set(item)):
            result.update(_flatten(item, path))
        elif isinstance(item, (str, dict)):
            result[path] = item
        else:
            raise I18nError(f"Unsupported catalog value at {path!r}")
    return result


class I18n:
    """Immutable-in-practice translator configured for one explicit locale."""

    def __init__(
        self,
        locale: str = DEFAULT_LOCALE,
        *,
        catalog_dir: str | Path | None = None,
        fallback_locale: str = DEFAULT_LOCALE,
        catalogs: Mapping[str, Mapping[str, Any]] | None = None,
        strict: bool = False,
    ) -> None:
        self.locale = normalize_locale(locale)
        self.profile = get_locale_profile(self.locale)
        self.fallback_locale = normalize_locale(fallback_locale)
        self.strict = strict
        self._catalogs: dict[str, dict[str, Any]] = {}
        if catalogs is not None:
            for tag, catalog in catalogs.items():
                self._catalogs[normalize_locale(tag)] = _flatten(catalog)
        else:
            root = (
                Path(catalog_dir)
                if catalog_dir
                else Path(__file__).with_name("locales")
            )
            for path in sorted(root.glob("*.json")):
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise I18nError(f"Cannot load catalog {path}: {exc}") from exc
                if not isinstance(raw, dict):
                    raise I18nError(f"Catalog root must be an object: {path}")
                self._catalogs[normalize_locale(path.stem)] = _flatten(raw)
        if self.fallback_locale not in self._catalogs:
            raise I18nError(f"Fallback catalog {self.fallback_locale!r} is missing")
        if self.locale not in self._catalogs:
            # Language-only fallback allows es-MX to use es, then default.
            language = self.profile.language
            if language in self._catalogs:
                self.locale = language
                self.profile = get_locale_profile(language)

    def _message(self, key: str) -> Any:
        for tag in (self.locale, self.profile.language, self.fallback_locale):
            catalog = self._catalogs.get(tag, {})
            if key in catalog:
                return catalog[key]
        if self.strict:
            raise KeyError(f"Missing translation key: {key}")
        return key

    @staticmethod
    def _interpolate(message: str, values: Mapping[str, Any]) -> str:
        expected = set(_PLACEHOLDER_RE.findall(message))
        supplied = set(values)
        missing = expected - supplied
        if missing:
            raise I18nError(
                f"Missing interpolation values: {', '.join(sorted(missing))}"
            )
        return _PLACEHOLDER_RE.sub(lambda match: str(values[match.group(1)]), message)

    def gettext(self, key: str, **values: Any) -> str:
        message = self._message(key)
        if isinstance(message, dict):
            message = message.get("other") or next(iter(message.values()))
        if not isinstance(message, str):
            raise I18nError(f"Translation {key!r} is not a string")
        return self._interpolate(message, values)

    def ngettext(self, key: str, count: int | float, **values: Any) -> str:
        message = self._message(key)
        if not isinstance(message, dict):
            return self._interpolate(str(message), {"count": count, **values})
        category = "other"
        if Locale is not None:
            try:
                category = str(
                    Locale.parse(self.locale.replace("-", "_")).plural_form(count)
                )
            except (ValueError, TypeError):
                category = "other"
        template = message.get(category, message.get("other"))
        if template is None:
            raise I18nError(f"Plural message {key!r} requires an 'other' form")
        return self._interpolate(template, {"count": count, **values})

    def _require_babel(self) -> None:
        if Locale is None:
            raise I18nError(
                "Babel is required for CLDR number/date formatting; install Babel>=2.15"
            ) from _BABEL_IMPORT_ERROR

    def format_number(
        self, value: int | float | Decimal, *, pattern: str | None = None
    ) -> str:
        self._require_babel()
        return format_decimal(
            value,
            format=pattern,
            locale=self.locale,
            decimal_quantization=False,
            numbering_system="default",
        )

    def format_percent(
        self, value: int | float | Decimal, *, pattern: str | None = None
    ) -> str:
        self._require_babel()
        return format_percent(
            value,
            format=pattern,
            locale=self.locale,
            decimal_quantization=False,
            numbering_system="default",
        )

    def format_date(self, value: date | datetime, *, style: str = "medium") -> str:
        self._require_babel()
        if style not in {"short", "medium", "long", "full"}:
            raise I18nError(f"Unsupported date style: {style}")
        if isinstance(value, datetime):
            return babel_format_datetime(value, format=style, locale=self.locale)
        return babel_format_date(value, format=style, locale=self.locale)

    def format_time(
        self,
        value: time | datetime,
        *,
        style: str = "medium",
        timezone_name: str | None = None,
    ) -> str:
        self._require_babel()
        if style not in {"short", "medium", "long", "full"}:
            raise I18nError(f"Unsupported time style: {style}")
        if isinstance(value, datetime) and timezone_name:
            try:
                target_zone = ZoneInfo(timezone_name)
            except ZoneInfoNotFoundError as exc:
                raise I18nError(f"Unknown timezone: {timezone_name}") from exc
            if value.tzinfo is None:
                raise I18nError("Timezone conversion requires an aware datetime")
            value = value.astimezone(target_zone)
        return babel_format_time(value, format=style, locale=self.locale)

    def format_datetime(
        self,
        value: datetime,
        *,
        date_style: str = "medium",
        time_style: str = "short",
        timezone_name: str | None = None,
    ) -> str:
        self._require_babel()
        if timezone_name:
            if value.tzinfo is None:
                raise I18nError("Timezone conversion requires an aware datetime")
            try:
                value = value.astimezone(ZoneInfo(timezone_name))
            except ZoneInfoNotFoundError as exc:
                raise I18nError(f"Unknown timezone: {timezone_name}") from exc
        return babel_format_datetime(
            value, format=f"{date_style} {time_style}", locale=self.locale
        )

    def html_attributes(self) -> dict[str, str]:
        """Attributes suitable for the root HTML element."""
        return {"lang": self.locale, "dir": self.profile.direction}

    def css_direction(self) -> str:
        """Return the logical direction token for CSS/layout adapters."""
        return self.profile.direction
