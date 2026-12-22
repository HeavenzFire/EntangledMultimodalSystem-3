from datetime import datetime, timezone
from decimal import Decimal

import pytest

from src.i18n import I18n, I18nError, get_locale_profile, normalize_locale
from src.i18n.workflow import inspect_catalogs


def test_locale_normalization_and_profile():
    assert normalize_locale("ar-eg") == "ar-EG"
    assert normalize_locale("zh_hant_tw") == "zh-Hant-TW"
    assert get_locale_profile("ar-EG").direction == "rtl"
    assert get_locale_profile("en-US").direction == "ltr"


def test_invalid_locale_is_rejected():
    with pytest.raises(I18nError):
        normalize_locale("en/../../etc")


def test_translation_nested_keys_and_fallback():
    translator = I18n("es-MX")
    assert translator.gettext("common.loading") == "Cargando…"
    assert translator.gettext("common.error") == "Se produjo un error inesperado."


def test_interpolation_is_explicit_and_safe():
    translator = I18n("en")
    assert translator.gettext("welcome", name="Ada") == "Welcome, Ada."
    with pytest.raises(I18nError, match="Missing interpolation"):
        translator.gettext("welcome")


def test_strict_mode_rejects_missing_keys():
    translator = I18n("en", strict=True)
    with pytest.raises(KeyError):
        translator.gettext("not.present")


def test_plural_categories_follow_cldr():
    assert I18n("en").ngettext("items.count", 1) == "1 item"
    assert I18n("en").ngettext("items.count", 3) == "3 items"
    assert I18n("ar").ngettext("items.count", 0) == "لا توجد عناصر"
    assert I18n("ar").ngettext("items.count", 2) == "عنصران"


def test_rtl_html_metadata_is_explicit():
    assert I18n("ar").html_attributes() == {"lang": "ar", "dir": "rtl"}


def test_babel_formats_numbers_and_dates():
    pytest.importorskip("babel")
    english = I18n("en-US")
    spanish = I18n("es-ES")
    assert english.format_number(Decimal("12345.67")) == "12,345.67"
    assert spanish.format_number(Decimal("12345.67")) == "12.345,67"
    instant = datetime(2026, 12, 13, 17, 30, tzinfo=timezone.utc)
    assert english.format_datetime(instant, timezone_name="UTC")


def test_timezone_conversion_requires_aware_datetime():
    with pytest.raises(I18nError, match="aware datetime"):
        I18n("en").format_datetime(datetime(2026, 1, 1), timezone_name="UTC")


def test_translation_coverage_and_placeholder_parity():
    reports = inspect_catalogs()
    assert {report.locale for report in reports} == {"en", "es", "ar"}
    assert all(report.passed for report in reports)
    assert all(report.ratio == 1.0 for report in reports)
