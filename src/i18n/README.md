# Localization (Agent 44)

The localization runtime is request-scoped and does not mutate Python's process
locale. Set the selected locale at the request boundary and pass the resulting
`I18n` instance through the request/service context.

## Runtime

```python
from src.i18n import I18n

i18n = I18n("ar-EG")
title = i18n.gettext("common.app_name")
message = i18n.ngettext("items.count", 3)
number = i18n.format_number(12345.67)
date_label = i18n.format_date(date.today(), style="long")
html_attrs = i18n.html_attributes()  # {"lang": "ar", "dir": "rtl"}
```

Babel supplies CLDR plural categories, number/date formatting, and locale data.
Install it with `pip install Babel>=2.15`. Date/time-zone conversion accepts
IANA zone names and requires timezone-aware datetimes when conversion is requested.
The runtime deliberately rejects naive datetime conversion rather than silently
assuming a machine timezone.

## Translation workflow

- `locales/en.json` is the source catalog.
- Every locale uses nested JSON keys; nested objects are flattened to dotted keys.
- Plural entries use CLDR category keys (`zero`, `one`, `two`, `few`, `many`, `other`).
- Interpolation placeholders must match the source catalog exactly.
- Run `python -m src.i18n.workflow --check` before merging.
- Run `python -m src.i18n.workflow --check --json` for CI/report ingestion.
- A locale with missing/stale keys or placeholder drift fails the coverage check.

## RTL integration contract

Use `I18n.html_attributes()` for the root `<html>` element. Prefer CSS logical
properties (`margin-inline-start`, `padding-inline-end`, `inset-inline-start`,
`text-align: start`) over left/right-specific properties. Set `dir` per rendered
document or isolated content subtree; do not infer direction from translated text.
