"""Translation catalog validation and extraction helpers.

Run: python -m src.i18n.workflow --check
The source catalog is locales/en.json. Locale files must preserve source keys
and interpolation placeholders; extra keys are reported as stale.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from .runtime import _flatten, normalize_locale

PLACEHOLDER = re.compile(r"{([A-Za-z_][A-Za-z0-9_]*)}")


@dataclass(frozen=True)
class LocaleCoverage:
    locale: str
    translated: int
    total: int
    missing: tuple[str, ...]
    stale: tuple[str, ...]
    placeholder_mismatches: tuple[str, ...]

    @property
    def ratio(self) -> float:
        return 1.0 if self.total == 0 else self.translated / self.total

    @property
    def passed(self) -> bool:
        return not (self.missing or self.stale or self.placeholder_mismatches)


def _placeholders(value: Any) -> set[str]:
    if isinstance(value, str):
        return set(PLACEHOLDER.findall(value))
    if isinstance(value, dict):
        return (
            set().union(*(_placeholders(v) for v in value.values())) if value else set()
        )
    return set()


def inspect_catalogs(catalog_dir: str | Path | None = None) -> list[LocaleCoverage]:
    root = Path(catalog_dir) if catalog_dir else Path(__file__).with_name("locales")
    source_path = root / "en.json"
    source = _flatten(json.loads(source_path.read_text(encoding="utf-8")))
    reports: list[LocaleCoverage] = []
    for path in sorted(root.glob("*.json")):
        locale = normalize_locale(path.stem)
        target = _flatten(json.loads(path.read_text(encoding="utf-8")))
        missing = sorted(set(source) - set(target))
        stale = sorted(set(target) - set(source))
        mismatches = sorted(
            key
            for key in set(source) & set(target)
            if _placeholders(source[key]) != _placeholders(target[key])
        )
        reports.append(
            LocaleCoverage(
                locale=locale,
                translated=len(set(source) & set(target)) - len(mismatches),
                total=len(source),
                missing=tuple(missing),
                stale=tuple(stale),
                placeholder_mismatches=tuple(mismatches),
            )
        )
    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate i18n catalog coverage.")
    parser.add_argument(
        "--check", action="store_true", help="Exit non-zero on catalog defects."
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON."
    )
    parser.add_argument(
        "--catalog-dir", type=Path, help="Override locale catalog directory."
    )
    args = parser.parse_args(argv)
    reports = inspect_catalogs(args.catalog_dir)
    if args.json:
        print(
            json.dumps(
                [
                    {**asdict(report), "ratio": report.ratio, "passed": report.passed}
                    for report in reports
                ],
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        for report in reports:
            print(
                f"{report.locale}: {report.translated}/{report.total} "
                f"({report.ratio:.0%}) "
                f"{'PASS' if report.passed else 'FAIL'}"
            )
            for label, values in (
                ("missing", report.missing),
                ("stale", report.stale),
                ("placeholder mismatch", report.placeholder_mismatches),
            ):
                if values:
                    print(f"  {label}: {', '.join(values)}")
    return 1 if args.check and any(not report.passed for report in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
