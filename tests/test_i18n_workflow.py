import json

from src.i18n.workflow import inspect_catalogs


def test_coverage_detects_missing_stale_and_placeholder_drift(tmp_path):
    (tmp_path / "en.json").write_text(
        json.dumps({"greeting": "Hello {name}", "unused": "Source"}),
        encoding="utf-8",
    )
    (tmp_path / "fr.json").write_text(
        json.dumps({"greeting": "Bonjour {person}", "stale": "Ancien"}),
        encoding="utf-8",
    )
    report = next(item for item in inspect_catalogs(tmp_path) if item.locale == "fr")
    assert report.missing == ("unused",)
    assert report.stale == ("stale",)
    assert report.placeholder_mismatches == ("greeting",)
    assert not report.passed
