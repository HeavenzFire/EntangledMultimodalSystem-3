"""Adversarial tests for fail-closed rights inventory validation."""
import json
import tempfile
import unittest
from pathlib import Path

from rights.registry import create_case, validate_registry


class RightsRegistryTests(unittest.TestCase):
    def build_root(self, root):
        (root / "requirements.txt").write_text("requests>=2.0\n", encoding="utf-8")
        (root / "assets").mkdir()
        (root / "assets" / "logo.svg").write_text("<svg/>", encoding="utf-8")
        (root / "src" / "rights").mkdir(parents=True)
        manifest = {
            "schema_version": 1,
            "dependency_sources": ["requirements.txt"],
            "asset_roots": ["assets"],
            "asset_extensions": [".svg"],
            "dependencies": [{
                "id": "pypi:requests", "name": "requests", "ecosystem": "pypi",
                "review_status": "approved", "license_expression": "Apache-2.0",
                "source_url": "https://pypi.org/project/requests/",
                "evidence": "Upstream project metadata reviewed", "copyright": "No separate notice identified",
                "attribution": "No additional attribution required per reviewed license",
                "reviewed_by": "rights-reviewer", "reviewed_at": "2026-01-01"
            }],
            "assets": [{
                "id": "asset:logo", "path": "assets/logo.svg",
                "review_status": "approved", "license_expression": "MIT",
                "source_url": "https://example.invalid/logo.svg",
                "evidence": "Written grant retained in case file", "copyright": "Copyright owner notice retained",
                "attribution": "Attribution text included in asset metadata",
                "reviewed_by": "rights-reviewer", "reviewed_at": "2026-01-01"
            }]
        }
        (root / "src" / "rights" / "registry.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )

    def test_approved_complete_inventory_passes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.build_root(root)
            errors, counts = validate_registry(root, strict=True)
            self.assertEqual(errors, [])
            self.assertEqual(counts["dependencies_discovered"], 1)
            self.assertEqual(counts["assets_discovered"], 1)

    def test_pending_license_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.build_root(root)
            path = root / "src/rights/registry.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            data["dependencies"][0]["review_status"] = "pending"
            path.write_text(json.dumps(data), encoding="utf-8")
            errors, _ = validate_registry(root, strict=True)
            self.assertTrue(any("not approved" in item for item in errors))

    def test_unregistered_dependency_and_asset_are_detected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.build_root(root)
            with (root / "requirements.txt").open("a", encoding="utf-8") as handle:
                handle.write("urllib3>=2.0\n")
            (root / "assets" / "unlisted.svg").write_text("<svg/>", encoding="utf-8")
            errors, _ = validate_registry(root, strict=False)
            self.assertTrue(any("unregistered dependency" in item for item in errors))
            self.assertTrue(any("unregistered asset" in item for item in errors))

    def test_asset_hash_mismatch_is_detected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.build_root(root)
            path = root / "src/rights/registry.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            data["assets"][0]["sha256"] = "0" * 64
            path.write_text(json.dumps(data), encoding="utf-8")
            errors, _ = validate_registry(root, strict=False)
            self.assertTrue(any("SHA-256 mismatch" in item for item in errors))

    def test_takedown_intake_is_append_only_and_structured(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            case = create_case(root, "takedown", "logo.svg",
                               "https://example.invalid/logo.svg",
                               "No permission to use this artwork", "rights@example.invalid")
            payload = json.loads(case.read_text(encoding="utf-8"))
            self.assertEqual(payload["case_type"], "takedown")
            self.assertEqual(payload["status"], "received")
            self.assertEqual(payload["triage"]["decision"], "pending")
            with self.assertRaises(FileExistsError):
                create_case(root, "takedown", "logo.svg", "", "duplicate", "" ,
                            case.relative_to(root).as_posix())


if __name__ == "__main__":
    unittest.main()
