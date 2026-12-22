import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sophia_makehuman_pipeline import CC0, CC0_URL, MAKEHUMAN_LICENSE_URL, ProvenanceError, verify_manifest

class MakeHumanManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "mesh.obj").write_text("# synthetic fixture only\no test\n", encoding="utf-8")
        (self.root / "base.mesh").write_bytes(b"synthetic core asset fixture")
        self.manifest = {
            "schema_version": "1.0", "generator": "MakeHuman",
            "generator_version": "fixture-only",
            "source_assets": [{
                "asset_id": "base-mesh-fixture", "kind": "mesh", "path": "base.mesh",
                "license": CC0, "license_url": CC0_URL,
                "upstream_license_url": MAKEHUMAN_LICENSE_URL,
                "sha256": hashlib.sha256((self.root / "base.mesh").read_bytes()).hexdigest(),
            }],
            "output": {"path": "mesh.obj",
                       "sha256": hashlib.sha256((self.root / "mesh.obj").read_bytes()).hexdigest()},
        }
    def tearDown(self):
        self.temp.cleanup()
    def test_accepts_hashed_cc0_asset_and_mesh_export(self):
        result = verify_manifest(self.manifest, self.root)
        self.assertTrue(result["valid"])
        self.assertEqual(result["license"], "CC0-1.0")
        self.assertEqual(result["asset_count"], 1)
    def test_rejects_non_cc0_or_missing_license_evidence(self):
        self.manifest["source_assets"][0]["license"] = "AGPL-3.0"
        with self.assertRaises(ProvenanceError): verify_manifest(self.manifest, self.root)
        self.manifest["source_assets"][0]["license"] = CC0
        self.manifest["source_assets"][0]["upstream_license_url"] = "https://example.invalid"
        with self.assertRaises(ProvenanceError): verify_manifest(self.manifest, self.root)
    def test_rejects_hash_mismatch(self):
        self.manifest["source_assets"][0]["sha256"] = "0" * 64
        with self.assertRaises(ProvenanceError): verify_manifest(self.manifest, self.root)
    def test_rejects_parent_traversal(self):
        self.manifest["output"]["path"] = "../outside.obj"
        with self.assertRaises(ProvenanceError): verify_manifest(self.manifest, self.root)
    def test_rejects_duplicate_asset_ids_and_unknown_kinds(self):
        self.manifest["source_assets"].append(dict(self.manifest["source_assets"][0]))
        with self.assertRaises(ProvenanceError): verify_manifest(self.manifest, self.root)
        self.manifest["source_assets"] = [dict(self.manifest["source_assets"][0], asset_id="other", kind="executable")]
        with self.assertRaises(ProvenanceError): verify_manifest(self.manifest, self.root)
    def test_rejects_empty_asset_list_and_unknown_export_extension(self):
        self.manifest["source_assets"] = []
        with self.assertRaises(ProvenanceError): verify_manifest(self.manifest, self.root)
        self.manifest["source_assets"] = [{
            "asset_id": "base-mesh-fixture", "kind": "mesh", "path": "base.mesh",
            "license": CC0, "license_url": CC0_URL,
            "upstream_license_url": MAKEHUMAN_LICENSE_URL,
            "sha256": hashlib.sha256((self.root / "base.mesh").read_bytes()).hexdigest(),
        }]
        (self.root / "model.exe").write_bytes(b"not a mesh")
        self.manifest["output"] = {"path": "model.exe", "sha256": hashlib.sha256((self.root / "model.exe").read_bytes()).hexdigest()}
        with self.assertRaises(ProvenanceError): verify_manifest(self.manifest, self.root)

if __name__ == "__main__":
    unittest.main()
