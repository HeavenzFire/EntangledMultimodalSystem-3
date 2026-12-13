from pathlib import Path
import tempfile
import unittest
from src.release.engine import ReleaseError, SemanticVersion, build_changelog, build_manifest, canonical_json, classify_bump, rollback_plan, verify_manifest

class SemVerTests(unittest.TestCase):
    def test_parse_bump(self):
        self.assertEqual(str(SemanticVersion.parse("v1.2.3-rc.1+build.7").bump("minor")),"1.3.0")
    def test_invalid(self):
        for v in ("01.2.3","1.02.3","1.2","1.2.3-01"):
            with self.subTest(v=v), self.assertRaises(ReleaseError): SemanticVersion.parse(v)
    def test_impact(self):
        self.assertEqual(classify_bump(["fix(core): guard null"]),"patch")
        self.assertEqual(classify_bump(["feat(api): add endpoint","fix: typo"]),"minor")
        self.assertEqual(classify_bump(["feat!: remove API"]),"major")
        self.assertEqual(classify_bump(["maintenance note"]),"none")

class ChangelogTests(unittest.TestCase):
    def test_all_commit_classes_preserved(self):
        text=build_changelog(["feat(api): add route","fix: parser","refactor!: protocol","misc note"],"2.0.0")
        for section in ("Breaking Changes","Features","Fixes","misc note"): self.assertIn(section,text)

class ManifestTests(unittest.TestCase):
    def test_deterministic_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/"a.bin").write_bytes(b"alpha"); (root/"b.bin").write_bytes(b"beta")
            a=build_manifest(root,[Path("b.bin"),Path("a.bin")],"1.0.0","a"*40,123)
            b=build_manifest(root,[Path("a.bin"),Path("b.bin")],"1.0.0","a"*40,123)
            self.assertEqual(canonical_json(a),canonical_json(b)); self.assertEqual(verify_manifest(root,a),[])
            (root/"a.bin").write_bytes(b"tampered")
            self.assertTrue(any("a.bin" in x for x in verify_manifest(root,a)))
    def test_rejects_escape_and_empty(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with self.assertRaises(ReleaseError): build_manifest(root,[Path("../escape")],"1.0.0","a"*40,1)
            with self.assertRaises(ReleaseError): build_manifest(root,[],"1.0.0","a"*40,1)

class RollbackTests(unittest.TestCase):
    def test_irreversible_migration_stops(self):
        self.assertIn("STOP",rollback_plan("v1","v2","irreversible"))

if __name__=="__main__": unittest.main()
