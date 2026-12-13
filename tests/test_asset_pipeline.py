import hashlib, json, tempfile, unittest
from pathlib import Path
from src.assets.pipeline import AssetError, ingest_asset, validate_gltf

class AssetPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name); self.file=self.root/"x.gltf"
    def tearDown(self): self.tmp.cleanup()
    def write(self,obj): self.file.write_text(json.dumps(obj),encoding="utf-8")
    def test_valid_minimal(self):
        self.write({"asset":{"version":"2.0"},"scenes":[{"nodes":[0]}],"nodes":[{}]})
        self.assertTrue(validate_gltf(self.file)["valid"])
    def test_reject_version(self):
        self.write({"asset":{"version":"1.0"}})
        with self.assertRaises(AssetError): validate_gltf(self.file)
    def test_reject_node_mesh_index(self):
        self.write({"asset":{"version":"2.0"},"nodes":[{"mesh":9}],"meshes":[]})
        with self.assertRaisesRegex(AssetError,"out of range"): validate_gltf(self.file)
    def test_reject_buffer_view_overrun(self):
        self.write({"asset":{"version":"2.0"},"buffers":[{"byteLength":4,"uri":"data:application/octet-stream;base64,AAAAAA=="}],"bufferViews":[{"buffer":0,"byteOffset":2,"byteLength":4}]})
        with self.assertRaisesRegex(AssetError,"byte range"): validate_gltf(self.file)
    def test_reject_path_traversal(self):
        self.write({"asset":{"version":"2.0"},"buffers":[{"byteLength":1,"uri":"../escape.bin"}]})
        with self.assertRaises(AssetError): validate_gltf(self.file)
    def test_reject_missing_buffer(self):
        self.write({"asset":{"version":"2.0"},"buffers":[{"byteLength":1,"uri":"missing.bin"}]})
        with self.assertRaises(AssetError): validate_gltf(self.file)
    def test_reject_bad_glb(self):
        p=self.root/"bad.glb"; p.write_bytes(b"bad")
        with self.assertRaises(AssetError): validate_gltf(p)
    def test_cas_and_license_manifest(self):
        self.write({"asset":{"version":"2.0"}}); store=self.root/"store"
        rec=ingest_asset(self.file,store,license="CC0-1.0",creator="Studio",allow_licenses=("CC0-1.0",),created_at_utc="2026-01-01T00:00:00Z")
        blob=store/"sha256"/rec.sha256[:2]/rec.sha256
        self.assertEqual(hashlib.sha256(blob.read_bytes()).hexdigest(),rec.sha256)
        self.assertEqual(json.loads((store/"provenance"/(rec.sha256+".json")).read_text())["license"],"CC0-1.0")
    def test_reject_unknown_license_and_conflicting_provenance(self):
        self.write({"asset":{"version":"2.0"}})
        with self.assertRaises(AssetError): ingest_asset(self.file,self.root/"s",license="UNKNOWN",creator="x")
        store=self.root/"s"; ingest_asset(self.file,store,license="CC0-1.0",creator="a")
        with self.assertRaisesRegex(AssetError,"conflicting"): ingest_asset(self.file,store,license="MIT",creator="b")

if __name__=="__main__": unittest.main()
