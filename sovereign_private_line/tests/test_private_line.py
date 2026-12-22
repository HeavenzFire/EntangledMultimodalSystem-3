import os, pathlib, sys, unittest
os.environ["SOVEREIGN_TOKEN"] = "test-token"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import server, chain

class Bindings(unittest.TestCase):
    def test_triquetra_gate(self):
        self.assertIn("triquetra", server.BINDINGS.lower())
        self.assertEqual(len(server.BINDINGS_HASH), 64)
    def test_symbols_documented(self):
        for s in ["Ring of Solomon", "72", "all-seeing eye"]:
            self.assertIn(s.lower(), server.BINDINGS.lower())
    def test_auth(self):
        self.assertTrue(server.authorized("Bearer test-token"))
        self.assertFalse(server.authorized("Bearer wrong"))
        self.assertFalse(server.authorized(None))
    def test_core_no_external_calls(self):
        src = pathlib.Path(server.__file__).read_text()
        for bad in ["googleapis", "analytics", "telemetry.io", "api.openai", "graph.facebook"]:
            self.assertNotIn(bad, src)
        self.assertIn("127.0.0.1", src)
    def test_braid_chain(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            b = chain.Braid(pathlib.Path(d) / "braid.jsonl")
            for thread in chain.THREADS:
                b.append(thread, "test")
            ok, n = b.verify()
            self.assertTrue(ok); self.assertEqual(n, 3)
    def test_no_whatsapp_in_core(self):
        for name in ["server.py", "client.html", "README.md"]:
            src = (pathlib.Path(server.__file__).parent / name).read_text().lower()
            self.assertNotIn("whatsapp_bridge", src)
            self.assertNotIn("graph.facebook", src)

if __name__ == "__main__":
    unittest.main()
