import os, pathlib, sys, unittest
os.environ["SOVEREIGN_TOKEN"] = "test-token"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import server, whatsapp_bridge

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
    def test_whatsapp_disabled_by_default(self):
        self.assertFalse(whatsapp_bridge.ENABLED)
        ev, cid, sdp = whatsapp_bridge.parse_call_webhook(
            {"entry": [{"changes": [{"value": {"calls": [
                {"event": "connect", "id": "c1", "session": {"sdp": "v=0"}}]}}]}]})
        self.assertEqual((ev, cid, sdp), ("connect", "c1", "v=0"))

if __name__ == "__main__":
    unittest.main()
