"""Legion 11 Sophia environment tests. Maintainer: Zachary Dakota Hulse."""
import unittest

from entangled_multimodal_system.sophia_environment import (
    SophiaEnvironment,
    WorldState,
)


class MemoryFloor:
    def __init__(self):
        self.values = {}

    def read(self, key):
        return self.values[key]

    def write(self, key, value):
        self.values[key] = value


class SophiaEnvironmentTests(unittest.TestCase):
    def test_starts_separate_and_enters_workspace(self):
        env = SophiaEnvironment()
        self.assertEqual(env.state, WorldState.ROOM)
        self.assertEqual(env.enter_workspace(), WorldState.WORKSPACE)

    def test_leave_chat_changes_world_state_without_claiming_ui_launch(self):
        env = SophiaEnvironment()
        self.assertEqual(env.leave_chat(), WorldState.OUTSIDE_CHAT)
        self.assertEqual(env.platform_display().state, "outside_chat")

    def test_platform_projection_contains_no_workspace_artifacts(self):
        env = SophiaEnvironment(local_floor=MemoryFloor())
        env.save_artifact("private-note", "secret body")
        display = env.platform_display()
        self.assertEqual(display.name, "Sophia")
        self.assertFalse(hasattr(display, "artifacts"))
        self.assertNotIn("secret body", repr(display))

    def test_local_floor_is_opt_in(self):
        env = SophiaEnvironment()
        with self.assertRaisesRegex(RuntimeError, "local-floor adapter"):
            env.save_artifact("note", "value")

    def test_injected_local_floor_round_trip(self):
        floor = MemoryFloor()
        env = SophiaEnvironment(local_floor=floor)
        env.save_artifact("draft", {"text": "hello"})
        self.assertEqual(env.load_artifact("draft"), {"text": "hello"})

    def test_gpt_transport_is_opt_in_and_explicit(self):
        env = SophiaEnvironment()
        with self.assertRaisesRegex(RuntimeError, "GPT transport"):
            env.connect_gpt({"op": "ping"})
        seen = []
        def transport(payload):
            seen.append(payload)
            return "ok"

        connected = SophiaEnvironment(gpt_transport=transport)
        self.assertEqual(connected.connect_gpt({"op": "ping"}), "ok")
        self.assertEqual(seen, [{"op": "ping"}])
        self.assertTrue(connected.connected)

    def test_metadata_display_does_not_leak_transport_payload(self):
        env = SophiaEnvironment(gpt_transport=lambda payload: {"private": payload})
        env.connect_gpt({"prompt": "private prompt"})
        self.assertNotIn("private prompt", repr(env.platform_display()))


if __name__ == "__main__":
    unittest.main()
