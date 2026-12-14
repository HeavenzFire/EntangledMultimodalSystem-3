import unittest

from guardian_deescalation import (
    DeescalationInput, assess_situation, build_event, verify_event_chain,
)


class GuardianDeescalationTests(unittest.TestCase):
    def test_heated_case_offers_non_coercive_pause(self):
        result = assess_situation(DeescalationInput(level="heated")).decision
        self.assertEqual(result.status, "deescalation_supported")
        self.assertFalse(result.requires_human)
        self.assertFalse(result.stop_automated_dialogue)
        self.assertTrue(any("voluntary" in item.lower() for item in result.actions))

    def test_immediate_danger_stops_bot_and_requires_human(self):
        result = assess_situation(
            DeescalationInput(immediate_physical_danger=True)
        ).decision
        self.assertTrue(result.requires_human)
        self.assertTrue(result.stop_automated_dialogue)
        self.assertEqual(result.status, "urgent_human_response")

    def test_weapon_reported_is_urgent(self):
        result = assess_situation(DeescalationInput(weapon_reported=True)).decision
        self.assertEqual(result.status, "urgent_human_response")
        self.assertTrue(result.stop_automated_dialogue)

    def test_child_risk_routes_to_human_safeguarding(self):
        result = assess_situation(
            DeescalationInput(child_or_dependent_at_risk=True)
        ).decision
        self.assertEqual(result.status, "human_support_required")
        self.assertTrue(result.requires_human)
        self.assertTrue(any("child" in item.lower() for item in result.actions))

    def test_unsafe_to_continue_stops_automated_dialogue(self):
        result = assess_situation(
            DeescalationInput(level="threatening", safe_to_continue_conversation=False)
        ).decision
        self.assertTrue(result.stop_automated_dialogue)

    def test_invalid_risk_level_rejected(self):
        with self.assertRaises(ValueError):
            DeescalationInput(level="predictive_score")

    def test_event_chain_verifies_and_detects_tampering(self):
        first = build_event("assessment", actor_role="guardian", action="pause")
        second = build_event(
            "handoff", actor_role="human", action="accepted",
            previous_hash=first["event_hash"],
        )
        self.assertTrue(verify_event_chain([first, second]))
        second["action"] = "tampered"
        self.assertFalse(verify_event_chain([first, second]))

    def test_ledger_rejects_raw_personal_data_fields(self):
        with self.assertRaises(ValueError):
            build_event(
                "assessment", actor_role="guardian", action="pause",
                metadata={"child_name": "not allowed"},
            )

    def test_event_schema_is_versioned(self):
        event = build_event("assessment", actor_role="guardian", action="pause")
        self.assertEqual(event["schema"], "heavenzfire.event.v1")


if __name__ == "__main__":
    unittest.main()
