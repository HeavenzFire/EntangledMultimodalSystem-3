"""Tests for the W07 Calendar domain model.

Created by Zachary Dakota Hulse.
"""

import unittest
from datetime import datetime, timezone

from seegool_calendar import CalendarEvent, CalendarValidationError


class CalendarEventTests(unittest.TestCase):
    def make_event(self, **overrides):
        values = {
            "event_id": "evt-1",
            "calendar_id": "cal-1",
            "title": "Planning",
            "starts_local": datetime(2026, 1, 10, 9, 0),
            "ends_local": datetime(2026, 1, 10, 10, 0),
            "timezone_id": "America/Chicago",
        }
        values.update(overrides)
        return CalendarEvent(**values)

    def test_converts_local_wall_time_to_utc(self):
        event = self.make_event()
        self.assertEqual(
            event.starts_at_utc,
            datetime(2026, 1, 10, 15, 0, tzinfo=timezone.utc),
        )

    def test_preserves_summer_wall_time_with_dst_offset(self):
        event = self.make_event(
            starts_local=datetime(2026, 7, 10, 9, 0),
            ends_local=datetime(2026, 7, 10, 10, 0),
        )
        self.assertEqual(event.starts_at_utc.hour, 14)

    def test_rejects_nonexistent_spring_forward_time(self):
        with self.assertRaises(CalendarValidationError):
            self.make_event(
                starts_local=datetime(2026, 3, 8, 2, 30),
                ends_local=datetime(2026, 3, 8, 3, 30),
            )

    def test_distinguishes_ambiguous_fall_back_time(self):
        first = self.make_event(
            starts_local=datetime(2026, 11, 1, 1, 30),
            ends_local=datetime(2026, 11, 1, 2, 30),
            start_fold=0,
        )
        second = self.make_event(
            starts_local=datetime(2026, 11, 1, 1, 30),
            ends_local=datetime(2026, 11, 1, 2, 30),
            start_fold=1,
        )
        self.assertNotEqual(first.starts_at_utc, second.starts_at_utc)

    def test_rejects_naive_or_aware_contract_mismatch(self):
        with self.assertRaises(CalendarValidationError):
            self.make_event(starts_local=datetime(2026, 1, 10, 9, 0, tzinfo=timezone.utc))

    def test_rejects_non_positive_duration(self):
        with self.assertRaises(CalendarValidationError):
            self.make_event(
                starts_local=datetime(2026, 1, 10, 10, 0),
                ends_local=datetime(2026, 1, 10, 9, 0),
            )


if __name__ == "__main__":
    unittest.main()
