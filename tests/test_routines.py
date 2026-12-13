import tempfile
import unittest
from datetime import datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from src.routines import Routine, Schedule, RoutineEngine, SQLiteRoutineStore

class RoutineEngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.store=SQLiteRoutineStore(str(Path(self.tmp.name)/"r.sqlite"))
        self.engine=RoutineEngine(self.store)
    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def add(self, **kw):
        base=dict(id="r1",name="Hydrate",timezone="America/Chicago",
                  schedule=Schedule(time(9),"daily"))
        base.update(kw)
        routine=Routine(**base)
        self.store.upsert(routine)
        return routine

    def test_timezone_conversion_and_next_local_occurrence(self):
        r=self.add()
        after=datetime(2026,12,13,14,0,tzinfo=timezone.utc)
        self.assertEqual(self.engine.next_occurrence(r,after),
                         datetime(2026,12,13,15,0,tzinfo=timezone.utc))

    def test_dst_spring_gap_moves_to_first_valid_minute(self):
        from datetime import date
        r=self.add(schedule=Schedule(time(2,30),"once",start_date=date(2026,3,8)))
        nxt=self.engine.next_occurrence(r,datetime(2026,3,7,tzinfo=ZoneInfo("America/Chicago")))
        self.assertEqual(nxt.astimezone(ZoneInfo("America/Chicago")).strftime("%H:%M"),"03:00")

    def test_dst_fall_fold_uses_earlier_offset(self):
        from datetime import date
        r=self.add(schedule=Schedule(time(1,30),"once",start_date=date(2026,11,1)))
        nxt=self.engine.next_occurrence(r,datetime(2026,10,31,tzinfo=ZoneInfo("America/Chicago")))
        self.assertEqual(nxt,datetime(2026,11,1,6,30,tzinfo=timezone.utc))

    def test_quiet_hours_overnight_defer(self):
        from datetime import date
        self.add(schedule=Schedule(time(22,30),"once",start_date=date(2026,12,13)),
                 quiet_start=time(22),quiet_end=time(7))
        runs=self.engine.materialize_due(datetime(2026,12,14,5,0,tzinfo=timezone.utc))
        self.assertEqual(runs[0].status,"deferred")
        self.assertEqual(runs[0].deliver_at,datetime(2026,12,14,13,0,tzinfo=timezone.utc))

    def test_recovery_coalesces_backlog_and_is_idempotent(self):
        self.add(schedule=Schedule(time(9),"daily"),misfire_grace_seconds=86400)
        now=datetime(2026,12,13,18,0,tzinfo=timezone.utc)
        first=self.engine.materialize_due(now)
        second=self.engine.materialize_due(now)
        self.assertEqual(len(first),1)
        self.assertEqual(second,[])
        self.assertEqual(first[0].reason,"missed_run_recovered")

    def test_skip_policy_and_grace(self):
        self.add(schedule=Schedule(time(9),"daily"),catch_up="skip")
        runs=self.engine.materialize_due(datetime(2026,12,13,18,0,tzinfo=timezone.utc))
        self.assertEqual(runs[0].status,"skipped")

    def test_naive_now_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.materialize_due(datetime(2026,12,13))

if __name__ == "__main__":
    unittest.main()
