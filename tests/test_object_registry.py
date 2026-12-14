import tempfile, unittest
from pathlib import Path
from src.objects import AuditIntegrityError, DuplicateObject, IdempotencyConflict, InvalidTransition, ObjectRegistry, ObjectState, VersionConflict

class RegistryTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(); self.r=ObjectRegistry(Path(self.tmp.name)/"registry.db")
 def tearDown(self): self.r.close(); self.tmp.cleanup()
 def add(self,**kw):
  d=dict(name="Camera",category="equipment",owner="HF",custodian="Ops",actor="intake",source="signed-form",fingerprint="serial-hash:1",external_key="asset:1"); d.update(kw); return self.r.register(**d)
 def test_registration_and_hash_chain(self):
  x=self.add(); self.assertEqual((x.state,x.version),("available",1)); self.assertTrue(self.r.verify_audit_chain()); self.assertEqual(self.r.events(x.object_id)[0].actor,"intake")
 def test_external_key_collision(self):
  self.add()
  with self.assertRaises(DuplicateObject): self.add(name="Other")
 def test_valid_and_invalid_lifecycle_edges(self):
  x=self.add(); x=self.r.transition(x.object_id,"reserved",actor="ops",source="checkout",expected_version=1,reason="allocated"); self.assertEqual(x.version,2)
  with self.assertRaises(InvalidTransition): self.r.transition(x.object_id,"maintenance",actor="ops",source="test",expected_version=2,reason="invalid edge")
 def test_stale_version_rejected(self):
  x=self.add(); self.r.transition(x.object_id,"in_use",actor="a",source="s",expected_version=1,reason="issued")
  with self.assertRaises(VersionConflict): self.r.transition(x.object_id,"available",actor="b",source="s",expected_version=1,reason="stale")
 def test_retired_is_terminal(self):
  x=self.add(); x=self.r.transition(x.object_id,"retired",actor="ops",source="disposal",expected_version=1,reason="end of life")
  with self.assertRaises(InvalidTransition): self.r.transition(x.object_id,"available",actor="ops",source="audit",expected_version=x.version,reason="reopen")
 def test_custody_change_audited_and_versioned(self):
  x=self.add(); y=self.r.update_custody(x.object_id,custodian="Field",actor="manager",source="handover",expected_version=1,reason="signed transfer"); self.assertEqual((y.custodian,y.version),("Field",2)); self.assertEqual(self.r.events(x.object_id)[-1].event_type,"custody_changed")
 def test_partial_scan_does_not_claim_loss(self):
  x=self.add(); partial=self.r.reconcile([],scope_complete=False); complete=self.r.reconcile([],scope_complete=True); self.assertEqual(partial.missing_ids,()); self.assertEqual(complete.missing_ids,(x.object_id,))
 def test_unknown_and_duplicate_fingerprint(self):
  a=self.add(); b=self.add(name="Camera 2",external_key="asset:2"); report=self.r.reconcile([a.object_id,"stranger"],scope_complete=True); self.assertEqual(report.unknown_ids,("stranger",)); self.assertEqual(len(report.duplicate_fingerprints["serial-hash:1"]),2)
 def test_idempotency_and_reuse_protection(self):
  x=self.add(); args=dict(actor="ops",source="scanner",action="checked",idempotency_key="scan-1"); a=self.r.record_provenance(x.object_id,**args); b=self.r.record_provenance(x.object_id,**args); self.assertEqual(a.event_id,b.event_id)
  with self.assertRaises(IdempotencyConflict): self.r.record_provenance(x.object_id,actor="ops",source="scanner",action="forged-reuse",idempotency_key="scan-1")
 def test_tampering_detected(self):
  x=self.add(); self.r._db.execute("UPDATE events SET payload_json=? WHERE object_id=?",('{"forged":true}',x.object_id))
  with self.assertRaises(AuditIntegrityError): self.r.verify_audit_chain()
 def test_filters(self):
  self.add(); self.add(name="Laptop",category="computer",owner="Partner",external_key="asset:laptop"); self.assertEqual(len(self.r.list_objects(owner="HF")),1); self.assertEqual(len(self.r.list_objects(category="computer")),1)
if __name__=="__main__": unittest.main()
