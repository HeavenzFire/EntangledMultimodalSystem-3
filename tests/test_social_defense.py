import json,tempfile,unittest
from pathlib import Path
from src.social_defense.engine import SocialDefenseEngine
from src.social_defense.ledger import IncidentLedger,LedgerIntegrityError
from src.social_defense.models import Evidence,MessageContext,RiskLevel
from src.social_defense.policy import route_to_human
from src.social_defense.verifier import AuthorityVerifier,Principal
class EngineTests(unittest.TestCase):
 def setUp(self):
  self.v=AuthorityVerifier((Principal("Avery","CFO","Example Org","avery@example.org",("corp-mail",)),))
  self.e=SocialDefenseEngine(self.v)
 def test_verified_claim_requires_registry_and_transport(self):
  c=MessageContext("Quarterly plan attached.","Avery","CFO","Example Org","avery@example.org",channel="corp-mail")
  self.assertEqual(self.e.analyze(c).authority_status,Evidence.VERIFIED)
 def test_unapproved_channel_contradicts_authority(self):
  c=MessageContext("Routine update.","Avery","CFO","Example Org","avery@example.org",channel="personal-chat")
  self.assertEqual(self.e.analyze(c).authority_status,Evidence.CONTRADICTED)
 def test_ambiguous_registry_is_rejected(self):
  duplicate=Principal("Avery","CFO","Example Org","avery@example.org",("corp-mail",))
  e=SocialDefenseEngine(AuthorityVerifier((duplicate,duplicate)))
  c=MessageContext("Routine update.","Avery","CFO","Example Org","avery@example.org",channel="corp-mail")
  self.assertEqual(e.analyze(c).authority_status,Evidence.CONTRADICTED)
 def test_claimed_title_is_not_proof(self):
  a=self.e.analyze(MessageContext("I am the CEO. Act now. Keep this secret.","Avery","CEO","Example Org","attacker@evil.test"))
  self.assertNotEqual(a.authority_status,Evidence.VERIFIED); self.assertTrue(a.escalation_required)
 def test_credential_and_sender_mismatch_escalate(self):
  c=MessageContext("Urgent: send your password and MFA code. Do not tell anyone.",sender_address="spoof@evil.test",expected_address="ceo@example.org",credential_request=True)
  a=self.e.analyze(c); self.assertEqual(a.level,RiskLevel.CRITICAL); self.assertTrue(route_to_human(a).required)
 def test_low_signal_not_escalated(self):
  a=self.e.analyze(MessageContext("Meeting is at 2 PM."))
  self.assertEqual(a.level,RiskLevel.LOW); self.assertFalse(a.escalation_required)
 def test_score_bounded_and_explainable(self):
  a=self.e.analyze(MessageContext("Urgent. Click and verify your account. I am the administrator.",links_present=True,attachment_present=True,external_payment_request=True,credential_request=True))
  self.assertLessEqual(a.score,100); self.assertGreater(len(a.findings),2); self.assertTrue(all(x.rationale for x in a.findings))
class LedgerTests(unittest.TestCase):
 def test_chain_append_and_verify(self):
  with tempfile.TemporaryDirectory() as t:
   l=IncidentLedger(Path(t)/"ledger.jsonl")
   l.append(incident_id="AG56-1",severity="high",summary="Redacted credential request.",findings=["credential_harvesting"])
   l.append(incident_id="AG56-2",severity="low",summary="Unusual channel request.",findings=["channel_switch"])
   self.assertEqual(l.verify()["records"],2)
 def test_tampering_detected(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/"ledger.jsonl"; l=IncidentLedger(p)
   l.append(incident_id="AG56-1",severity="high",summary="redacted",findings=[])
   d=json.loads(p.read_text()); d["summary"]="rewritten"; p.write_text(json.dumps(d)+"\n")
   with self.assertRaises(LedgerIntegrityError): l.verify()
 def test_oversized_summary_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   with self.assertRaises(ValueError): IncidentLedger(Path(t)/"x").append(incident_id="x",severity="high",summary="x"*1001,findings=[])
if __name__=="__main__": unittest.main()
