"""W06 evidence tests. Author: Zachary Dakota Hulse."""
import json
import pytest
from evidence import Attestor,EvidenceError,EvidenceLedger,evaluate_consensus
def test_chain_and_append_only_correction(tmp_path):
    l=EvidenceLedger(tmp_path/"e.jsonl"); a=l.append("authorization_receipt",{"decision":"allow"},actor="authz"); l.append_correction(a["record_hash"],"clarification",{"decision":"deny"},actor="auditor")
    assert l.verify()["valid"] and l.verify()["record_count"]==2 and l.records()[0]==a
def test_tamper_detected_and_append_fails_closed(tmp_path):
    l=EvidenceLedger(tmp_path/"e.jsonl"); l.append("test",{"x":1},actor="tester"); r=json.loads(l.path.read_text()); r["payload"]["x"]=2; l.path.write_text(json.dumps(r)+"\n")
    assert not l.verify()["valid"]
    with pytest.raises(EvidenceError): l.append("next",{},actor="tester")
def test_replay_and_gap(tmp_path):
    l=EvidenceLedger(tmp_path/"e.jsonl"); l.append("one",{},actor="a",event_id="fixed")
    with pytest.raises(EvidenceError): l.append("two",{},actor="a",event_id="fixed")
    r=l.records()[0]; r["sequence"]=3; l.path.write_text(json.dumps(r)+"\n"); assert not l.verify()["valid"]
def test_signature_roundtrip_and_tamper(tmp_path):
    l=EvidenceLedger(tmp_path/"e.jsonl"); l.append("authorization_receipt",{"decision":"allow"},actor="authz",attestor=Attestor()); assert l.verify()["valid"]
    r=json.loads(l.path.read_text()); r["attestation"]["signature"]="AAAA"; l.path.write_text(json.dumps(r)+"\n"); assert "signature:1" in l.verify()["errors"]
def test_quorum_and_independence():
    assert not evaluate_consensus("authz",[{"worker_id":"llms","verdict":1}])["ready"]
    assert evaluate_consensus("authz",[{"worker_id":"llms","verdict":1},{"worker_id":"privacy","verdict":1}])["ready"]
    r=evaluate_consensus("authz",[{"worker_id":"authz","verdict":1},{"worker_id":"privacy","verdict":1},{"worker_id":"privacy","verdict":1}])
    assert not r["ready"] and "self_approval_forbidden" in r["errors"]
def test_reject_blocks_and_dissent_preserved():
    r=evaluate_consensus("authz",[{"worker_id":"llms","verdict":1},{"worker_id":"privacy","verdict":1},{"worker_id":"ethernet","verdict":-1,"reason":"offline replay"}])
    assert not r["ready"] and r["status"]=="REJECT" and r["dissent"][0]["reason"]=="offline replay"
def test_redaction_overlay_and_export(tmp_path):
    l=EvidenceLedger(tmp_path/"e.jsonl"); a=l.append("execution_receipt",{"secret":"private"},actor="executor"); l.append_redaction(a["record_hash"],["secret"],actor="privacy"); out=l.export(tmp_path/"export.jsonl")
    assert out["valid"] and out["record_count"]==2 and l.records()[0]["payload"]["secret"]=="private"
