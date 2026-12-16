"""HeavenzFire UnifiedField evidence ledger. Author: Zachary Dakota Hulse."""
from __future__ import annotations
import base64, hashlib, json, os, time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
GENESIS="0"*64
AUTHOR="Zachary Dakota Hulse"
def canonical(v: Any)->bytes: return json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
def digest(v: Any)->str: return hashlib.sha256(canonical(v)).hexdigest()
class Attestor:
    """Ed25519 signing; private keys remain caller-owned."""
    def __init__(self, private_key: Any=None):
        try: from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        except ImportError as e: raise RuntimeError("cryptography Ed25519 support required") from e
        self._private=private_key or Ed25519PrivateKey.generate()
    def public_key_b64(self)->str:
        from cryptography.hazmat.primitives.serialization import Encoding,PublicFormat
        return base64.b64encode(self._private.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)).decode()
    def sign(self, statement: Dict[str,Any])->Dict[str,str]:
        return {"algorithm":"Ed25519","public_key":self.public_key_b64(),"signature":base64.b64encode(self._private.sign(canonical(statement))).decode()}
def verify_attestation(statement: Dict[str,Any], attestation: Dict[str,str])->bool:
    if attestation.get("algorithm")!="Ed25519": return False
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        key=Ed25519PublicKey.from_public_bytes(base64.b64decode(attestation["public_key"],validate=True))
        key.verify(base64.b64decode(attestation["signature"],validate=True),canonical(statement)); return True
    except Exception: return False
class EvidenceError(ValueError): pass
class EvidenceLedger:
    """Local JSONL hash chain. Corrections/redactions append; history is never rewritten."""
    def __init__(self,path: os.PathLike[str]|str): self.path=Path(path)
    def records(self)->List[Dict[str,Any]]:
        if not self.path.exists(): return []
        out=[]
        with self.path.open(encoding="utf-8") as f:
            for n,line in enumerate(f,1):
                if not line.strip(): raise EvidenceError(f"blank line {n}")
                try: out.append(json.loads(line))
                except json.JSONDecodeError as e: raise EvidenceError(f"invalid JSON line {n}") from e
        return out
    def verify(self)->Dict[str,Any]:
        prev,seen,errors=GENESIS,set(),[]; rows=self.records()
        for n,r in enumerate(rows,1):
            if r.get("sequence")!=n: errors.append(f"sequence_gap:{n}")
            if r.get("previous_hash")!=prev: errors.append(f"chain_link:{n}")
            body={k:v for k,v in r.items() if k!="record_hash"}
            if r.get("record_hash")!=digest(body): errors.append(f"record_hash:{n}")
            sig=r.get("attestation")
            if sig is not None and not verify_attestation({k:v for k,v in r.items() if k not in ("attestation","record_hash")},sig): errors.append(f"signature:{n}")
            eid=r.get("event_id")
            if not eid or eid in seen: errors.append(f"replay_or_missing_event_id:{n}")
            seen.add(eid); prev=r.get("record_hash","")
        return {"valid":not errors,"record_count":len(rows),"head_hash":prev,"errors":errors}
    def append(self,event_type:str,payload:Dict[str,Any],*,actor:str,event_id:Optional[str]=None,attestor:Optional[Attestor]=None)->Dict[str,Any]:
        if not event_type or not actor: raise EvidenceError("event_type and actor required")
        self.path.parent.mkdir(parents=True,exist_ok=True); lock=self.path.with_suffix(self.path.suffix+".lock"); deadline=time.monotonic()+5; fd=None
        while fd is None:
            try: fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
            except FileExistsError:
                if time.monotonic()>=deadline: raise EvidenceError("ledger lock timeout; inspect stale lock")
                time.sleep(.025)
        try:
            status=self.verify()
            if not status["valid"]: raise EvidenceError("refusing append to invalid ledger: "+",".join(status["errors"]))
            old=self.records(); eid=event_id or os.urandom(16).hex()
            if any(x.get("event_id")==eid for x in old): raise EvidenceError("replayed event_id")
            body={"schema":"heavenzfire.evidence.v1","sequence":len(old)+1,"event_id":eid,"event_type":event_type,"actor":actor,"author":AUTHOR,"timestamp_unix":int(time.time()),"previous_hash":old[-1]["record_hash"] if old else GENESIS,"payload":payload}
            if attestor: body["attestation"]=attestor.sign(body)
            row={**body,"record_hash":digest(body)}
            with self.path.open("a",encoding="utf-8",newline="\n") as f: f.write(json.dumps(row,sort_keys=True,ensure_ascii=False)+"\n"); f.flush(); os.fsync(f.fileno())
            return row
        finally:
            os.close(fd)
            try: os.unlink(lock)
            except FileNotFoundError: pass
    def append_correction(self,target_hash:str,reason:str,corrected_payload:Dict[str,Any],*,actor:str)->Dict[str,Any]:
        if not any(r.get("record_hash")==target_hash for r in self.records()): raise EvidenceError("correction target not found")
        return self.append("correction",{"target_hash":target_hash,"reason":reason,"corrected_payload":corrected_payload},actor=actor)
    def append_redaction(self,target_hash:str,fields:Iterable[str],*,actor:str)->Dict[str,Any]:
        target=next((r for r in self.records() if r.get("record_hash")==target_hash),None)
        if target is None: raise EvidenceError("redaction target not found")
        return self.append("redaction",{"target_hash":target_hash,"target_record_hash":digest(target),"fields":sorted(set(fields)),"mode":"logical-redaction-overlay","integrity_preserved":True},actor=actor)
    def export(self,destination:os.PathLike[str]|str)->Dict[str,Any]:
        status=self.verify()
        if not status["valid"]: raise EvidenceError("cannot export invalid ledger")
        dest=Path(destination); dest.parent.mkdir(parents=True,exist_ok=True); data=self.path.read_bytes() if self.path.exists() else b""
        with dest.open("wb") as f: f.write(data); f.flush(); os.fsync(f.fileno())
        return {**status,"export_path":str(dest),"sha256":hashlib.sha256(data).hexdigest()}
def evaluate_consensus(subject_worker:str,verdicts:List[Dict[str,Any]])->Dict[str,Any]:
    """Two distinct independent +1s; any -1 blocks; subject cannot self-approve."""
    errors=[]; seen=set(); approvals=set(); dissent=[]
    for item in verdicts:
        worker=item.get("worker_id"); v=item.get("verdict")
        if v not in {-1,0,1}: errors.append("invalid_verdict"); continue
        if not worker: errors.append("missing_worker_id"); continue
        if worker==subject_worker: errors.append("self_approval_forbidden"); continue
        if worker in seen: errors.append("duplicate_worker_verdict"); continue
        seen.add(worker)
        if v==1: approvals.add(worker)
        elif v==-1: dissent.append({"worker_id":worker,"reason":item.get("reason","unspecified")})
    ready=len(approvals)>=2 and not dissent and not errors
    return {"ready":ready,"status":"APPROVE" if ready else ("REJECT" if dissent else "ABSTAIN"),"approval_count":len(approvals),"approvers":sorted(approvals),"dissent":dissent,"abstentions":sorted(x.get("worker_id") for x in verdicts if x.get("verdict")==0 and x.get("worker_id")),"errors":errors,"quorum_required":2,"subject_worker":subject_worker}
