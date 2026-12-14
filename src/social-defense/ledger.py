"""Tamper-evident JSONL incident ledger with hash chaining and atomic append."""
from __future__ import annotations
import hashlib,json,os,threading
from datetime import datetime,timezone
from pathlib import Path
from typing import Any
_GENESIS="0"*64
class LedgerIntegrityError(RuntimeError): pass
class IncidentLedger:
    """Append-only local ledger. Store redacted summaries, never raw secrets."""
    def __init__(self,path:str|Path): self.path=Path(path); self._lock=threading.RLock()
    @staticmethod
    def _canonical(record:dict[str,Any])->bytes:
        return json.dumps(record,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
    def _records(self):
        if not self.path.exists(): return []
        out=[]
        with self.path.open(encoding="utf-8") as stream:
            for n,line in enumerate(stream,1):
                try: out.append(json.loads(line))
                except json.JSONDecodeError as e: raise LedgerIntegrityError(f"invalid JSON at line {n}") from e
        return out
    def verify(self)->dict[str,Any]:
        with self._lock:
            prev=_GENESIS; records=self._records()
            for n,item in enumerate(records,1):
                digest=item.get("hash"); body={k:v for k,v in item.items() if k!="hash"}
                if item.get("previous_hash")!=prev: raise LedgerIntegrityError(f"broken previous_hash at line {n}")
                expected=hashlib.sha256(prev.encode()+self._canonical(body)).hexdigest()
                if digest!=expected: raise LedgerIntegrityError(f"hash mismatch at line {n}")
                prev=digest
            return {"valid":True,"records":len(records),"head":prev}
    def append(self,*,incident_id:str,severity:str,summary:str,findings:list[str],status:str="open")->dict[str,Any]:
        if not incident_id.strip() or not summary.strip(): raise ValueError("incident_id and summary required")
        if len(summary)>1000: raise ValueError("summary must be redacted and <=1000 characters")
        if len(findings)>50: raise ValueError("too many findings")
        with self._lock:
            self.path.parent.mkdir(parents=True,exist_ok=True); check=self.verify()
            body={"timestamp":datetime.now(timezone.utc).isoformat(),"incident_id":incident_id,"severity":severity,
                  "summary":summary,"findings":list(findings),"status":status,"previous_hash":check["head"]}
            digest=hashlib.sha256(check["head"].encode()+self._canonical(body)).hexdigest()
            record={**body,"hash":digest}; fd=os.open(self.path,os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
            with os.fdopen(fd,"a",encoding="utf-8") as stream:
                stream.write(json.dumps(record,sort_keys=True,ensure_ascii=False)+"\n"); stream.flush(); os.fsync(stream.fileno())
            return record
