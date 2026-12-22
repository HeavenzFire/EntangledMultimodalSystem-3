"""Thread-safe append-only SHA-256 chained decision ledger."""
from __future__ import annotations
import hashlib, json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from threading import RLock
from typing import Any, List, Mapping, Optional
@dataclass(frozen=True)
class LedgerEvent:
    sequence:int; timestamp:str; event_type:str; principal:str; capability:str
    verdict:str; reason:str; details:Mapping[str,Any]; previous_hash:str; event_hash:str
class IntegrityError(RuntimeError): pass
class DecisionLedger:
    """In-memory chain; durable replication is a deployment requirement."""
    GENESIS="0"*64
    def __init__(self)->None: self._events:List[LedgerEvent]=[]; self._lock=RLock()
    @staticmethod
    def _canonical(x:Mapping[str,Any])->bytes:
        return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,default=str).encode()
    def append(self,*,event_type:str,principal:str,capability:str,verdict:str,reason:str,details:Optional[Mapping[str,Any]]=None,timestamp:Optional[datetime]=None)->LedgerEvent:
        if event_type not in {"decision","refusal","escalation","consent_granted","consent_revoked","injection_detected"}: raise ValueError("unsupported ledger event type")
        if not principal or not capability or not verdict: raise ValueError("principal, capability and verdict are required")
        timestamp=timestamp or datetime.now(timezone.utc)
        if timestamp.tzinfo is None or timestamp.utcoffset() is None: raise ValueError("timestamp must be timezone-aware")
        with self._lock:
            prev=self._events[-1].event_hash if self._events else self.GENESIS
            body={"sequence":len(self._events)+1,"timestamp":timestamp.astimezone(timezone.utc).isoformat(),"event_type":event_type,"principal":principal,"capability":capability,"verdict":verdict,"reason":reason,"details":dict(details or {}),"previous_hash":prev}
            digest=hashlib.sha256(self._canonical(body)).hexdigest()
            e=LedgerEvent(**body,event_hash=digest); self._events.append(e); return e
    def verify(self)->bool:
        with self._lock:
            prev=self.GENESIS
            for i,e in enumerate(self._events,1):
                body=asdict(e); digest=body.pop("event_hash")
                if e.sequence!=i or e.previous_hash!=prev: raise IntegrityError("ledger sequence or chain link mismatch")
                if hashlib.sha256(self._canonical(body)).hexdigest()!=digest: raise IntegrityError("ledger event hash mismatch")
                prev=digest
            return True
    def snapshot(self)->tuple[LedgerEvent,...]:
        with self._lock: return tuple(self._events)
