"""Agent 64: transactional inventory, lifecycle, provenance and reconciliation."""
from __future__ import annotations
import hashlib, json, sqlite3, uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping

class ObjectState(str, Enum):
    AVAILABLE="available"; RESERVED="reserved"; IN_USE="in_use"
    MAINTENANCE="maintenance"; LOST="lost"; RETIRED="retired"

TRANSITIONS = {
 ObjectState.AVAILABLE: {ObjectState.RESERVED,ObjectState.IN_USE,ObjectState.MAINTENANCE,ObjectState.LOST,ObjectState.RETIRED},
 ObjectState.RESERVED: {ObjectState.AVAILABLE,ObjectState.IN_USE,ObjectState.LOST,ObjectState.RETIRED},
 ObjectState.IN_USE: {ObjectState.AVAILABLE,ObjectState.MAINTENANCE,ObjectState.LOST,ObjectState.RETIRED},
 ObjectState.MAINTENANCE: {ObjectState.AVAILABLE,ObjectState.IN_USE,ObjectState.LOST,ObjectState.RETIRED},
 ObjectState.LOST: {ObjectState.AVAILABLE,ObjectState.RETIRED}, ObjectState.RETIRED: set(),
}
ACTIVE_STATES={ObjectState.AVAILABLE,ObjectState.RESERVED,ObjectState.IN_USE,ObjectState.MAINTENANCE}
class RegistryError(Exception): pass
class ObjectNotFound(RegistryError): pass
class DuplicateObject(RegistryError): pass
class InvalidTransition(RegistryError): pass
class VersionConflict(RegistryError): pass
class IdempotencyConflict(RegistryError): pass
class AuditIntegrityError(RegistryError): pass
def _now(): return datetime.now(timezone.utc).isoformat(timespec="microseconds")
def _canon(x): return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False)
def _hash(x): return hashlib.sha256(x.encode()).hexdigest()

@dataclass(frozen=True)
class ObjectRecord:
 object_id:str; name:str; category:str; description:str; owner:str; custodian:str
 state:str; version:int; fingerprint:str|None; external_key:str|None; created_at:str; updated_at:str
@dataclass(frozen=True)
class AuditEvent:
 sequence:int; event_id:str; object_id:str; event_type:str; actor:str; source:str
 evidence_uri:str|None; occurred_at:str; payload:Mapping[str,Any]; previous_hash:str; event_hash:str
@dataclass(frozen=True)
class ReconciliationReport:
 observed_count:int; expected_active_count:int; missing_ids:tuple[str,...]
 unknown_ids:tuple[str,...]; duplicate_fingerprints:Mapping[str,tuple[str,...]]
 scope_complete:bool; generated_at:str
 @property
 def has_anomalies(self): return bool(self.missing_ids or self.unknown_ids or self.duplicate_fingerprints)

class ObjectRegistry:
 """SQLite-backed object register. Hash chained events are tamper-evident, not signed."""
 GENESIS="0"*64
 def __init__(self,database:str|Path=":memory:"):
  self.database=str(database); self._db=sqlite3.connect(self.database,timeout=30,isolation_level=None)
  self._db.row_factory=sqlite3.Row; self._db.execute("PRAGMA foreign_keys=ON")
  if self.database!=":memory:": self._db.execute("PRAGMA journal_mode=WAL"); self._db.execute("PRAGMA synchronous=FULL")
  self._db.executescript("""
  CREATE TABLE IF NOT EXISTS objects(object_id TEXT PRIMARY KEY,name TEXT NOT NULL,category TEXT NOT NULL,
   description TEXT NOT NULL DEFAULT '',owner TEXT NOT NULL,custodian TEXT NOT NULL,state TEXT NOT NULL,
   version INTEGER NOT NULL CHECK(version>=1),fingerprint TEXT,external_key TEXT UNIQUE,
   created_at TEXT NOT NULL,updated_at TEXT NOT NULL);
  CREATE INDEX IF NOT EXISTS idx_objects_fingerprint ON objects(fingerprint);
  CREATE INDEX IF NOT EXISTS idx_objects_state ON objects(state);
  CREATE TABLE IF NOT EXISTS events(sequence INTEGER PRIMARY KEY AUTOINCREMENT,event_id TEXT NOT NULL UNIQUE,
   object_id TEXT NOT NULL REFERENCES objects(object_id),event_type TEXT NOT NULL,actor TEXT NOT NULL,
   source TEXT NOT NULL,evidence_uri TEXT,occurred_at TEXT NOT NULL,payload_json TEXT NOT NULL,
   previous_hash TEXT NOT NULL,event_hash TEXT NOT NULL UNIQUE,idempotency_key TEXT UNIQUE);
  CREATE INDEX IF NOT EXISTS idx_events_object ON events(object_id,sequence);""")
 def close(self): self._db.close()
 def __enter__(self): return self
 def __exit__(self,*_): self.close()
 @staticmethod
 def _record(row): return ObjectRecord(**dict(row))
 @staticmethod
 def _event(row):
  return AuditEvent(row["sequence"],row["event_id"],row["object_id"],row["event_type"],
   row["actor"],row["source"],row["evidence_uri"],row["occurred_at"],
   json.loads(row["payload_json"]),row["previous_hash"],row["event_hash"])
 def _append(self,object_id,event_type,actor,source,payload,evidence_uri=None,idempotency_key=None):
  if not actor.strip() or not source.strip(): raise ValueError("actor and source are required")
  if idempotency_key:
   old=self._db.execute("SELECT * FROM events WHERE idempotency_key=?",(idempotency_key,)).fetchone()
   if old:
    if old["object_id"]==object_id and old["event_type"]==event_type and old["payload_json"]==_canon(payload): return self._event(old)
    raise IdempotencyConflict("idempotency key already used for a different event")
  last=self._db.execute("SELECT event_hash FROM events ORDER BY sequence DESC LIMIT 1").fetchone()
  prev=last["event_hash"] if last else self.GENESIS
  core={"event_id":str(uuid.uuid4()),"object_id":object_id,"event_type":event_type,
   "actor":actor,"source":source,"evidence_uri":evidence_uri,"occurred_at":_now(),
   "payload":dict(payload),"previous_hash":prev}
  digest=_hash(_canon(core))
  self._db.execute("""INSERT INTO events(event_id,object_id,event_type,actor,source,evidence_uri,
   occurred_at,payload_json,previous_hash,event_hash,idempotency_key) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
   (core["event_id"],object_id,event_type,actor,source,evidence_uri,core["occurred_at"],
    _canon(payload),prev,digest,idempotency_key))
  return self._event(self._db.execute("SELECT * FROM events WHERE event_id=?",(core["event_id"],)).fetchone())
 def get(self,object_id):
  row=self._db.execute("SELECT * FROM objects WHERE object_id=?",(object_id,)).fetchone()
  if row is None: raise ObjectNotFound(object_id)
  return self._record(row)
 def register(self,*,name,category,owner,custodian,actor,source,description="",fingerprint=None,
              external_key=None,evidence_uri=None,object_id=None,idempotency_key=None):
  if any(not x.strip() for x in (name,category,owner,custodian)): raise ValueError("name/category/owner/custodian required")
  oid=object_id or str(uuid.uuid4()); now=_now()
  try:
   self._db.execute("BEGIN IMMEDIATE")
   if idempotency_key:
    prior=self._db.execute("SELECT * FROM events WHERE idempotency_key=?",(idempotency_key,)).fetchone()
    if prior:
     payload=json.loads(prior["payload_json"])
     expected={"name":name,"category":category,"owner":owner,"custodian":custodian,
      "fingerprint":fingerprint,"external_key":external_key}
     if prior["event_type"]=="registered" and all(payload.get(k)==v for k,v in expected.items()):
      result=self.get(payload["object_id"]); self._db.execute("COMMIT"); return result
     raise IdempotencyConflict("idempotency key already used for a different registration")
   self._db.execute("INSERT INTO objects VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
    (oid,name,category,description,owner,custodian,"available",1,fingerprint,external_key,now,now))
   self._append(oid,"registered",actor,source,{"object_id":oid,"name":name,"category":category,
    "owner":owner,"custodian":custodian,"fingerprint":fingerprint,"external_key":external_key},
    evidence_uri,idempotency_key)
   self._db.execute("COMMIT")
  except sqlite3.IntegrityError as e:
   if self._db.in_transaction:self._db.execute("ROLLBACK")
   raise DuplicateObject(str(e)) from e
  except Exception:
   if self._db.in_transaction:self._db.execute("ROLLBACK")
   raise
  return self.get(oid)
 def list_objects(self,*,state=None,owner=None,category=None):
  clauses=[]; args=[]
  if state is not None: clauses.append("state=?"); args.append(ObjectState(state).value)
  if owner is not None: clauses.append("owner=?"); args.append(owner)
  if category is not None: clauses.append("category=?"); args.append(category)
  where=" WHERE "+" AND ".join(clauses) if clauses else ""
  return tuple(self._record(r) for r in self._db.execute("SELECT * FROM objects"+where+" ORDER BY created_at,object_id",args))
 def transition(self,object_id,new_state,*,actor,source,expected_version,reason,evidence_uri=None,idempotency_key=None):
  target=ObjectState(new_state)
  if not reason.strip(): raise ValueError("reason required")
  try:
   self._db.execute("BEGIN IMMEDIATE"); current=self.get(object_id)
   if current.version!=expected_version: raise VersionConflict(f"expected {expected_version}, found {current.version}")
   old=ObjectState(current.state)
   if target not in TRANSITIONS[old]: raise InvalidTransition(f"{old.value} -> {target.value} prohibited")
   changed=self._db.execute("UPDATE objects SET state=?,version=version+1,updated_at=? WHERE object_id=? AND version=?",
    (target.value,_now(),object_id,expected_version)).rowcount
   if changed!=1: raise VersionConflict("concurrent update")
   self._append(object_id,"state_transition",actor,source,{"from":old.value,"to":target.value,
    "reason":reason,"version":expected_version+1},evidence_uri,idempotency_key)
   self._db.execute("COMMIT")
  except Exception:
   if self._db.in_transaction:self._db.execute("ROLLBACK")
   raise
  return self.get(object_id)
 def update_custody(self,object_id,*,actor,source,expected_version,reason,owner=None,custodian=None,evidence_uri=None):
  if owner is None and custodian is None: raise ValueError("owner or custodian change required")
  if (owner is not None and not owner.strip()) or (custodian is not None and not custodian.strip()): raise ValueError("blank custody value")
  try:
   self._db.execute("BEGIN IMMEDIATE"); cur=self.get(object_id)
   if cur.version!=expected_version: raise VersionConflict("stale custody version")
   own=owner if owner is not None else cur.owner; cust=custodian if custodian is not None else cur.custodian
   self._db.execute("UPDATE objects SET owner=?,custodian=?,version=version+1,updated_at=? WHERE object_id=? AND version=?",
    (own,cust,_now(),object_id,expected_version))
   self._append(object_id,"custody_changed",actor,source,{"from_owner":cur.owner,"to_owner":own,
    "from_custodian":cur.custodian,"to_custodian":cust,"reason":reason,"version":expected_version+1},evidence_uri)
   self._db.execute("COMMIT")
  except Exception:
   if self._db.in_transaction:self._db.execute("ROLLBACK")
   raise
  return self.get(object_id)
 def record_provenance(self,object_id,*,actor,source,action,details=None,evidence_uri=None,idempotency_key=None):
  self.get(object_id)
  if not action.strip(): raise ValueError("action required")
  self._db.execute("BEGIN IMMEDIATE")
  try:
   event=self._append(object_id,"provenance",actor,source,{"action":action,"details":dict(details or {})},evidence_uri,idempotency_key)
   self._db.execute("COMMIT"); return event
  except Exception:
   if self._db.in_transaction:self._db.execute("ROLLBACK")
   raise
 def events(self,object_id=None):
  sql="SELECT * FROM events ORDER BY sequence"; args=()
  if object_id is not None: sql="SELECT * FROM events WHERE object_id=? ORDER BY sequence"; args=(object_id,)
  return tuple(self._event(r) for r in self._db.execute(sql,args))
 def verify_audit_chain(self):
  prev=self.GENESIS
  for row in self._db.execute("SELECT * FROM events ORDER BY sequence"):
   core={"event_id":row["event_id"],"object_id":row["object_id"],"event_type":row["event_type"],
    "actor":row["actor"],"source":row["source"],"evidence_uri":row["evidence_uri"],
    "occurred_at":row["occurred_at"],"payload":json.loads(row["payload_json"]),
    "previous_hash":row["previous_hash"]}
   if row["previous_hash"]!=prev or row["event_hash"]!=_hash(_canon(core)):
    raise AuditIntegrityError(f"invalid audit chain at sequence {row['sequence']}")
   prev=row["event_hash"]
  return True
 def reconcile(self,observed_ids:Iterable[str],*,scope_complete:bool):
  observed=set(observed_ids); records=self.list_objects(); known={x.object_id:x for x in records}
  expected={x.object_id for x in records if ObjectState(x.state) in ACTIVE_STATES}
  missing=tuple(sorted(expected-observed)) if scope_complete else ()
  unknown=tuple(sorted(observed-known.keys())); groups=defaultdict(list)
  for x in records:
   if x.fingerprint and x.state!="retired": groups[x.fingerprint].append(x.object_id)
  duplicates={k:tuple(sorted(v)) for k,v in sorted(groups.items()) if len(v)>1}
  return ReconciliationReport(len(observed),len(expected),missing,unknown,duplicates,scope_complete,_now())
