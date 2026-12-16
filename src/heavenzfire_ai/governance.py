"""Fail-closed discovery, authorization and execution primitives.
Author: Zachary Dakota Hulse
Copyright: Zachary Dakota Hulse / HeavenzFire
Standard-library-only. No network I/O, telemetry or implicit tool invocation.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import IntEnum
import hashlib, json, re, secrets, threading, time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

class AuthorizationError(RuntimeError):
    """A required authorization invariant was not satisfied."""

class ConsensusVerdict(IntEnum):
    REJECT=-1
    ABSTAIN=0
    APPROVE=1

@dataclass(frozen=True)
class Identity:
    subject: str
    authenticated: bool
    issuer: str
    def valid(self) -> bool:
        return bool(self.subject.strip() and self.issuer.strip() and self.authenticated)

@dataclass(frozen=True)
class Capability:
    capability_id: str
    description: str
    scopes: Tuple[str, ...]
    risk: str="low"
    provenance_sha256: str=""
    provenance_verified: bool=False
    source: str="local"
    enabled: bool=True
    def __post_init__(self):
        if self.risk not in {"low","consequential"}: raise ValueError("invalid risk")
        if not self.capability_id or not self.scopes: raise ValueError("capability ID and scopes required")

def capability_provenance_digest(capability: Capability) -> str:
    """Canonical local descriptor digest; source authentication remains caller-owned."""
    raw=json.dumps({"id":capability.capability_id,"description":capability.description,
        "scopes":sorted(capability.scopes),"source":capability.source},
        sort_keys=True,separators=(",",":"))
    return hashlib.sha256(raw.encode()).hexdigest()

@dataclass(frozen=True)
class ConsensusVote:
    layer_id: str
    verdict: ConsensusVerdict
    evidence_ref: str

@dataclass(frozen=True)
class TernaryConsensus:
    votes: Tuple[ConsensusVote,...]
    def evaluate(self, required_approvals: int=2) -> ConsensusVerdict:
        if any(v.verdict==ConsensusVerdict.REJECT for v in self.votes): return ConsensusVerdict.REJECT
        layers={v.layer_id for v in self.votes if v.layer_id.strip() and v.evidence_ref.strip()
                and v.verdict==ConsensusVerdict.APPROVE}
        return ConsensusVerdict.APPROVE if len(layers)>=required_approvals else ConsensusVerdict.ABSTAIN

@dataclass(frozen=True)
class ExecutionGrant:
    token: str
    subject: str
    capability_id: str
    scopes: Tuple[str,...]
    expires_at: float
    one_time: bool=True
    approval_ref: Optional[str]=None

class GrantStore:
    """In-memory reference store. Production requires durable, atomic storage."""
    def __init__(self):
        self._grants: Dict[str,ExecutionGrant]={}; self._used=set(); self._lock=threading.Lock()
    def issue(self, subject: str, capability_id: str, scopes: Sequence[str], ttl_seconds: float=60,
              one_time: bool=True, approval_ref: Optional[str]=None, now: Optional[float]=None):
        if not subject or not capability_id or not scopes or ttl_seconds<=0: raise ValueError("invalid grant")
        g=ExecutionGrant(secrets.token_urlsafe(32),subject,capability_id,tuple(sorted(set(scopes))),
                         (time.time() if now is None else now)+ttl_seconds,one_time,approval_ref)
        with self._lock: self._grants[g.token]=g
        return g
    def consume(self, token: str, subject: str, capability_id: str, scopes: Sequence[str],
                now: Optional[float]=None) -> ExecutionGrant:
        with self._lock:
            g=self._grants.get(token); current=time.time() if now is None else now
            if g is None or token in self._used: raise AuthorizationError("unknown or consumed grant")
            if current>=g.expires_at: raise AuthorizationError("grant expired")
            if g.subject!=subject or g.capability_id!=capability_id: raise AuthorizationError("grant identity/capability mismatch")
            if not scopes or not set(scopes).issubset(g.scopes): raise AuthorizationError("grant scope mismatch")
            if g.one_time: self._used.add(token)
            return g

@dataclass(frozen=True)
class ExecutionRequest:
    intent: str
    capability_id: str
    scopes: Tuple[str,...]
    idempotency_key: str
    dry_run: bool=True
    timeout_seconds: float=10
    untrusted_context: str=""

@dataclass(frozen=True)
class ExecutionResult:
    status: str
    plan: Mapping[str,Any]
    output: Any=None
    compensation_attempted: bool=False
    error: Optional[str]=None

class CapabilityRegistry:
    def __init__(self): self._items: Dict[str,Capability]={}
    def register(self, capability: Capability):
        if capability.capability_id in self._items: raise ValueError("duplicate capability")
        self._items[capability.capability_id]=capability
    def get(self, capability_id: str) -> Capability:
        c=self._items.get(capability_id)
        if c is None or not c.enabled: raise AuthorizationError("capability unavailable")
        return c
    def all(self): return tuple(self._items[k] for k in sorted(self._items))

class LLMsTxtDiscovery:
    """Local llms.txt parser. All discovered links explicitly have permission=none."""
    LINK=re.compile(r"^\s*[-*]\s*\[([^\]]+)\]\(([^)]+)\)(?:\s*[-:]\s*(.*))?\s*$")
    @staticmethod
    def parse(text: str) -> List[Dict[str,str]]:
        found=[]
        for line in text.splitlines():
            m=LLMsTxtDiscovery.LINK.match(line)
            if m: found.append({"name":m.group(1).strip(),"reference":m.group(2).strip(),
                "description":(m.group(3) or "").strip(),"permission":"none"})
        return found

class IntentMatcher:
    """Deterministic lexical candidate ranking, never authorization."""
    @staticmethod
    def _tokens(s): return {x for x in re.findall(r"[a-z0-9_]+",s.lower()) if len(x)>1}
    def rank(self, intent: str, capabilities: Iterable[Capability]):
        q=self._tokens(intent); out=[]
        for c in capabilities:
            w=self._tokens(c.capability_id+" "+c.description+" "+" ".join(c.scopes))
            score=len(q&w)/max(1,len(q|w))
            if score: out.append((c.capability_id,score))
        return sorted(out,key=lambda x:(-x[1],x[0]))

class WebMCPRegistry:
    """Owned local WebMCP descriptor registry; no remote auto-import."""
    def __init__(self, capabilities: CapabilityRegistry):
        self._caps=capabilities; self._tools={}
    def register_owned(self, tool_name: str, capability_id: str, owner: str):
        if owner!="Zachary Dakota Hulse": raise AuthorizationError("registry owner mismatch")
        if not tool_name or tool_name in self._tools: raise ValueError("empty or duplicate tool")
        self._caps.get(capability_id); self._tools[tool_name]=capability_id
    def resolve(self, tool_name: str) -> Capability:
        if tool_name not in self._tools: raise AuthorizationError("unknown WebMCP tool")
        return self._caps.get(self._tools[tool_name])

class _Idempotency:
    def __init__(self): self.results={}; self.inflight=set(); self.lock=threading.Lock()
    def begin(self,key):
        if not key: raise AuthorizationError("idempotency key required")
        with self.lock:
            if key in self.results: return self.results[key]
            if key in self.inflight: raise AuthorizationError("duplicate request in progress")
            self.inflight.add(key); return None
    def finish(self,key,result):
        with self.lock: self.results[key]=result; self.inflight.discard(key)
    def abort(self,key):
        with self.lock: self.inflight.discard(key)
_IDEMPOTENCY=_Idempotency()

def authorize_and_execute(request: ExecutionRequest, identity: Identity, registry: CapabilityRegistry,
    grants: GrantStore, grant_token: Optional[str], consensus: TernaryConsensus,
    execute: Callable[[Mapping[str,Any]],Any], compensate: Optional[Callable[[Mapping[str,Any]],Any]]=None,
    approval: Optional[Callable[[Capability,ExecutionRequest],Optional[str]]]=None,
    own_layer_id: str="worker-5-ai-execution",
    authorization_gate: Optional[Callable[[ExecutionRequest,Identity,str],Any]]=None,
    authorization_token: Optional[str]=None) -> ExecutionResult:
    """Plan first. Execution requires every gate; adapters must enforce cooperative deadlines."""
    if request.timeout_seconds<=0 or request.timeout_seconds>300: raise AuthorizationError("timeout out of bounds")
    c=registry.get(request.capability_id)
    plan={"capability_id":c.capability_id,"scopes":sorted(set(request.scopes)),"risk":c.risk,
          "dry_run":request.dry_run,"untrusted_context_sha256":hashlib.sha256(request.untrusted_context.encode()).hexdigest(),
          "execution":"not_started"}
    if not request.scopes or not set(request.scopes).issubset(c.scopes): raise AuthorizationError("scope exceeds capability")
    if not identity.valid(): raise AuthorizationError("identity missing or unauthenticated")
    if not c.provenance_verified or not c.provenance_sha256 or c.provenance_sha256!=capability_provenance_digest(c):
        raise AuthorizationError("capability provenance missing or invalid")
    independent=tuple(v for v in consensus.votes if v.layer_id!=own_layer_id)
    if TernaryConsensus(independent).evaluate(2)!=ConsensusVerdict.APPROVE:
        raise AuthorizationError("independent consensus rejected or insufficient")
    approval_ref=None
    if c.risk=="consequential":
        if approval is None: raise AuthorizationError("human approval required")
        approval_ref=approval(c,request)
        if not approval_ref: raise AuthorizationError("human approval absent")
    if request.dry_run: return ExecutionResult("planned",plan)
    if not grant_token: raise AuthorizationError("execution grant required")
    if authorization_gate is None or not authorization_token:
        raise AuthorizationError("authorization-security PEP gate and HMAC token required")
    idem=identity.subject+":"+c.capability_id+":"+request.idempotency_key
    cached=_IDEMPOTENCY.begin(idem)
    if cached is not None: return cached
    try:
        decision=authorization_gate(request,identity,authorization_token)
        verdict=getattr(decision,"verdict",decision)
        if verdict!=1: raise AuthorizationError("authorization-security PEP did not approve")
        grant=grants.consume(grant_token,identity.subject,c.capability_id,request.scopes)
        if c.risk=="consequential" and grant.approval_ref!=approval_ref:
            raise AuthorizationError("grant not bound to current approval")
    except Exception:
        _IDEMPOTENCY.abort(idem); raise
    plan=dict(plan); plan["execution"]="authorized"; started=time.monotonic()
    try:
        output=execute(plan)
        if time.monotonic()-started>request.timeout_seconds: raise TimeoutError("adapter deadline exceeded")
        result=ExecutionResult("completed",plan,output)
    except Exception as exc:
        compensated=False
        if compensate is not None:
            try: compensate(plan); compensated=True
            except Exception: pass
        result=ExecutionResult("failed",plan,compensation_attempted=compensated,error=type(exc).__name__)
    _IDEMPOTENCY.finish(idem,result)
    return result
