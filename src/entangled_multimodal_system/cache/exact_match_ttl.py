"""Bounded exact-match TTL cache with fail-closed admission controls."""
from __future__ import annotations
import hashlib, json, math, threading, time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

@dataclass(frozen=True)
class CacheDecision:
    """Ternary result: -1 DENY, 0 ABSTAIN, +1 ALLOW."""
    value: int
    reason: str
    def __post_init__(self):
        if self.value not in (-1, 0, 1): raise ValueError("ternary decision must be -1, 0, or +1")

DENY=CacheDecision(-1,"cache_admission_denied")
ABSTAIN=CacheDecision(0,"cache_admission_abstained")
ALLOW=CacheDecision(1,"cache_admission_allowed")

def cache_admission(*, authorization_verified, safety_verified, deterministic,
                    independently_verified, side_effect_free, sensitive=False):
    """Fail closed on auth/safety/sensitivity; abstain on uncertain validity."""
    if not authorization_verified or not safety_verified or sensitive or not side_effect_free: return DENY
    if not deterministic or not independently_verified: return ABSTAIN
    return ALLOW

def _canonical_json(value):
    try:
        return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)
    except (TypeError,ValueError) as exc:
        raise ValueError("cache inputs/results must be finite JSON-compatible values") from exc

class ExactMatchTTLCache:
    """Thread-safe LRU+TTL cache; exact key match only, no fuzzy similarity."""
    def __init__(self,*,ttl_seconds=30.0,max_entries=1024,clock=time.monotonic):
        if not math.isfinite(float(ttl_seconds)) or ttl_seconds<=0:
            raise ValueError("ttl_seconds must be finite and positive")
        if not isinstance(max_entries,int) or isinstance(max_entries,bool) or max_entries<1:
            raise ValueError("max_entries must be a positive integer")
        self.ttl_seconds,self.max_entries,self._clock=float(ttl_seconds),max_entries,clock
        self._entries: "OrderedDict[str, Tuple[float, Any]]"=OrderedDict()
        self._lock=threading.RLock()
        self.hits=self.misses=self.expired=0
        self.admission_denied=self.admission_abstained=0
    @staticmethod
    def make_key(request,*,route_fingerprint,policy_version,schema_version="v1"):
        if not route_fingerprint or not policy_version or not schema_version:
            raise ValueError("route, policy, and schema fingerprints are required")
        material={"request":request,"route":route_fingerprint,"policy":policy_version,"schema":schema_version}
        return hashlib.sha256(_canonical_json(material).encode("utf-8")).hexdigest()
    def get(self,key,*,authorization_verified,safety_verified):
        if not isinstance(key,str) or not key: raise ValueError("cache key must be a non-empty string")
        # Auth and safety are re-evaluated for every lookup, never cached.
        if not authorization_verified or not safety_verified:
            with self._lock: self.admission_denied+=1; self.misses+=1
            return None
        now=self._clock()
        with self._lock:
            item=self._entries.get(key)
            if item is None: self.misses+=1; return None
            deadline,value=item
            if now>=deadline:
                del self._entries[key]; self.expired+=1; self.misses+=1; return None
            self._entries.move_to_end(key); self.hits+=1
            return json.loads(_canonical_json(value))
    def put(self,key,value,*,authorization_verified,safety_verified,deterministic,
            independently_verified,side_effect_free,sensitive=False):
        if not isinstance(key,str) or not key: raise ValueError("cache key must be a non-empty string")
        if value is None: raise ValueError("None is reserved for cache miss; use a JSON object or scalar")
        decision=cache_admission(authorization_verified=authorization_verified,
            safety_verified=safety_verified,deterministic=deterministic,
            independently_verified=independently_verified,side_effect_free=side_effect_free,sensitive=sensitive)
        if decision.value!=1:
            with self._lock:
                if decision.value==-1: self.admission_denied+=1
                else: self.admission_abstained+=1
            return decision
        safe_value=json.loads(_canonical_json(value))
        now=self._clock()
        with self._lock:
            self._purge_expired(now)
            self._entries[key]=(now+self.ttl_seconds,safe_value); self._entries.move_to_end(key)
            while len(self._entries)>self.max_entries: self._entries.popitem(last=False)
        return decision
    def _purge_expired(self,now):
        for key in [k for k,(deadline,_) in self._entries.items() if now>=deadline]:
            del self._entries[key]; self.expired+=1
    def stats(self):
        with self._lock:
            return {"entries":len(self._entries),"hits":self.hits,"misses":self.misses,
                "expired":self.expired,"admission_denied":self.admission_denied,
                "admission_abstained":self.admission_abstained}
    def clear(self):
        """Explicit in-memory lifecycle reset; never invoked implicitly."""
        with self._lock: self._entries.clear()
