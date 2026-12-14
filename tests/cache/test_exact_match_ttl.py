from __future__ import annotations
import pytest
from entangled_multimodal_system.cache.exact_match_ttl import ALLOW,DENY,ABSTAIN,ExactMatchTTLCache,cache_admission

class Clock:
    def __init__(self): self.now=100.0
    def __call__(self): return self.now
    def advance(self,seconds): self.now+=seconds

def put(c,k,v):
    return c.put(k,v,authorization_verified=True,safety_verified=True,deterministic=True,
        independently_verified=True,side_effect_free=True)

def test_exact_hit_and_copy_isolation():
    c=ExactMatchTTLCache(); k=c.make_key({"prompt":"same"},route_fingerprint="r",policy_version="p")
    assert put(c,k,{"answer":[1]})==ALLOW
    v=c.get(k,authorization_verified=True,safety_verified=True); v["answer"].append(2)
    assert c.get(k,authorization_verified=True,safety_verified=True)=={"answer":[1]}

def test_exact_request_route_policy_and_schema_mismatch():
    c=ExactMatchTTLCache()
    a=c.make_key({"prompt":"hello"},route_fingerprint="r1",policy_version="p1")
    variants=[c.make_key({"prompt":"Hello"},route_fingerprint="r1",policy_version="p1"),
      c.make_key({"prompt":"hello"},route_fingerprint="r2",policy_version="p1"),
      c.make_key({"prompt":"hello"},route_fingerprint="r1",policy_version="p2"),
      c.make_key({"prompt":"hello"},route_fingerprint="r1",policy_version="p1",schema_version="v2")]
    put(c,a,{"ok":True})
    assert all(c.get(k,authorization_verified=True,safety_verified=True) is None for k in variants)

def test_ttl_boundary_is_expired():
    clock=Clock(); c=ExactMatchTTLCache(ttl_seconds=5,clock=clock); put(c,"k",{"v":1})
    clock.advance(4.999); assert c.get("k",authorization_verified=True,safety_verified=True)=={"v":1}
    clock.advance(.001); assert c.get("k",authorization_verified=True,safety_verified=True) is None
    assert c.stats()["expired"]==1

def test_auth_and_safety_rechecked_every_hit():
    c=ExactMatchTTLCache(); put(c,"k",{"v":1})
    assert c.get("k",authorization_verified=False,safety_verified=True) is None
    assert c.get("k",authorization_verified=True,safety_verified=False) is None

def test_ternary_admission_fails_closed():
    common=dict(authorization_verified=True,safety_verified=True,deterministic=True,
      independently_verified=True,side_effect_free=True)
    assert cache_admission(**{**common,"authorization_verified":False})==DENY
    assert cache_admission(**{**common,"deterministic":False})==ABSTAIN
    assert cache_admission(**common)==ALLOW
    assert cache_admission(**{**common,"sensitive":True})==DENY

def test_unverified_random_sensitive_and_effectful_results_not_cached():
    c=ExactMatchTTLCache()
    base=dict(authorization_verified=True,safety_verified=True,deterministic=True,
      independently_verified=True,side_effect_free=True)
    assert c.put("u",{},**{**base,"independently_verified":False})==ABSTAIN
    assert c.put("r",{},**{**base,"deterministic":False})==ABSTAIN
    assert c.put("s",{},**{**base,"sensitive":True})==DENY
    assert c.put("e",{},**{**base,"side_effect_free":False})==DENY
    assert c.stats()["entries"]==0

def test_lru_eviction():
    c=ExactMatchTTLCache(max_entries=2); put(c,"a",{"k":"a"}); put(c,"b",{"k":"b"})
    assert c.get("a",authorization_verified=True,safety_verified=True)=={"k":"a"}
    put(c,"c",{"k":"c"})
    assert c.get("b",authorization_verified=True,safety_verified=True) is None
    assert c.get("a",authorization_verified=True,safety_verified=True)=={"k":"a"}

def test_invalid_limits_keys_and_values_rejected():
    with pytest.raises(ValueError): ExactMatchTTLCache(ttl_seconds=0)
    with pytest.raises(ValueError): ExactMatchTTLCache(ttl_seconds=float("nan"))
    with pytest.raises(ValueError): ExactMatchTTLCache(max_entries=0)
    with pytest.raises(ValueError): ExactMatchTTLCache(max_entries=1.5)
    c=ExactMatchTTLCache()
    with pytest.raises(ValueError):
        c.put("k",None,authorization_verified=True,safety_verified=True,deterministic=True,
          independently_verified=True,side_effect_free=True)
    with pytest.raises(ValueError):
        c.put("",{},authorization_verified=True,safety_verified=True,deterministic=True,
          independently_verified=True,side_effect_free=True)
    with pytest.raises(ValueError):
        c.make_key({"x":float("nan")},route_fingerprint="r",policy_version="p")
