"""Paired synthetic baseline/cache microbenchmark; not an end-to-end model benchmark."""
from __future__ import annotations
import argparse,statistics,time
from entangled_multimodal_system.cache.exact_match_ttl import ExactMatchTTLCache

def handler(request):
    total=0
    for value in range(10000): total+=(value*value)%97
    return {"request":request,"result":total}

def run(operations,cached):
    cache=ExactMatchTTLCache(ttl_seconds=60,max_entries=128)
    key=cache.make_key({"prompt":"benchmark-exact"},route_fingerprint="route-v1",policy_version="policy-v1")
    request={"prompt":"benchmark-exact"}; start=time.perf_counter()
    for _ in range(operations):
        value=cache.get(key,authorization_verified=True,safety_verified=True) if cached else None
        if value is None:
            value=handler(request)
            if cached: cache.put(key,value,authorization_verified=True,safety_verified=True,
                deterministic=True,independently_verified=True,side_effect_free=True)
    return time.perf_counter()-start,cache.stats()

def main():
    p=argparse.ArgumentParser(); p.add_argument("--operations",type=int,default=20000); p.add_argument("--repeats",type=int,default=7)
    a=p.parse_args()
    if a.operations<1 or a.repeats<1: p.error("operations and repeats must be positive")
    samples={"baseline":[],"exact_match_ttl":[]}; hits=[]
    for _ in range(a.repeats):
        for name,cached in (("baseline",False),("exact_match_ttl",True)):
            elapsed,stats=run(a.operations,cached); samples[name].append(elapsed)
            if cached: hits.append(stats["hits"])
    b=statistics.median(samples["baseline"]); c=statistics.median(samples["exact_match_ttl"])
    print("mode,operations,repeats,median_seconds,ops_per_second")
    for name,values in samples.items():
        median=statistics.median(values); print(f"{name},{a.operations},{a.repeats},{median:.6f},{a.operations/median:.2f}")
    print(f"observed_speedup,{b/c:.3f}x")
    print(f"observed_cache_hits_median,{statistics.median(hits):.0f}")
if __name__=="__main__": main()
