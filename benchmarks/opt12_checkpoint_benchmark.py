"""Local serialization microbenchmark; no inference claims."""
import json, statistics, time
from src.opt12_token_checkpoint import build_checkpoint, estimate_tokens

def run(iterations=500):
    messages = [{"role":"user" if i%2 == 0 else "assistant",
                 "content":("representative conversation context " * 40) + str(i)}
                for i in range(40)]
    full = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
    baseline_tokens = estimate_tokens(full)
    base_ms, checkpoint_ms, compact_tokens = [], [], 0
    for _ in range(iterations):
        start = time.perf_counter()
        json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
        base_ms.append((time.perf_counter()-start)*1000)
        start = time.perf_counter()
        cp = build_checkpoint(messages, summary="Caller-supplied benchmark summary.",
                              pinned_facts=["preserve audit trail"], recent_count=8, max_tokens=10000)
        checkpoint_ms.append((time.perf_counter()-start)*1000)
        compact_tokens = cp["token_count"]
    print(json.dumps({
        "iterations": iterations, "baseline_token_estimate": baseline_tokens,
        "checkpoint_token_estimate": compact_tokens,
        "estimated_reduction_percent": round((1-compact_tokens/baseline_tokens)*100, 2),
        "baseline_serialization_median_ms": round(statistics.median(base_ms), 4),
        "checkpoint_build_median_ms": round(statistics.median(checkpoint_ms), 4),
        "scope": "serialization/checkpoint construction only",
        "token_count_kind": "ceil(chars/4) estimate; exact model tokenizer not supplied"
    }, indent=2, sort_keys=True))

if __name__ == "__main__":
    run()
