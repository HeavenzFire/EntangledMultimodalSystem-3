"""OPT#30 before/after benchmark — author: Zachary Dakota Hulse."""
import importlib.util
import json
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
from time import perf_counter

_MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "runtime" / "startup_readiness.py"
_SPEC = importlib.util.spec_from_file_location("heavenzfire_startup_readiness", _MODULE_PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
StartupReadiness = _MODULE.StartupReadiness
ternary_consensus = _MODULE.ternary_consensus


def before_executor_per_call(readiness, probes):
    started = perf_counter()
    results = {}
    with ThreadPoolExecutor(max_workers=min(readiness.max_workers, len(probes)),
                            thread_name_prefix="hf-startup") as executor:
        futures = {executor.submit(readiness._run_probe, probe): name
                   for name, probe in probes.items()}
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    ordered = {name: results[name] for name in sorted(results)}
    decision = ternary_consensus(item["decision"] for item in ordered.values())
    status = {1: "ready", 0: "indeterminate", -1: "blocked"}[decision]
    return {"decision": decision, "status": status,
            "duration_ms": (perf_counter() - started) * 1000,
            "results": ordered, "worker_limit": readiness.max_workers}


def measure(fn, probes, iterations=300, rounds=9):
    samples = []
    for _ in range(rounds):
        started = perf_counter()
        for _ in range(iterations):
            fn(probes)
        samples.append((perf_counter() - started) * 1000 / iterations)
    return {"median_ms_per_call": round(statistics.median(samples), 6),
            "samples_ms_per_call": [round(x, 6) for x in samples]}


def main():
    readiness = StartupReadiness(max_workers=16)
    probes = {"local-ready": lambda: True}
    for _ in range(50):
        before_executor_per_call(readiness, probes)
        readiness.run(probes)
    before = measure(lambda p: before_executor_per_call(readiness, p), probes)
    after = measure(readiness.run, probes)
    old, new = before["median_ms_per_call"], after["median_ms_per_call"]
    reduction = ((old - new) / old * 100) if old else 0.0
    print(json.dumps({
        "author": "Zachary Dakota Hulse",
        "optimization": "OPT#30 single-probe inline startup path",
        "environment": "local Python process; one trivial in-memory probe",
        "before": before, "after": after,
        "median_latency_reduction_percent": round(reduction, 2),
        "qualification": "microbenchmark only; not internet, browser, service-worker, or production latency"
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
