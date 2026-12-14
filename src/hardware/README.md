# Agent 53 — Hardware Adaptation

Local capability detection and adaptive quality selection.

- detect_hardware(): CPU topology, memory, optional PyTorch CUDA/MPS GPU,
  thermal sensors, and battery state.
- benchmark_hardware(): bounded SHA-256 CPU-throughput proxy and measured
  preset tier. This is not a model-inference or GPU benchmark.
- decide_quality(snapshot, benchmark_preset): applies thermal, battery, and
  memory-pressure caps; safety constraints can only lower quality.
- AdaptivePolicyEngine: stateful facade for periodic snapshot evaluation.

## Example

    from src.hardware import benchmark_hardware, decide_quality, detect_hardware
    hardware = detect_hardware()
    benchmark = benchmark_hardware(duration_seconds=0.25)
    decision = decide_quality(hardware, benchmark.preset)

## Privacy and safety

No network calls, telemetry, background threads, or automatic persistence.
Optional psutil and torch imports are best-effort; neither is required.
Missing sensors remain unknown and never fabricate a warning. Benchmark time
is capped at two seconds and iteration count is bounded. Thermal danger, low
unplugged battery, or memory pressure can only reduce quality/concurrency.
GPU detection requires an installed supported PyTorch backend; an executable
on PATH alone is not treated as proof.

## Benchmark limits

The digest-chain microbenchmark measures a CPU throughput proxy, not GPU
performance, model tokens/second, sustained thermal behavior, or application
latency. Preset thresholds are initial policy defaults and require calibration
against representative application workloads before production deployment.
Results are returned to the caller and not written to disk.
