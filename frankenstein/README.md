# Frankenstein Model Core

A dependency-free orchestration layer that routes tasks to interchangeable chat
models and collects independent critiques.

**This is not a newly trained foundation model.** It is a modular ensemble
runtime. Model agreement is not proof of correctness.

## Initial architecture

- Model adapters: compatible chat-completion endpoints.
- Task router: selects a primary model by task type.
- Reviewer layer: separate models critique the primary answer.
- Provenance: records the provider and model for each output.
- Graceful degradation: reviewer failures do not erase the primary result.

## Local Ollama example

The adapter targets the OpenAI-compatible `/chat/completions` API exposed by
Ollama, LM Studio, vLLM, and compatible servers.

```python
from frankenstein import FrankensteinEngine, OpenAICompatibleAdapter

local_oss = OpenAICompatibleAdapter(
    name="ollama",
    base_url="http://127.0.0.1:11434/v1",
    model="gpt-oss:20b",
)
engine = FrankensteinEngine(
    adapters={"local_oss": local_oss},
    primary_by_task={"general": "local_oss", "research": "local_oss"},
)
print(engine.run("Explain mixture-of-experts models.").to_dict())
```

Use HTTPS for remote endpoints. Plain HTTP is restricted to loopback addresses.
Credentials belong in environment variables, never committed files.

## Tests

No third-party packages are required for the core tests:

```bash
python -m unittest tests.test_frankenstein_core -v
```

## Roadmap

1. Model health checks and capability metadata.
2. Explicit image/audio/document adapters.
3. Source-grounded retrieval and citation validation.
4. Redacted audit logs with retention controls.
5. Permissioned connection to the existing HeavenzFire browser service.
6. Benchmarks for latency, quality, cost, and failure rates.

## Boundaries

- Majority vote is not a truth detector.
- Confidence is not calibrated unless measured against benchmarks.
- Tools must be allowlisted; consequential external actions require authorization.
- Do not send private data to third-party endpoints without informed approval.


## Hardware sizing note

The `gpt-oss:20b` snippet above is an endpoint example, not a claim that it
will fit every local machine. A quantized 20B model still needs substantially
more memory than a Windows machine with 7.4 GB system RAM and 4 GB GPU VRAM.
For that class of hardware, use a secured remote HTTPS model endpoint or select
a much smaller quantized model after checking actual free RAM, VRAM, and context
length. Do not attempt a 20B local download/inference on a memory-constrained
machine as the first deployment step.
