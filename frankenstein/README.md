# Frankenstein Model Core — Local Inference

Dependency-free Python orchestration for OpenAI-compatible local model servers.
The adapter supports Ollama, llama.cpp server, LM Studio, and compatible
`/v1/chat/completions` endpoints.

## Local-first security defaults

- HTTP is accepted only for loopback hosts: `localhost`, `127.0.0.1`, and `::1`.
- Remote HTTPS is denied unless `allow_remote_https=True` is explicitly set.
- URL credentials, query strings, and fragments are rejected.
- Request timeout, prompt character count, token count, temperature, and response
  byte size are bounded and validated.
- API keys are read from environment variables; they are never embedded in code.
- Prompts and completions are not logged.
- `health_check()` probes `GET /v1/models` and sends no prompt.
- HTTP errors expose status codes, not response bodies that may contain secrets.

## Example: Ollama

```python
from frankenstein import FrankensteinEngine, OpenAICompatibleAdapter

local = OpenAICompatibleAdapter(
    name="ollama",
    base_url="http://127.0.0.1:11434/v1",
    model="qwen2.5:3b",
)
if not local.health_check():
    raise RuntimeError("Local model server is unavailable")

engine = FrankensteinEngine(
    adapters={"local": local},
    primary_by_task={"general": "local", "code": "local"},
)
result = engine.run("Explain deterministic routing.")
print(result.to_dict())
```

## Example: llama.cpp server

```python
local = OpenAICompatibleAdapter(
    name="llama-cpp",
    base_url="http://127.0.0.1:8080/v1",
    model="local-model",
)
```

The model identifier must match the server's configured model identifier.
This adapter does not download weights, start servers, or silently fall back to
cloud providers. A connection failure is an explicit failure.

## Tests

Run without third-party dependencies:

```bash
python -m unittest tests.test_frankenstein_core -v
```

The tests use mocked HTTP responses; they do not require a running model server
or transmit prompts over a network.

## Trust boundary

Model output is untrusted input. Model agreement is not proof of correctness.
This adapter provides transport and protocol hardening, not model safety,
truth verification, calibrated confidence, or production certification.
