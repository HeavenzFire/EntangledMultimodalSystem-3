# UF-04 — Local Ollama Node

**Repository:** `HeavenzFire/EntangledMultimodalSystem-3`  
**Branch:** `uf-04-local-ollama-node`

## Purpose

A dependency-free local inference node using Ollama's native HTTP API. It is
local-first, works without internet when Ollama and the model are installed,
and can participate in a hybrid online/offline fabric.

## Install / run

1. Install Ollama and pull a model sized for the machine (for example
   `ollama pull qwen2.5:3b` on a suitably provisioned host).
2. Start Ollama (`ollama serve`, if it is not already running as a service).
3. Use the node:

```python
from frankenstein.ollama_node import LocalOllamaNode, NodeConfig, HybridModelNode

local = LocalOllamaNode(NodeConfig(
    base_url="http://127.0.0.1:11434",
    model="qwen2.5:3b",
))
print(local.health())
print(local.generate("Explain a safety checklist.")["content"])
```

## Hybrid behavior

`HybridModelNode` always attempts local inference first. A remote fallback is
possible only when a remote callback is configured AND both
`allow_remote_fallback=True` and `remote_data_approved=True` are passed for
that request. There is no automatic prompt forwarding. Use HTTPS for remote
services; plain HTTP is restricted to loopback.

## Event contract

When an event sink is supplied, successful local inference emits a
`heavenzfire.event.v1` envelope with event name, timestamp, source, and
non-sensitive route/model metadata. Prompt and completion content are excluded.
Event transport failure does not invalidate a completed local inference.

The sink is the integration seam for the shared event bus/evidence ledger;
this module does not pretend to connect to a bus that is not configured.

## Validation

Run the offline tests (no Ollama server or network required):

```bash
python -m unittest discover -s tests -p 'test_ollama_node.py' -v
```

Health reports the configured model inventory. A healthy HTTP server without
the configured model is not reported as model-ready. This component does not
pull models, execute tools, or claim that model output is safe or correct.
