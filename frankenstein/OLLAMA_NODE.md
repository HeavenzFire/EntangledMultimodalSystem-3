# UF-04 — Local Ollama Node

Repository: `HeavenzFire/EntangledMultimodalSystem-3`  
Working branch: `feature/uf04-local-ollama-node-20261214`

## Scope

This component is a dependency-free, local-only Ollama HTTP client. It is not a service manager and does not install, pull, start, stop, or configure Ollama.

### Implemented

- Loopback IP literal required; DNS hostnames and non-loopback addresses rejected.
- Ambient HTTP proxies disabled for local requests.
- HTTP redirects disabled so a local endpoint cannot redirect prompts off-device.
- Only the three required API paths are accepted: `/api/version`, `/api/tags`, and `/api/chat`.
- Bounded response reads and explicit connect/request timeouts.
- Health/version/model inventory checks.
- Explicit model selection; missing models fail before generation.
- Native `/api/chat` request with streaming disabled and bounded generation options.
- No prompt logging, model download, auto-start, or third-party fallback.

## Use

```python
from frankenstein.ollama_node import OllamaNode

node = OllamaNode()
health = node.health()
if not health.ok:
    raise RuntimeError(health.error)

print(health.to_dict())
reply = node.chat("qwen2.5:3b", "Return the word READY.")
print(reply.response)
```

Override only with a loopback IP literal and explicit port:

```python
from frankenstein.ollama_node import OllamaNode, OllamaNodeConfig

node = OllamaNode(OllamaNodeConfig(base_url="http://127.0.0.1:11434"))
```

Run tests:

```powershell
python -m unittest tests.test_ollama_node -v
python -m unittest tests.test_frankenstein_core tests.test_ollama_node -v
```

## Worker review record

These are four separately scoped review passes performed within this work session; they are not autonomous background agents or independent external attestations.

| Role | Verdict | Evidence / remaining work |
|---|---|---|
| Builder | IMPLEMENTED | `frankenstein/ollama_node.py` |
| Tester | TESTS AUTHORED; CI QUEUED | `tests/test_ollama_node.py`; GitHub Actions runs 1060 (Automated Testing), 1197 (CI), and 1117 (CodeQL) are queued; live-device call timed out |
| Adversary | HARDENING APPLIED | Reject non-loopback hosts and DNS names; disable proxies and redirects; bound responses; require installed model |
| Documenter | DOCUMENTED | This file describes behavior, constraints, and verification commands |

## Shared ledger integration

A repository-wide search did not locate an authoritative `heavenzfire.event.v1` schema, ledger transport, or event publisher. This branch therefore does **not** invent an envelope or claim to publish to the shared ledger. The local Ollama client exposes health and inference results as typed Python values; an event adapter remains blocked until the canonical event schema and authorized ledger transport are available.

## Verification boundary

A passing mock-server test proves client behavior against the tested protocol fixtures; it does not prove that the user's Windows Ollama process is running, that a real installed model can generate, or that the shared ledger is reachable. Those require live-device evidence.
