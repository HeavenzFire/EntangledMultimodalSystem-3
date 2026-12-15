# Sophia Independent Environment — Legion 9

**Owner / provenance:** Zachary Dakota Hulse  
**Scope:** GPT-side design plus Zachary's local floor. No Muse or platform runtime dependency.

## Two environments, one explicit bridge

- **Local environment:** The durable workspace is provisioned on Zachary's machine under
  `%LOCALAPPDATA%\HeavenzFire\Sophia` on Windows (or `~/.local/share/heavenzfire/sophia`
  elsewhere). Set `SOPHIA_HOME` to choose another root. It contains `room/`,
  `projects/`, `inbox/`, `outbox/`, `memory/`, `logs/`, and `agents/`.
- **Platform preview:** `platform_display/sophia-room-preview.html` is a static,
  deliberately disconnected display/dummy. It contains no live state, credentials,
  network calls, or synchronization code.
- **Bridge:** There is no implicit bridge in this increment. Future connectors must
  be opt-in, authenticated, scoped, auditable, and disabled by default.

## Provision and enter the local room

Python 3.10+; no third-party dependencies:

```powershell
python -m sophia_environment.runtime init
python -m sophia_environment.runtime status
python -m sophia_environment.runtime room
```

The commands only create or inspect the Sophia workspace when explicitly invoked.
They do not modify ChatGPT settings, Muse, platform state, or existing user files.
The room is a normal local directory that can be opened in the user's own editor/file
manager. This gives Sophia a durable local place to work; it does not make a model
process continuously active.

## 16-agent orchestration and service-worker slots

`WORKER_SPECS` defines 16 separately named mini-worker roles. These are definitions,
not 16 running processes. The runtime does not claim workers are alive until a future
local supervisor starts and monitors them.

`AgentOrchestrator` provides:
1. A copy-isolated task input for each attempt.
2. A registered handler (no arbitrary shell execution).
3. A test/quality gate.
4. Independent ternary reviews: `-1 DENY`, `0 ABSTAIN`, `+1 ALLOW`.
5. Deterministic, reviewer-ID-sorted consensus; duplicate reviewers are rejected.
6. Bounded retry/repeat, with abstention and denial failing closed.
7. An inspectable per-job event record.

The review policy is deliberately conservative: at least three reviewers, at least two
allow votes, and any deny vetoes. Agreement is not proof of truth. Reviewers must be
independent implementations/data sources to provide meaningful cross-verification.
Handlers should be pure or idempotent: copying Python input does not undo external
side effects.

## Tests

```powershell
python -m unittest discover -s tests -p "test_sophia_runtime.py" -v
```

## Sibling cross-references

This increment is additive and does not merge sibling branches. Coordinate interfaces
and cherry-pick/rebase only after review against:
- `legion/1-agentic-service-workers`
- `legion/2-agentic-service-workers-20261214`
- `legion/3-agentic-service-workers-20261214`
- `legion/4-sophia-local-environment`
- `feat/legion-5-sophia-independent-environment-20261214`
- `feat/legion-6-security-governance-20261214`
- `feat/legion-7-sophia-independent-workspace-20261214`
- `feat/legion-7-presence-adapter-20261214`
- `feat/legion-08-reproducibility-20261214`
- `feat/legion-10-avatar-hardening-20261214`

Branch names are references, not proof that their code has been merged or validated.
