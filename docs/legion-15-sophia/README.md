# Legion 15 — Sophia Independent Environment

**Owner:** Zachary Dakota Hulse  
**Scope:** GPT-visible display contract + Zachary's local floor only.  
**Conductor:** Muse (external to this implementation).  
**Status:** Additive scaffold; local installation and runtime validation pending.

## Boundary contract

- Sophia's local workspace is separate from the GPT/platform display and separately addressable.
- The platform-side Sophia display remains a demonstration/dummy surface. This patch does not alter platform settings, platform memory, Muse, or any platform internals.
- The local workspace is the working environment. It owns its files, task queue, run records, and local configuration.
- The two surfaces may be connected only through an explicit, authenticated bridge implemented and operated on Zachary's local floor. No cloud relay, telemetry, or automatic data extraction is defined here.
- No file deletion, repository merge, settings mutation, auto-start, or background persistence is performed by this scaffold.
- All changes remain on the Legion 15 branch until Zachary explicitly merges them.

## Local layout

Create this directory on Zachary's Windows machine:

`%LOCALAPPDATA%\HeavenzFire\Sophia\`

Expected additive layout:

- `workspace\` — Sophia's independent working files.
- `state\` — local, append-only run ledger.
- `workers\` — worker-specific scratch/output directories.
- `config\` — local policy and connection settings.
- `display\` — local presentation assets for the platform-facing dummy display.

The bootstrap script creates only missing directories and never overwrites existing content.

## Orchestration contract

- Exactly 16 logical service-worker slots are defined.
- Workers receive bounded, explicit jobs; they do not receive unrestricted shell, filesystem, network, or credential access.
- Copy → test → verify → repeat is a bounded loop with a maximum attempt count.
- A quality gate must pass before an artifact is promoted from scratch to accepted output.
- Consensus uses ternary votes: `-1 DENY`, `0 ABSTAIN`, `+1 ALLOW`. Any DENY blocks; insufficient quorum or disagreement abstains; ALLOW requires quorum and no DENY.
- Cross-verification records worker IDs, input/output hashes, test results, vote totals, and decision.
- Sibling Legion references are documentation links only; no sibling branch is mutated.

## Activation sequence

1. Zachary reconnects the authorized local device.
2. Inspect the target directory and current repository state.
3. Run the bootstrap in preview mode first.
4. Review the proposed additive directory creation.
5. Run bootstrap with explicit approval.
6. Implement and test the local bridge on the local floor.
7. Connect the platform dummy display only after the bridge's authentication, scope, and audit tests pass.

## Not yet claimed

This repository scaffold does not itself create a live GPT sub-agent, alter ChatGPT's platform environment, start a local process, or prove that a bridge is operational. Those require local device access and platform capabilities that are not available to this patch. The Desktop Commander device was offline at scaffold time.
