# Agent 16 — Hybrid Deployment (Local-first)

**Scope:** deployment plan and operator scripts only. This package does not install software, create accounts, purchase infrastructure, deploy a cloud resource, or change machine-wide firewall defaults.

## Security contract

- **Local is the default.** The core container is attached only to a Docker network marked `internal: true`, with its API published only on `127.0.0.1`.
- **Container egress is denied by topology.** The internal Docker network has no external route. Do not attach the core container to another network or use host networking.
- **No telemetry by deployment design.** The package sends no metrics, analytics, crash reports, or deployment pings. `HF_TELEMETRY_ENABLED=false` is passed as a configuration contract; the selected application image must independently honor it. Audit the image before calling the full system zero-telemetry.
- **Cloud is opt-in and separate.** `configure-cloud.ps1` validates and records an HTTPS endpoint only. It does not deploy a cloud service, store credentials, or open egress. The operator must place a separately reviewed gateway behind an explicit hostname allowlist. Never attach the local core to the cloud network.
- **No secrets in Git.** Keep tokens in process environment or a secret manager; never put them in `.env`, JSON, logs, or this repository.

## Layout

- `compose.yaml` — isolated local core container; requires an already-built, reviewed image.
- `deploy-local.ps1` — validates prerequisites, writes a local-only environment file, starts the core, and checks isolation.
- `verify.ps1` — independently inspects the running container, network, and published bind address.
- `configure-cloud.ps1` — validates an optional remote HTTPS endpoint and writes non-secret endpoint metadata.
- `remove-local.ps1` — stops/removes the container while preserving the local data directory.

## Local deployment (Windows 11 / PowerShell 7+)

1. Install and start Docker Desktop yourself; this package does not install it.
2. Build or obtain the HeavenzFire core image and review its Dockerfile, dependencies, entrypoint, and telemetry behavior.
3. From the repository root, run:

```powershell
pwsh -NoProfile -File .\src\deploy\deploy-local.ps1 -Image 'heavenzfire/core:reviewed'
```

Optional settings:

```powershell
pwsh -NoProfile -File .\src\deploy\deploy-local.ps1 `
  -Image 'heavenzfire/core:reviewed' -Port 18990 -DataDirectory "$env:LOCALAPPDATA\HeavenzFire\data"
```

The service is reachable only from the same PC at `http://127.0.0.1:18990`. The image must listen on container port 8080. Change the compose port mapping only after reviewing the image's actual listener.

## Optional cloud endpoint

```powershell
pwsh -NoProfile -File .\src\deploy\configure-cloud.ps1 `
  -Endpoint 'https://inference.example.net' `
  -AllowedHost 'inference.example.net'
```

This produces `cloud-endpoint.json` under the local deployment state directory. It is configuration metadata, not a live connection. Credentials must be supplied separately at runtime. Enforce outbound DNS and TCP/443 allowlisting at the dedicated cloud gateway/host firewall; default-deny all other destinations. Do not enable a broad outbound allow rule. Cloud use must be approved by the operator and must not receive private data without explicit authorization.

## Verification and evidence

```powershell
pwsh -NoProfile -File .\src\deploy\verify.ps1
```

The verifier exits non-zero unless the container is running, its only attached network is internal, and its published port is loopback-only. It emits a JSON evidence object to stdout. This verifies Docker topology, **not** application-level telemetry, host compromise, cloud-provider behavior, or correctness of the application image.

## Rollback

```powershell
pwsh -NoProfile -File .\src\deploy\remove-local.ps1
```

This removes the container and compose network, but deliberately preserves data for operator-controlled backup or deletion.

## Threat model / limits

| Threat | Control | Residual limitation |
|---|---|---|
| Core container calls public internet | Docker internal network | Docker daemon/host administrator can change topology |
| LAN access to core API | Loopback-only published bind | Local users/processes on this PC can connect |
| Accidental cloud activation | Separate endpoint config script; no cloud service in compose | Application must not auto-discover or bypass this policy |
| Telemetry from application image | Disabled contract + image review requirement | Cannot prove zero telemetry from an opaque image |
| Secret leakage | No secrets accepted or persisted by these scripts | Runtime/application logs and operator environment remain in scope |

**Fail-closed rule:** if Docker cannot prove the expected network and bind settings, treat deployment as failed. Do not add a second network to “make it work.” Fix the image/runtime contract first.
