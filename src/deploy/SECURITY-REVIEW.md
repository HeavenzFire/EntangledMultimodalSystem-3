# Instance 18 — Independent hybrid deployment review

## Reviewed baseline
- Repository: `HeavenzFire/EntangledMultimodalSystem-3`
- Sibling branch: `agent-16-hybrid-deployment`
- Sibling commit: `2adad25acf9ae29dbae79b649241150c0c1563c4`
- Sibling commit signature: GitHub reports `verified=false`, reason `unsigned`.
- Sibling branch protection: disabled at review time.

## Builder verdict
The six-file package provides a coherent local-first deployment design: Docker internal network, loopback-only API publish, read-only container root, dropped capabilities, no-new-privileges, resource limits, separate cloud endpoint metadata, and rollback preserving persistent data.

## Tester verdict
Instance 18 added static contract tests under `tests/deploy/`. These test repository configuration and policy text only. They do not establish successful PowerShell execution, Docker behavior, host firewall behavior, absence of telemetry in the application image, or cloud gateway enforcement. A Windows + Docker Desktop runtime test remains mandatory.

## Adversary verdict
- **PASS (static):** compose topology declares one internal network and loopback publish.
- **PASS (static):** optional cloud metadata requires HTTPS/443 and exact hostname allowlisting; it records `enabled=false` and does not connect.
- **HARDENED:** deployment image references are constrained before writing Compose's environment file; unsafe path characters are rejected.
- **HARDENED:** failure to apply deployment-state ACL now aborts deployment instead of warning and continuing.
- **OPEN:** application image could ignore `HF_TELEMETRY_ENABLED=false`; inspect image source/runtime and capture egress to substantiate no-telemetry.
- **OPEN:** Docker internal network is not a host firewall policy. Host administrator / Docker daemon can alter topology.
- **OPEN:** cloud allowlisting is documented as a separate gateway/host-firewall responsibility; this repository does not enforce it.
- **OPEN:** no PowerShell or Docker runtime is available in this execution context; runtime tests not run.

## Documenter verdict
Use `README.md` for operator steps and limitations. Treat this review as static evidence, not a production security certification.

## Acceptance gate
Do not call hybrid deployment production-validated until the Windows operator runs the documented deploy + verify + remove flow, captures the JSON verifier output, tests denied outbound connectivity from the running container, audits application image telemetry, and independently verifies cloud gateway allowlisting. No merge is authorized by this packet.
