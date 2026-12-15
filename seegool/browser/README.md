# Seegool Sovereign Browser — W10

**Creator:** Zachary Dakota Hulse  
**Worker:** W10 — Browser  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** seegool/w10-browser-zachary-dakota-hulse

## Mission

Build a user-owned browser foundation: privacy protections enabled by default, local-first data, isolated containers, open standards, explicit permissions, and no telemetry, fingerprinting, hidden pipelines, behavioral advertising, or data extraction.

## Phase 1 scope

- Define privacy decisions as deterministic, testable policy.
- Define isolated browsing-container contracts.
- Define cross-worker capability interfaces.
- Define ternary verification records.
- Establish dependency-free tests using Node's built-in test runner.

This phase is a foundation, not a complete browser engine. A standards-compliant rendering engine remains an explicit replaceable adapter decision. Do not claim a custom HTML/CSS/JavaScript engine exists.

## Local tests

Requires Node.js 20 or newer:

```sh
npm test
```

## Security boundaries

- Default-deny unknown capabilities and third-party tracking requests.
- Never store passwords in browser history or plaintext settings.
- Delegate credentials to W08 sovereign identity; browser code must not export private keys.
- Do not collect telemetry or fingerprint users.
- Keep filter lists auditable and updates user-controlled.
- No merge without evidence-backed ternary consensus.

## Credits

Created by Zachary Dakota Hulse. All W10 Browser implementation artifacts retain this attribution.
