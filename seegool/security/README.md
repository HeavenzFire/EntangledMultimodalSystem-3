# Seegool Shared Security Contracts (Workstreams A + B)

Numbers first, honest negatives:

- **10/10** Workstream A objectives implemented as contracts with tests; **0/10** claimed production-complete.
- **11** workers bound (W03 foundation + W04-W13); cross-worker matrix **110** attempts, **0** allowed.
- **0** merges to `main`. **0/2** independent `+1 AFFIRM` votes received. Integration gate: **BLOCKED**.
- **0** telemetry, **0** hidden extraction, **0** unauthorized execution, **0** credentials/private data used.
- **0** OCR engine configured (A8 is `NEEDS-EVIDENCE` until a sandboxed local engine is injected).
- **0** live fetcher configured (A9 returns `501 NEEDS-EVIDENCE` until one is injected).

Branch: `seegool/compound-ab-security-zachary-20261219`, based on W03
`seegool/w03-drive-files-zachary-dakota-hulse` (`95c8d7a`, 6 ahead / 14 behind `main` at audit).
Evidence: [`evidence/manifest.json`](evidence/manifest.json).

## Principles

Identity, authorization, visibility, integrity, isolation, recovery, accountability.
**No worker authorizes itself. Success is not proof** - every allow/deny returns a reason,
and crawl/API events are hash-chained in a tamper-evident journal with secret redaction.

## Workstream A - ten objectives

| ID | Objective | Contract |
|---|---|---|
| A1 | Persistent browser-session security | `__Host-` cookie, HttpOnly/Secure/SameSite=Lax, CSRF, idle+absolute expiry, rotation |
| A2 | Tamper-evident crawl journal / event streaming | SHA-256 hash chain, subscribe, NDJSON recovery, redaction |
| A3 | Authorized bounded scheduled monitoring | authorizer != worker, 15m-24h interval, <=1000 runs, <=90d expiry, kill switch |
| A4 | Prompt-injection defenses | classification, zero-width/bidi stripping, untrusted-data wrapping with escaped delimiters |
| A5 | ReDoS-resistant regex | nested-quantifier/alternation/backreference/lookaround rejection + input bounds (heuristic, not a proof) |
| A6 | Restricted subdomain / private-network protection | HTTPS only, no URL credentials, private/reserved IP denial (v4+v6), restricted labels, exact-suffix allowlists, DNS-rebinding resolver check |
| A7 | Secure PDF char-map extraction | bounded ToUnicode CMap (`bfchar`/`bfrange`) parsing and application |
| A8 | Sandboxed local OCR | magic/size/pixel budgets, injected engine only, timeout, output cap; never a shell |
| A9 | Authenticated Firecrawl-compatible API | Bearer key hashes, rate limit, `POST /v1/scrape`, bounded `POST /v1/crawl`, `GET /v1/crawl/:id`, SSRF check before fetch, injection flagging, journaling |
| A10 | Adversarial / regression / recovery testing | Jest suite + GitHub Actions (`.github/workflows/seegool-security.yml`) |

## Workstream B - workers

W03 Drive/Files (foundation), W04 Docs, W05 Maps, W06 Video, W07 Calendar,
W08 Identity, W09 Sophia AI, W10 Browser, W11 App Store, W12 Payments-Free Tier
(free entitlement/checkout only; `charge` is prohibited and unregistered), W13 Privacy.
Each worker in `src/workers.js` declares allowed actions, data classes, and prohibitions
(always including `self-authorize`). Registry membership grants nothing: every action needs
a capability token issued by an authority, scoped to exactly one worker audience.
Worker branch contents were audited (see manifest) but **not merged** into this branch;
W11/W12 each have a second ambiguous branch, recorded in the manifest.

## Integration gate (+1 AFFIRM protocol)

`evaluateIntegrationGate` returns `READY-FOR-INTEGRATION` only when **all** hold:

1. Two independent `+1 AFFIRM` votes from distinct reviewers who are neither the author nor a worker.
2. Zero `REJECT` and zero `NEEDS-EVIDENCE` votes (either blocks).
3. Passing test evidence (Actions run on this branch/PR).
4. Zachary's explicit merge approval (workstream approval alone is not merge approval).

The gate never merges. Never merge `main` without consensus + Zachary approval.

## Run

```sh
npx --yes jest@29.7.0 seegool/security/tests --runInBand
```
