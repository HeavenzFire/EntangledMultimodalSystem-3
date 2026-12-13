# Sophia Room — Zero-Telemetry Threat Model (Agent 7)
## Security invariants
1. Outbound network is denied unless an exact HTTP(S) origin and method are allowlisted with a reason.
2. Egress decisions are auditable; local JSONL records form a SHA-256 hash chain.
3. Camera/microphone acquisition occurs only after a user gesture invokes getUserMedia and browser permission succeeds.
4. Disconnect stops every acquired MediaStreamTrack and verifies readyState is ended.
5. This package implements no recorder, upload endpoint, or media persistence.
6. Vault data uses AES-256-GCM, scrypt key derivation, atomic writes and restrictive local file permissions.

## Assets and adversaries
Assets: live media streams, device/session metadata, vault contents, passphrase, audit integrity.
Adversaries: compromised dependency attempting telemetry; injected script attempting egress; untrusted local process reading files; leaked media stream; DNS rebinding/lookalike domains; host administrator or malware.

## Trust boundaries
| Boundary | Control | Residual risk |
|---|---|---|
| Browser APIs -> network | Default-deny endpoint wrappers for fetch, XHR, WebSocket, EventSource and sendBeacon | Does not cover service workers, native extensions, browser internals, forms, navigations, images/scripts or alternate APIs |
| Node app -> network | Fetch guard and explicit egress policy | Not an OS firewall; raw sockets, child processes and native modules can bypass |
| UI -> camera/mic | Browser permission prompt and MediaGuardian lifecycle | Browser/OS permission state remains authoritative |
| App -> disk | AES-256-GCM, scrypt, atomic rename, restrictive permissions | Admin access, malware, keylogging, memory dumps, weak passphrases |
| Audit -> reviewer | SHA-256 hash chain and offline verifier | Attacker able to rewrite the whole ledger can recompute it; export signed checkpoints to an independent trust anchor |

## Required deployment hardening (not implemented by this library)
- Apply Windows Defender Firewall outbound deny rules to the room process/runtime; explicitly permit only justified destinations. Validate DNS and resolved-IP behavior.
- Run under a dedicated low-privilege OS account; restrict child-process creation.
- Set restrictive CSP; use connect-src 'self' and add exact origins only after review. Self-host scripts, fonts and assets; no analytics or third-party tags.
- Disable service-worker registration unless reviewed.
- Inspect browser Network panel and OS-level connection telemetry during acceptance tests; compare observed destinations with allowlist.
- Keep passphrases outside source/config; prefer OS-backed secret storage or user-entered passphrases.
- Keep audit logs local and sensitive. Rotate/export signed checkpoints only with explicit approval.

## Media lifecycle
- Call start({audio, video}) only from a user-initiated UI event.
- getUserMedia is the permission boundary; no permission bypass is attempted.
- On disconnect, await disconnect() and require {verified: true}.
- No MediaRecorder, media file sink, upload, or background capture is implemented.
- Page unload should stop tracks synchronously as best effort; explicit stop verification remains acceptance criterion.

## Non-goals / honest claims
- This package does not prove machine-wide zero telemetry or OS-wide network silence.
- It does not encrypt arbitrary browser storage or the entire disk.
- It cannot protect against a compromised browser, kernel, administrator, malicious extension or physical access.
- Passing unit tests proves only tested contracts, not complete production security.

## Windows-specific storage caveat
Node.js file mode flags are not a substitute for a Windows NTFS discretionary ACL. Before production use on Windows, explicitly restrict the vault directory and file with icacls to the dedicated user/service identity, and verify the resulting ACL. The library requests restrictive modes where supported but does not silently change account ACLs.

[executed on device: ZDH (abdeb9bd-0f47-4f7f-bb39-37b9c1f443b5)]