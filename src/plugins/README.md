# HeavenzFire Plugin SDK (Agent 31)

Dependency-free policy and trust layer for Node.js 18+. The host verifies Ed25519-signed manifests, binds each manifest to a SHA-256 artifact digest, applies deny-by-default capability grants, validates bounded quotas, enforces input/output/concurrency limits, re-checks grants on every invocation, and emits structured audit events.

## Security boundary

This package deliberately does **not** pretend that `node:vm`, worker threads, or a child process by itself is a secure sandbox. `PluginHost` refuses to start unless the caller supplies an executor that identifies an OS-isolation boundary and declares enforcement of CPU, memory, and wall-time quotas. The SDK does not ship a universal OS sandbox because primitives differ across Linux, Windows, and macOS. A production executor must independently verify the plugin bytes against `artifactSha256` before loading, use a separately configured OS/container sandbox (for example, locked-down Linux namespaces/seccomp/cgroups or an equivalently restrictive platform facility), mount only the verified artifact read-only, expose only brokered capability RPC, remove ambient credentials/network access, and enforce all declared limits. The executor declaration is an integration contract, not proof; independently audit the implementation.

## Manifest envelope

```js
{
  manifest: {
    id: 'org.example.weather',
    version: '1.0.0',
    entrypoint: 'dist/index.cjs',
    artifactSha256: '<64 lowercase hexadecimal SHA-256 characters>',
    capabilities: ['network:https'],
    quotas: { cpuMs: 500, memoryMb: 64, wallTimeMs: 1500 }
  },
  keyId: 'release-key-2026',
  signature: '<base64 Ed25519 signature over canonical manifest>'
}
```

Sign with `signManifest(manifest, privateKey)` and trust public keys by key ID. Signatures cover the complete canonicalized manifest, including the artifact digest. The executor must hash the actual artifact bytes and compare them to the signed digest before loading. Never ship private signing keys with plugins.

## Capability model

Capabilities are exact-match strings. A manifest request is not consent: the operator must separately grant every requested capability. Grants are re-checked on every invocation; revocation therefore blocks subsequent invocations. Revoking access for already-running work requires the executor's capability broker to support live revocation or process termination. Do not pass raw host handles to plugins.

## API

```js
const { PluginHost } = require('./index.cjs');
const { signManifest } = require('./manifest.cjs');
const host = new PluginHost({ trustedKeys, grants, executor, audit });
host.install(signedEnvelope);
const result = await host.invoke('org.example.weather', { city: 'Austin' });
host.revoke('org.example.weather', 'network:https');
```

No network calls, telemetry, automatic installation, or third-party runtime dependencies are performed by this SDK.
