# Agent 60 — HeavenzFire Streaming Overlays

A dependency-free, loopback-only OBS/browser-source overlay and local control API. OBS, Streamlabs, or another browser-source host can load the local page without a platform SDK.

## Start

Requires Node.js 18 or newer. From the repository root:

    HF_STREAMING_TOKEN="replace-with-a-random-secret-of-at-least-32-bytes" node src/streaming/server.cjs

The service binds only to 127.0.0.1 (default port 8787) and serves the browser source at http://127.0.0.1:8787/overlay.html. Add that URL as an OBS Browser Source. The same process serves /overlay.css, /overlay.js, /health, /v1/state, and /v1/events. Do not expose the API on a LAN or public interface.

## Control API

POST /v1/state requires Authorization: Bearer HF_STREAMING_TOKEN and a JSON body. The token must be at least 32 bytes and is never returned by any endpoint. The request body is limited to 16 KiB.

Example payload:

    {
      "privacyMode": "balanced",
      "roomTitle": "HeavenzFire Room",
      "status": "LIVE",
      "scene": "Main",
      "viewerCount": 12,
      "music": {
        "title": "Example track",
        "artist": "Example artist",
        "rightsStatus": "licensed"
      }
    }

Privacy modes:
- strict (default): room title and status only.
- balanced: adds scene, viewer count, and rights-approved music metadata.
- full: adds category and start time; it still uses a strict field allowlist and never forwards arbitrary payload fields.

The API accepts no credentials, chat messages, email addresses, stream keys, private notes, viewer identities, or arbitrary URLs as overlay fields. Unknown keys are discarded. Text is control-character stripped, pattern-redacted for common emails, phone numbers, SSNs, URLs, and credential formats, then length-bounded. Pattern redaction is defense in depth, not a substitute for keeping sensitive material out of overlay fields.

## Rights-safe music display

Metadata display only: no audio playback, audio capture, lyrics, album art, embeds, or track downloads. rightsStatus must be one of cleared, licensed, public-domain, user-owned, unknown, or blocked. Metadata is displayed only for the first four. Missing, unknown, or blocked rights status suppresses title and artist and displays a rights-not-verified notice. This is a conservative display gate, not a legal determination; the operator must retain underlying license/permission evidence.

## Security boundaries

- Binds only to loopback; non-loopback bind requests are rejected.
- Write API is disabled unless HF_STREAMING_TOKEN is configured.
- Bearer token comparison uses constant-time equality after equal-length validation.
- No CORS headers; supplied browser origins must be loopback origins.
- No persistence, telemetry, third-party requests, external fonts, images, or media.
- Browser overlay uses textContent, a restrictive CSP, no-referrer policy, and no media or image sources.
- SSE subscriber count and queued response size are bounded.
- Loopback is not an OS security boundary. Protect the token and do not port-forward this service. A local malicious process running as the same user can generally access loopback services.

## Tests

    node --test src/streaming/server.test.cjs

Tests cover redaction, rights gating, allowlisting, auth failure, loopback binding, browser-source headers, origin checks, content type, request size, live SSE delivery, and content-level redaction.

## Explicit integration limits

This initial module does not implement an OBS WebSocket client, platform authentication, chat ingestion, automatic metadata providers, or an external streaming platform connector. It provides the local browser overlay and a token-protected local state API; those additional integrations must be added as separately permissioned adapters.
