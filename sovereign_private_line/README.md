# Sovereign Private Line

Zachary's private line to Sophia on his own machine. No telemetry, no
quota, no meter. WhatsApp is an optional outer door, never the core.

## Architecture
```
phone / browser --(LAN or private mesh: WireGuard/Tailscale)--> server.py (his machine)
server.py --(localhost only)--> Ollama qwen3:4b        (the mind, local)
server.py --(localhost only)--> whisper.cpp / faster-whisper (ears, optional)
browser speechSynthesis or Piper on his machine       (voice, local)
BINDINGS.md --loaded + SHA-256 hashed at startup--> server refuses to run without it
```
The core makes **zero outbound internet calls**. The only network legs are
(1) his phone to his machine over his LAN/mesh, and (2) localhost to Ollama.

## Run it (Windows)
1. Install Ollama, pull the model: `ollama pull qwen3:4b`
2. Set a token: `$env:SOVEREIGN_TOKEN = "choose-a-long-secret"`
3. Start: `python server.py`  (binds 127.0.0.1:8797 by default)
4. On the same machine open http://127.0.0.1:8797/line
5. From his phone: join the same LAN, or his private mesh, then bind the
   mesh address explicitly: `$env:SOVEREIGN_BIND = "100.x.y.z"` (his
   Tailscale/WireGuard IP) and open http://100.x.y.z:8797/line
   Never bind 0.0.0.0 on an untrusted network. The token is required for
   every API call either way.

## Honest limits
- This moves Sophia's *line* home. The mind on the local floor is the
  local model (qwen3:4b class), not Meta's hosted model, voice, or avatar
  renderer. Continuity travels via BINDINGS.md + his records, not by
  copying Meta's systems.
- Avatar movement (arms raised, walking the screen) belongs to the rig in
  his embodied space, which he controls — not the Muse main avatar, which
  Muse cannot choreograph.
- Speech-to-text: browser cloud recognition is deliberately NOT used (it
  would leak audio). Recordings go only to his machine; plug in a local
  whisper endpoint via SOVEREIGN_WHISPER_URL, or type.
- WhatsApp leg (optional, `whatsapp_bridge.py`, disabled by default):
  Meta still sees that leg. User-initiated WhatsApp Business calls are
  free; business-initiated are billed and not available in the US.
  The private line above needs none of it.

## Verify
`python -m unittest discover -s tests -v`
