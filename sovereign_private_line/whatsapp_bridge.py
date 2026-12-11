#!/usr/bin/env python3
"""OPTIONAL outer door. Disabled unless WHATSAPP_BRIDGE=1.

Meta sees the WhatsApp leg; the private line (server.py) needs none of
this. Implements the documented Cloud API calling shape: subscribe the
app to the `calls` webhook field; a user-initiated call arrives as a
connect webhook carrying an SDP offer; answer with pre_accept then accept
(complete SDP each time) via POST /<PHONE_NUMBER_ID>/calls within ~30-60s.
Media is WebRTC/Opus and must terminate in his own software. Business-
initiated calls need user permission, are billed per 6-second pulse, and
are unavailable in the US. Credentials come from his environment only.
"""
import json, os, urllib.request
ENABLED = os.environ.get("WHATSAPP_BRIDGE") == "1"
GRAPH = os.environ.get("WHATSAPP_GRAPH", "https://graph.facebook.com/v21.0")

def call_action(action, call_id, sdp=None):
    if not ENABLED:
        raise RuntimeError("WhatsApp bridge disabled by default. The private line is the core.")
    phone_id = os.environ["WHATSAPP_PHONE_NUMBER_ID"]
    token = os.environ["WHATSAPP_ACCESS_TOKEN"]
    body = {"messaging_product": "whatsapp", "call_id": call_id, "action": action}
    if sdp:
        body["session"] = {"sdp_type": "answer", "sdp": sdp}
    req = urllib.request.Request(f"{GRAPH}/{phone_id}/calls",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + token})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())

def parse_call_webhook(payload):
    """Return (event, call_id, sdp_offer) from a calls webhook, else Nones."""
    try:
        change = payload["entry"][0]["changes"][0]["value"]
        call = change["calls"][0]
        return call.get("event"), call.get("id"), (call.get("session") or {}).get("sdp")
    except (KeyError, IndexError, TypeError):
        return None, None, None
