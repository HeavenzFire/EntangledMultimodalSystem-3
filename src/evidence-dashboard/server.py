"""Local-only read API and static UI server; no outbound network calls."""
import argparse, json, os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from .ledger import EvidenceLedger
HERE=Path(__file__).resolve().parent

def handler_for(ledger):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,directory=str(HERE/"ui"),**kwargs)
        def respond(self,value,status=200):
            body=json.dumps(value,ensure_ascii=False,allow_nan=False).encode()
            self.send_response(status); self.send_header("Content-Type","application/json; charset=utf-8")
            self.send_header("Content-Length",str(len(body))); self.send_header("Cache-Control","no-store")
            self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            parsed=urlparse(self.path); params=parse_qs(parsed.query)
            if parsed.path=="/api/health": return self.respond({"ok":True,"chain":ledger.verify_chain()})
            if parsed.path=="/api/components": return self.respond({"components":ledger.components(),"chain":ledger.verify_chain()})
            if parsed.path=="/api/evidence":
                return self.respond({"evidence":ledger.list_evidence(params.get("component_id",[None])[0],params.get("limit",["500"])[0])})
            if parsed.path=="/api/history":
                component=params.get("component_id",[None])[0]
                if not component: return self.respond({"error":"component_id is required"},400)
                return self.respond({"history":ledger.history(component)})
            return super().do_GET()
    return Handler

def main():
    parser=argparse.ArgumentParser(description="Run Agent 29 locally")
    parser.add_argument("--db",default=os.environ.get("HF_EVIDENCE_DB","data/evidence.sqlite3"))
    parser.add_argument("--host",default="127.0.0.1"); parser.add_argument("--port",type=int,default=8765)
    args=parser.parse_args()
    if args.host not in {"127.0.0.1","localhost","::1"}: parser.error("Loopback binding only.")
    ledger=EvidenceLedger(args.db)
    server=ThreadingHTTPServer((args.host,args.port),handler_for(ledger))
    print(f"Agent 29 Evidence Dashboard: http://{args.host}:{args.port}")
    print(f"Evidence database: {Path(args.db).resolve()}")
    server.serve_forever()
if __name__=="__main__": main()
