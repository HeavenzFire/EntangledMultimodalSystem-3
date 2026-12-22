"""Command-line interface for HeavenzFire release engineering."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from .engine import ReleaseError, SemanticVersion, build_changelog, build_manifest, canonical_json, classify_bump, git_commit_messages, rollback_plan, sign_manifest, verify_manifest, verify_signature

def parser():
    p=argparse.ArgumentParser(prog="hf-release")
    s=p.add_subparsers(dest="command",required=True)
    b=s.add_parser("bump"); b.add_argument("--current",required=True); b.add_argument("--from-ref",required=True); b.add_argument("--to-ref",default="HEAD"); b.add_argument("--root",type=Path,default=Path.cwd())
    c=s.add_parser("changelog"); c.add_argument("--version",required=True); c.add_argument("--from-ref",required=True); c.add_argument("--to-ref",default="HEAD"); c.add_argument("--root",type=Path,default=Path.cwd()); c.add_argument("--output",type=Path)
    m=s.add_parser("manifest"); m.add_argument("--version",required=True); m.add_argument("--commit",required=True); m.add_argument("--root",type=Path,default=Path.cwd()); m.add_argument("--output",type=Path,default=Path("release-manifest.json")); m.add_argument("artifacts",nargs="+")
    v=s.add_parser("verify"); v.add_argument("--manifest",type=Path,required=True); v.add_argument("--root",type=Path,default=Path.cwd()); v.add_argument("--public-key",type=Path); v.add_argument("--signature",type=Path)
    g=s.add_parser("sign"); g.add_argument("--manifest",type=Path,required=True); g.add_argument("--private-key",type=Path,required=True); g.add_argument("--signature",type=Path,required=True)
    r=s.add_parser("rollback-plan"); r.add_argument("--previous-tag",required=True); r.add_argument("--failed-tag",required=True); r.add_argument("--database-migrations",choices=["none","backward-compatible","reversible","irreversible"],required=True); r.add_argument("--output",type=Path)
    return p

def main(argv=None):
    a=parser().parse_args(argv)
    try:
        if a.command=="bump":
            messages=git_commit_messages(a.root,a.from_ref,a.to_ref); level=classify_bump(messages)
            if level=="none": print("No SemVer-impacting Conventional Commits found.",file=sys.stderr); return 2
            print(a.current and SemanticVersion.parse(a.current).bump(level))
        elif a.command=="changelog":
            value=build_changelog(git_commit_messages(a.root,a.from_ref,a.to_ref),a.version)
            if a.output: a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(value,encoding="utf-8")
            else: print(value,end="")
        elif a.command=="manifest":
            value=build_manifest(a.root,[Path(x) for x in a.artifacts],a.version,a.commit)
            a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_bytes(canonical_json(value)); print(a.output)
        elif a.command=="verify":
            value=json.loads(a.manifest.read_text(encoding="utf-8")); errors=verify_manifest(a.root,value)
            if a.public_key or a.signature:
                if not (a.public_key and a.signature): raise ReleaseError("Both public key and signature are required.")
                verify_signature(a.manifest,a.public_key,a.signature)
            if errors:
                print("\\n".join(errors),file=sys.stderr); return 1
            print("PASS: manifest artifacts verified")
        elif a.command=="sign": sign_manifest(a.manifest,a.private_key,a.signature); print(a.signature)
        elif a.command=="rollback-plan":
            value=rollback_plan(a.previous_tag,a.failed_tag,a.database_migrations)
            if a.output: a.output.write_text(value,encoding="utf-8")
            else: print(value,end="")
        return 0
    except (ReleaseError,OSError,ValueError,json.JSONDecodeError) as e:
        print(f"release error: {e}",file=sys.stderr); return 1

if __name__=="__main__": raise SystemExit(main())
