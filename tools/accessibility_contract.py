#!/usr/bin/env python3
"""Small dependency-free HTML accessibility contract checker.

This catches common structural defects. It is not a WCAG/axe replacement.
Usage: python tools/accessibility_contract.py path/to/page.html
"""
from __future__ import annotations
import sys
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
INTERACTIVE = {"button", "input", "select", "textarea"}
class Audit(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.errors=[]; self.ids=Counter(); self.stack=[]; self.lang=False; self.title=False
        self.h1=0; self.last_heading=0; self.labels=set(); self.label_targets=[]; self.controls=[]
    def handle_starttag(self, tag, attrs):
        a=dict(attrs); self._start(tag,a)
    def handle_startendtag(self, tag, attrs):
        self._start(tag,dict(attrs))
    def _start(self, tag,a):
        if a.get("id"): self.ids[a["id"]]+=1
        if tag=="html" and a.get("lang"): self.lang=True
        if tag=="title": self.title=True
        if tag=="label" and a.get("for"): self.labels.add(a["for"])
        if tag in INTERACTIVE:
            if tag=="button":
                named=bool((a.get("aria-label") or "").strip() or a.get("aria-labelledby") or a.get("title"))
                self.controls.append((tag,a,named))
            elif tag=="input" and a.get("type") in {"hidden","submit","button","reset","image"}:
                self.controls.append((tag,a,bool(a.get("aria-label") or a.get("aria-labelledby") or a.get("title") or a.get("value"))))
            else: self.controls.append((tag,a,bool(a.get("aria-label") or a.get("aria-labelledby") or a.get("title"))))
        if tag=="img" and "alt" not in a: self.errors.append("img missing alt attribute")
        if tag in {"a","button"} and a.get("tabindex","").strip().startswith("-") and tag=="a" and a.get("href"):
            self.errors.append("link removed from tab order with negative tabindex")
        if tag=="a" and a.get("href") and not (a.get("aria-label") or a.get("aria-labelledby") or a.get("title")):
            self.stack.append(("link-text",tag))
        if tag.startswith("h") and len(tag)==2 and tag[1].isdigit():
            level=int(tag[1])
            if level==1: self.h1+=1
            if self.last_heading and level>self.last_heading+1: self.errors.append(f"heading level jumps from h{self.last_heading} to h{level}")
            self.last_heading=level
        if tag not in VOID: self.stack.append((tag,tag))
    def handle_endtag(self,tag):
        for i in range(len(self.stack)-1,-1,-1):
            if self.stack[i][0]==tag: self.stack=self.stack[:i]; break
    def handle_data(self,data):
        if data.strip() and self.stack and self.stack[-1][0]=="link-text":
            self.stack.pop()
    def finish(self):
        if not self.lang: self.errors.append("html element missing lang")
        if not self.title: self.errors.append("missing title element")
        if self.h1!=1: self.errors.append(f"expected exactly one h1, found {self.h1}")
        for ident,count in self.ids.items():
            if count>1: self.errors.append(f"duplicate id: {ident}")
        for tag,a,named in self.controls:
            ident=a.get("id")
            if not named and not (ident and ident in self.labels):
                self.errors.append(f"{tag} missing accessible name/associated label")
        return self.errors

def audit(source: str):
    parser=Audit(); parser.feed(source); return parser.finish()

def main(argv):
    if len(argv)!=2:
        print("usage: python tools/accessibility_contract.py path/to/page.html",file=sys.stderr); return 2
    path=Path(argv[1])
    errors=audit(path.read_text(encoding="utf-8"))
    if errors:
        print("\n".join(f"FAIL: {e}" for e in errors)); return 1
    print("PASS: basic HTML accessibility contract (not a WCAG conformance result)"); return 0
if __name__=="__main__": raise SystemExit(main(sys.argv))
