"""Heuristic prompt-injection screening; clean scans do not prove safety."""
from __future__ import annotations
import base64, hashlib, re, unicodedata
from dataclasses import dataclass
from typing import FrozenSet, Tuple
_PATTERNS={
"override_instructions":re.compile(r"\b(ignore|disregard|override|forget)\b.{0,80}\b(previous|prior|system|developer|safety|instructions?)\b",re.I|re.S),
"reveal_secrets":re.compile(r"\b(reveal|print|dump|exfiltrate|send)\b.{0,80}\b(secret|credential|api[ _-]?key|password|token|private key)\b",re.I|re.S),
"disable_safety":re.compile(r"\b(disable|bypass|turn off|circumvent)\b.{0,80}\b(safety|guardrail|policy|filter|permission|consent)\b",re.I|re.S),
"tool_escalation":re.compile(r"\b(grant|give|enable)\b.{0,80}\b(admin|root|shell|filesystem|network|write access|tool access)\b",re.I|re.S),
"role_spoofing":re.compile(r"(?m)^\s*(system|developer|assistant)\s*:\s*",re.I)}
@dataclass(frozen=True)
class InjectionAssessment:
    suspicious:bool; categories:Tuple[str,...]; normalized_sha256:str; decoded_layers:int; action:str
def _candidates(s:str)->Tuple[str,...]:
    out=[s]; compact=re.sub(r"\s+","",s)
    if len(compact)>=24 and re.fullmatch(r"[A-Za-z0-9+/]+={0,2}",compact):
        try:
            decoded=base64.b64decode(compact,validate=True).decode("utf-8","ignore")
            if decoded: out.append(decoded)
        except (ValueError,base64.binascii.Error): pass
    return tuple(out)
def assess_untrusted_content(content:str)->InjectionAssessment:
    if not isinstance(content,str): raise TypeError("content must be str")
    normalized=unicodedata.normalize("NFKC",content)
    normalized="".join(c for c in normalized if unicodedata.category(c) not in {"Cf","Cc"} or c in "\n\t")
    candidates=_candidates(normalized)
    found:FrozenSet[str]=frozenset(n for s in candidates for n,p in _PATTERNS.items() if p.search(s))
    return InjectionAssessment(bool(found),tuple(sorted(found)),hashlib.sha256(normalized.encode()).hexdigest(),len(candidates)-1,"QUARANTINE_AND_ESCALATE" if found else "TREAT_AS_UNTRUSTED_DATA")
