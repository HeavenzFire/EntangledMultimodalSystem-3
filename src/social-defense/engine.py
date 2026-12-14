"""Deterministic, explainable social-engineering signal analysis."""
from __future__ import annotations
import re, uuid
from .models import Analysis, Evidence, Finding, MessageContext, RiskLevel
from .verifier import AuthorityVerifier

_RULES=(
 ("urgency_pressure",12,"Artificial urgency or deadline pressure.",re.compile(r"\b(urgent|immediately|right now|within \d+ minutes|final warning|act now)\b",re.I)),
 ("secrecy_or_isolation",18,"Requests secrecy or avoidance of normal review.",re.compile(r"\b(do not tell|don't tell|keep this secret|between us|bypass (?:the )?(?:usual|normal) process)\b",re.I)),
 ("authority_pressure",10,"Uses authority or consequences to suppress scrutiny.",re.compile(r"\b(as your boss|i am (?:the )?(?:ceo|cfo|administrator)|you will be fired|disciplinary action)\b",re.I)),
 ("credential_harvesting",30,"Mentions passwords, MFA codes, recovery codes, or tokens.",re.compile(r"\b(password|passcode|mfa code|one[- ]time code|recovery code|session token|api key)\b",re.I)),
 ("payment_or_gift_card",25,"Requests money movement, gift cards, or changed payment details.",re.compile(r"\b(gift cards?|wire transfer|crypto wallet|change (?:the )?bank details|new account details|send payment)\b",re.I)),
 ("channel_switch",15,"Pushes the recipient to an unusual channel.",re.compile(r"\b(move|switch|continue) (?:this|the conversation) (?:to|on) (?:whatsapp|telegram|signal|personal email|text)\b",re.I)),
 ("link_action",8,"Pressures recipient to open a link or attachment.",re.compile(r"\b(click|open|download|sign in|verify your account)\b",re.I)),
 ("impersonation_claim",8,"Claims privileged identity or institutional authority.",re.compile(r"\b(i am|this is) (?:the )?(?:support team|security team|administrator|executive|ceo|police|government)\b",re.I)),
)
class SocialDefenseEngine:
    def __init__(self,verifier:AuthorityVerifier|None=None,*,escalation_threshold:int=35):
        if not 1<=escalation_threshold<=100: raise ValueError("threshold must be 1..100")
        self.verifier=verifier or AuthorityVerifier(); self.escalation_threshold=escalation_threshold
    def analyze(self,c:MessageContext,*,incident_id:str|None=None)->Analysis:
        f=[]
        for code,points,why,pattern in _RULES:
            if pattern.search(c.text or ""): f.append(Finding(code,points,why))
        if c.credential_request: f.append(Finding("structured_credential_request",35,"Metadata flags a credential request.","observed_metadata"))
        if c.external_payment_request: f.append(Finding("structured_payment_request",25,"Metadata flags an external payment request.","observed_metadata"))
        if c.expected_address and c.sender_address and c.expected_address.casefold()!=c.sender_address.casefold():
            f.append(Finding("sender_address_mismatch",30,"Observed sender differs from expected sender.","observed_metadata"))
        if c.expected_channel and c.channel and c.expected_channel.casefold()!=c.channel.casefold():
            f.append(Finding("channel_mismatch",15,"Observed channel differs from expected channel.","observed_metadata"))
        if c.links_present: f.append(Finding("link_present",4,"Link present; destination not evaluated.","observed_metadata"))
        if c.attachment_present: f.append(Finding("attachment_present",4,"Attachment present; content not evaluated.","observed_metadata"))
        authority,note=self.verifier.verify(c)
        if authority==Evidence.CONTRADICTED: f.append(Finding("authority_claim_contradicted",35,note,"trust_registry"))
        elif authority==Evidence.UNVERIFIED and (c.claimed_name or c.claimed_role or c.claimed_organization):
            f.append(Finding("authority_claim_unverified",12,note,"trust_registry"))
        score=min(100,sum(x.points for x in f))
        level=RiskLevel.CRITICAL if score>=70 else RiskLevel.HIGH if score>=40 else RiskLevel.GUARDED if score>=20 else RiskLevel.LOW
        escalation=score>=self.escalation_threshold or authority==Evidence.CONTRADICTED
        actions=["Do not disclose credentials, codes, secrets, or payment information.",
          "Verify sender through a known-good contact method, not details in the message.",
          "Preserve the original message and relevant headers."]
        if escalation: actions.append("Escalate to Zach / designated human incident owner before acting.")
        if c.links_present or c.attachment_present: actions.append("Do not open links or attachments until independently inspected.")
        if c.external_payment_request or any(x.code in ("payment_or_gift_card","structured_payment_request") for x in f):
            actions.append("Confirm payment instructions through a second, independently established channel.")
        return Analysis(incident_id or "AG56-"+uuid.uuid4().hex[:12].upper(),score,level,tuple(f),escalation,authority,tuple(dict.fromkeys(actions)))
