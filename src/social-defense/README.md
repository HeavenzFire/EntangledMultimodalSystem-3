# Agent 56 — Social-Engineering Defense

Local-first, deterministic triage for manipulation and impersonation signals. Includes explainable scoring, authority verification against an operator-maintained trust registry, human escalation routing, and a tamper-evident JSONL incident ledger.

## Security properties and limits
- A display name, title, signature, urgency, or claimed affiliation is never proof of identity.
- Authority is verified only when identity/role/organization, observed sender address, and approved channel match a registry populated through a separately authenticated process.
- Contradicted authority claims force human escalation. High-risk cases route to the designated human owner (default Zach). This library never sends messages, transfers funds, blocks accounts, or executes sender instructions.
- Scores are deterministic triage heuristics, not proof or a trained classifier. False positives and false negatives are possible.
- Do not persist raw message bodies, credentials, MFA codes, tokens, recovery phrases, or payment details.
- Hash chaining detects many edits/deletions but is not a digital signature, trusted timestamp, remote backup, or protection against an attacker who can rewrite the whole ledger and recompute it.
- This module does not inspect URLs, detonate attachments, query identity providers, validate cryptographic signatures, or contact Zach.

## Example
Run from repository root:
\`\`\`python
from src.social_defense.engine import SocialDefenseEngine
from src.social_defense.models import MessageContext
result = SocialDefenseEngine().analyze(MessageContext(
    text="Urgent: send your MFA code. Keep this secret.",
    claimed_role="CFO", claimed_organization="Example Org"))
print(result.to_dict())
\`\`\`

## Tests
\`python -m unittest discover -s tests -p 'test_social_defense.py' -v\`

## Production hardening
1. Populate/review the trust registry out-of-band; require dual control for registry changes.
2. Protect ledger storage with OS ACLs, encryption, backup, and retention controls. Periodically anchor ledger heads in a separately controlled system.
3. Add authenticated upstream evidence (SPF/DKIM/DMARC, signed messages, IdP assurance); do not trust display headers.
4. Calibrate against a labeled, privacy-reviewed corpus; measure precision, recall, false-positive rate, and escalation latency before enforcement.
5. Record human dispositions; never auto-delete or auto-forward suspected messages.
