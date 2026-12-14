# UF-22 — Legislation Prep

**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Workstream:** UF-22  
**Status:** Draft workflow specification; not a legal opinion, bill endorsement, or claim that a proposal is enacted law.  
**Mission constraint:** protect children and families; life over profit; reduce suffering.

## Purpose and scope

Create an auditable workflow for preparing, reviewing, and publishing legislative proposals. The workflow is jurisdiction-aware and issue-neutral until a proposal owner supplies a defined problem, jurisdiction, affected population, and desired outcome. It must never invent bill numbers, statutory text, legal authority, citations, fiscal estimates, or legislative status.

The first release is a records-and-review workflow. It does not automatically contact legislators, submit testimony, file petitions, or represent that counsel has approved a draft.

## Required inputs before drafting

1. Jurisdiction: country and, where applicable, state/territory/local authority.
2. Policy problem and documented baseline.
3. Intended beneficiaries and potentially burdened groups.
4. Desired measurable outcome and evaluation period.
5. Existing law and policy landscape, with official citations.
6. Implementation owner, enforcement mechanism, funding source, and operational capacity.
7. Privacy, civil-rights, accessibility, due-process, and child-safeguarding implications.
8. Named human policy owner and qualified legal reviewer.

If any essential input is missing, mark the proposal **blocked / needs evidence** rather than filling gaps with assumptions.

## Source hierarchy and evidence handling

Prefer primary, authoritative sources in this order:
- enacted statutes, official bill text, regulations, court opinions, official agency rules and datasets;
- official legislative records, committee reports, hearing transcripts, fiscal notes, and agency guidance;
- nonpartisan public research (e.g., Congressional Research Service), peer-reviewed research, and transparent evaluations;
- reputable secondary reporting for context only.

Every evidence item records title, issuing body/author, publication date, retrieval date, canonical URL or stable identifier, jurisdiction, source type, exact supporting passage/page/section, claim supported, limitations, and a content hash when a local copy is retained. Distinguish **primary source**, **secondary analysis**, **stakeholder position**, and **unverified assertion**. A URL alone is not evidence of the claim.

Use Congress.gov for federal bill text, summaries, actions, sponsors, and committee materials; GovInfo for official government publications and bill/publication collections; CRS reports for nonpartisan legislative-process and policy research. For state/local work, identify the official legislature, code, register, agency, and court sources for that jurisdiction. Confirm all current status against the official source immediately before publication.

## Draft package

Each proposal package must contain:
- one-page problem statement and theory of change;
- evidence register and source-quality notes;
- options analysis, including non-legislative alternatives and status quo;
- draft bill text with defined terms, scope, operative duties, exceptions, administration, enforcement, remedies, effective date, severability (if appropriate), and transition provisions;
- section-by-section explanation;
- implementation plan, responsible agencies, staffing, timeline, and cost assumptions;
- distributional and child/family impact assessment;
- privacy/data-minimization and security assessment;
- constitutional, statutory-conflict, federalism/preemption, due-process, equal-protection, accessibility, and civil-rights issue list as applicable;
- metrics, evaluation design, sunset/review provisions where appropriate;
- unresolved questions, dissenting views, and approval record.

Do not state that draft language is legally sufficient. Route formal statutory drafting and legal conclusions to the relevant Office of Legislative Counsel / qualified jurisdictional counsel.

## Required review gates

| Gate | Owner | Pass condition |
|---|---|---|
| G0 Scope | Builder | Jurisdiction, problem, affected groups, owner, and intended outcome recorded |
| G1 Evidence | Documenter | Material factual claims have traceable sources and limitations |
| G2 Draft | Builder | All required package sections present; placeholders explicit |
| G3 Adversarial | Adversary | Counterarguments, abuse cases, disparate impacts, loopholes, and failure modes recorded |
| G4 Safety & rights | Tester + human reviewer | Child safety, privacy, civil-rights, due-process, accessibility, and implementation risks assessed |
| G5 Verification | Tester | Schema, links/IDs, version history, and consistency checks pass |
| G6 Release | Human owner + legal reviewer | Explicit approval, jurisdictional review, and publication authorization recorded |

A failed gate blocks release. A human may accept a documented residual risk, but cannot silently override missing evidence or erase a dissent.

## Mini-worker responsibilities

- **Builder:** assemble proposal package, maintain stable identifiers, and make only source-backed edits.
- **Tester:** run structural, consistency, traceability, and regression checks; report reproducible results.
- **Adversary:** attempt to falsify claims, identify affected parties omitted from analysis, test loopholes and enforcement failure, and document strongest counterarguments.
- **Documenter:** maintain evidence register, source snapshots/hashes, change log, decision log, and provenance.

Mini-workers are workflow roles, not independent legal authorities. Human review remains mandatory.

## Shared ledger — heavenzfire.event.v1

Use the JSON Schema at `schemas/heavenzfire.event.v1.schema.json`. Events are append-only records. Corrections are new events that reference the prior event; do not rewrite history. Store no sensitive child/family personal data in the ledger. Use opaque artifact identifiers and access-controlled evidence storage. Do not put confidential legal advice, protected personal information, or credentials in event payloads.

Event types for UF-22: `proposal.created`, `evidence.added`, `claim.linked`, `draft.versioned`, `review.completed`, `risk.accepted`, `gate.blocked`, `gate.passed`, `release.authorized`, `correction.supersedes`.

Each event includes a unique event ID, schema version, UTC timestamp, actor role, workstream, event type, artifact reference, and optional evidence references and supersession pointer. Integrity hashes are computed over a documented canonical serialization by the ledger implementation; a hash field is not proof of authorship or truth.

## Verification and acceptance criteria

- Schema parses as JSON and declares JSON Schema Draft 2020-12.
- Required fields and enumerations are enforced by automated tests.
- Invalid timestamps, missing IDs, unknown event types, and malformed references fail validation.
- Events contain no child/family personal data; sensitive material stays in controlled storage.
- Every material claim in a release candidate links to at least one evidence record or is explicitly marked as an assumption/open question.
- Every legal-status statement is tied to an official, current jurisdictional source.
- All gates pass and human approvals are recorded before release.
- Tests run with Python's standard library: `python -m unittest discover -s tests -p "test_uf22_*.py" -v`.

## Known limitations / release blockers

- No specific policy subject or jurisdiction has yet been supplied; therefore no bill text or jurisdiction-specific legal analysis is asserted here.
- No actual legal review, fiscal score, stakeholder consultation, or impact study has been completed by this specification.
- The event contract provides structure, not tamper-proof storage, identity authentication, or access control. Those controls must be supplied by the host ledger.
- This workflow is not a substitute for qualified legal counsel or official legislative drafting services.

## Initial authoritative research entry points

- Congress.gov: https://www.congress.gov/
- GovInfo: https://www.govinfo.gov/
- CRS legislative research resources: https://www.congress.gov/crs-products
- U.S. Code: https://uscode.house.gov/

For a non-U.S. or state/local proposal, replace these with the jurisdiction's official primary sources before drafting.
