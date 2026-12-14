# Rights Takedown and Correction Workflow

This workflow applies to copyright, license, attribution, provenance, privacy,
and other rights claims affecting assets or dependencies.

1. **Receive** — create a case with `python -m rights.registry new-case`.
   Preserve the original request, timestamp, source URL, contact channel, and
   supplied evidence. Do not overwrite an existing case.
2. **Acknowledge and triage** — assign a human owner; record acknowledgement,
   affected paths/releases, jurisdiction if supplied, and a response deadline.
   Treat credible urgent claims as restricted pending review.
3. **Contain** — where there is a credible risk and authority to act, stop
   distribution/use of the disputed material, preserve a restricted evidence
   copy, and record the exact commit/release affected. Do not destroy evidence.
4. **Verify** — independently compare the claim with the upstream license,
   permission, attribution, contracts, and repository history. Ask for missing
   facts without publishing private claimant information.
5. **Decide** — record a reasoned decision: remove, replace, correct attribution,
   obtain permission, reject with evidence, or request more information.
   A reviewer must not approve their own unsupported assertion.
6. **Correct** — update the asset/dependency record and affected notices;
   remove or replace unauthorized material; update checksums; rebuild and test.
   Preserve a link to the corrective commit and affected release identifiers.
7. **Notify** — send the requester a concise outcome and evidence of correction
   where appropriate. Record when and how notice was sent.
8. **Close and learn** — append the final decision and audit events to the case;
   add a regression test or CI rule preventing recurrence.

## Required case fields

The generated JSON intake record includes a case ID, case type, timestamp,
subject, source URL, reason, requester contact, triage decision, affected
paths, resolution, verification, notification, and audit events. Keep access
to claimant contact data restricted. Never put secrets or unnecessary personal
data into the public repository; use a private case system for sensitive
material and commit only a redacted case reference.

## Service targets

- Acknowledge within two business days.
- Triage credible high-risk claims promptly and restrict distribution while
  facts are checked.
- Record a reasoned decision and corrective action; do not promise a fixed
  legal outcome before review.

These are operational targets, not a substitute for applicable law or counsel.
