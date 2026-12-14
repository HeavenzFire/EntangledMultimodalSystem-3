# UF-20 Accessibility — Unified Field

Status: implementation baseline and verification contract. This document does not claim WCAG conformance by itself.

## Mission and acceptance target

Accessibility is a safety and service requirement: people must be able to perceive, understand, navigate, and operate every supported workflow regardless of disability, device, input method, or network state. Target WCAG 2.2 Level AA for all user-facing web surfaces, plus the platform-specific requirements below. Do not gate emergency or protective workflows behind animation, color, audio, account state, or a single input modality.

## Required behavior

- Semantic structure: one descriptive page title; a logical heading hierarchy; landmarks; native buttons, links, inputs, tables, and dialogs before custom ARIA widgets.
- Keyboard: every action reachable and operable without a pointer; visible focus; logical focus order; no keyboard trap; Escape closes dismissible overlays; focus returns to the invoking control.
- Screen readers: accessible names and roles; labels programmatically associated with fields; errors identified in text and linked to fields; status updates announced without stealing focus; decorative images have empty alt; informative images have useful alt.
- Visual: text contrast >= 4.5:1 (>= 3:1 for large text); UI component and focus indicator contrast >= 3:1; content remains usable at 200% zoom and 320 CSS px width; no color-only meaning; reduced-motion preference honored.
- Pointer/touch: targets at least 24x24 CSS px or satisfy WCAG 2.2 spacing exceptions; do not require dragging where a single-pointer alternative is practical.
- Media: captions for prerecorded synchronized media; transcripts for meaningful audio; no autoplaying audio; controls have accessible names.
- Forms: persistent labels, instructions, required state, inline errors and a summary for multi-error forms; preserve entered values after validation errors.
- Timeouts and motion: warn before session expiry when possible and permit extension; avoid flashing content; respect prefers-reduced-motion.
- Resilience: essential read-only/help and protective flows must degrade gracefully offline; online-only actions disclose connectivity requirements and preserve user-entered data on failure.
- Privacy: accessibility telemetry is off by default; do not collect disability or assistive-technology usage data for conformance checks.

## Component-level definition of done

Every interactive component must document: semantic element/role, accessible name, keyboard interactions, focus entry/exit behavior, state announcements, error behavior, contrast and zoom behavior, and reduced-motion behavior. Custom widgets must follow the relevant WAI-ARIA Authoring Practices pattern. Prefer native HTML over custom roles.

## Verification gates

1. Automated: run the HTML contract checker and an axe-core (or equivalent) browser scan against every route/state. Automated checks are necessary, not sufficient.
2. Keyboard: complete every critical workflow using keyboard only; test focus visibility, order, traps, modal return, and skip navigation.
3. Assistive tech: manually test at minimum NVDA + Firefox/Chrome on Windows and VoiceOver + Safari on Apple platforms where supported; record platform/version and outcomes.
4. Visual: test 200% and 400% zoom, 320 CSS px reflow, forced-colors/high-contrast mode, contrast, and reduced motion.
5. Input: test touch target sizing and alternatives to dragging.
6. Resilience: test offline, reconnect, timeout, and failed submission; ensure status/error messages are announced and data is not silently lost.

Release gate: zero known critical/blocking accessibility defects in a protective or emergency flow; all other WCAG 2.2 AA failures must be fixed or documented with an owner, user impact, workaround, and due date. A passing static scan alone is never a conformance claim.

## Shared event ledger

Emit versioned events to `heavenzfire.event.v1` using the common envelope; do not create a private accessibility-only ledger. Suggested event types:
- `accessibility.audit.started`
- `accessibility.audit.completed`
- `accessibility.defect.opened`
- `accessibility.defect.resolved`
- `accessibility.manual_test.recorded`

Minimum payload fields: `component`, `route`, `standard` (WCAG 2.2 AA), `test_method`, `result`, `severity`, `evidence_ref`, `timestamp`, `actor`. Never put user content, personal health/disability data, credentials, or assistive-technology telemetry in ledger events. Emit only aggregate test evidence. Respect the existing shared envelope/schema; this proposal does not redefine it.

## Mini-worker responsibilities

- Builder: implement semantic controls, labels, keyboard/focus behavior, responsive layouts, contrast, and reduced-motion support.
- Tester: run static checks and the manual matrix; attach reproducible evidence and environment versions.
- Adversary: attempt keyboard traps, invisible focus, name/role/value omissions, zoom/reflow failures, color-only cues, timing loss, and offline data loss.
- Documenter: maintain route/component coverage, known issues, evidence references, and ledger event examples.

## Current limitation

Repository integration points and runtime UI were not discoverable during this pass. This baseline is additive and intentionally does not claim that existing screens have been audited or that the shared event envelope has been wired. Integrate the checker into the actual frontend test pipeline and run the manual matrix before release.
