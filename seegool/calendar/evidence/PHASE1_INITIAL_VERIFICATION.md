# W07 Calendar — Phase 1 Evidence Record

**Creator:** Zachary Dakota Hulse  
**Worker:** W07 — Calendar  
**Branch:** seegool/w07-calendar-zachary-dakota-hulse  
**Evidence status:** NEEDS-EVIDENCE for merge

## Branch and implementation
- Dedicated branch was created from the repository default branch; no changes were made to main.
- Phase 1 architecture, worker-interface contract, ternary consensus protocol, Python package metadata, timezone-aware event domain, typed integration ports, and unit tests were added under seegool/calendar/.
- The branch and the committed domain/test files were fetched again after writes to verify their presence.

## Local test evidence
Command: python -m unittest discover -s tests -v

Result: 6 tests passed.
Coverage:
- winter timezone conversion;
- summer daylight-saving offset;
- rejection of nonexistent spring-forward wall time;
- distinction between ambiguous fall-back instants using fold;
- rejection of timezone-aware values in the local-wall-time fields;
- rejection of non-positive event duration.

The test run used an isolated local mirror of the committed domain and test source. It was not a GitHub Actions run.

## Outstanding verification
- No independent worker has reviewed or voted on this revision.
- CalDAV interoperability, iCalendar round-tripping, recurrence expansion, persistence, encryption integration, sync conflict resolution, reminders, and restore behavior are not implemented in Phase 1.
- No production-readiness claim is made.
- Merge remains blocked until independent evidence and AFFIRM votes are recorded on the same revision.
