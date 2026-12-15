# W05 — Seegool Maps
**Creator:** Zachary Dakota Hulse  
**Worker:** W05 — Maps  
**Branch:** `seegool/w05-maps-zachary-dakota-hulse`

## Phase 1 architecture

W05 is an offline-first geographic subsystem. The device is the default trust boundary: coordinates, GPS samples, search history, saved places, and route traces remain local unless the user explicitly approves a narrowly scoped share.

### Modules
- `core`: WGS84 coordinates, bounds, geometry validation, policy primitives.
- `adapters`: GeoJSON first; separately reviewed OpenStreetMap extract and MBTiles adapters.
- `storage`: content-addressed offline tile packs, local POI index, route graph store.
- `services`: local geocoder, routing, foreground location broker.
- `render`: UI-neutral map scene contract; renderer remains replaceable.
- `bridges`: typed, consent-aware worker interfaces.
- `ledger`: append-only evidence metadata; no raw coordinates by default.
- `tests`: core, adapters, privacy, and integration suites.

### Data flow
1. A user action requests a map, place search, route, or location.
2. A policy gate checks whether local data suffices and whether location permission is required.
3. Local indexes, tile packs, and routing data handle the request.
4. Missing data returns an explicit offline-unavailable result; there is no silent network fallback.
5. A user-approved share identifies recipient, purpose, fields, and expiry before release.
6. The ledger records decision metadata and content hashes, not raw location payloads.

### Data strategy
- Coordinates use WGS84 longitude/latitude with finite-value and range validation.
- GeoJSON follows RFC 7946.
- OpenStreetMap and other open data require attribution and license/ODbL review.
- MBTiles-compatible import/export is an adapter boundary; the internal tile manifest is versioned and hash-verified.
- Geocoding and routing engines are selected only after offline behavior, license, and benchmark review.

## Worker contracts
| Worker | W05 integration boundary |
|---|---|
| Search | Local place-search provider; remote query requires separate explicit consent. |
| Drive / Files | Import/export only user-selected map packs, GPX, GeoJSON, and route files; never scan folders. |
| Docs | Static map snapshot or explicitly approved live map reference; no implicit coordinate attachment. |
| Calendar | Resolve only an event location explicitly selected by the user; event contents remain with Calendar. |
| Browser | Open user-requested destinations; never inject coordinates or location headers. |
| Identity | Opaque local principal and authorization decisions; no identity attributes needed by Maps. |
| Sophia AI | Minimized place/route context only after user approval; AI output is advisory. |
| Privacy | Enforce consent, purpose, expiry, revocation; fail closed if policy is unavailable. |
| Continuity | Backup/restore encrypted packs and manifests; verify hashes before activation. |
| App Store | Signed, inspectable data packages; no tracking SDKs or paid map lock-in. |
| Payments-free tier | Essential maps, offline access, and core routing remain free. |

## Location policy
- Default: location unavailable to W05.
- Foreground location: request only after a user action requiring it.
- Background location: disabled by default.
- Sharing: show recipient, purpose, exact fields, and expiry; require affirmative approval.
- Network: location-bearing requests require a consent token scoped to recipient, purpose, fields, and expiry.
- Failure: deny or abstain; never silently use a remote provider.

## Proposed structure
```text
seegool/maps/
  README.md
  contracts/maps.ts
  core/coordinates.js
  core/privacy-policy.js
  core/consensus.js
  adapters/{geojson,osm,mbtiles}/
  storage/{tile-store,place-index,route-graph}/
  services/{geocoder,routing,location-broker}/
  bridges/{search,drive,docs,calendar,browser,identity,sophia,privacy,continuity}/
  ledger/event-schema/
  tests/{core,adapters,privacy,integration}/
  fixtures/
```

## Running the current core tests

The repository root does not currently declare ESM mode. On Node.js versions supporting the default-module-type flag, run:

```sh
node --experimental-default-type=module --test seegool/maps/tests/core.test.js
```

The tests are committed but have not been executed in this session; CI execution and compatibility with the repository's pinned Node runtime remain verification items.

## Phase 1 exit criteria
1. Stable coordinate, privacy, bridge, and consensus contracts.
2. Deterministic boundary, consent, and consensus tests.
3. GeoJSON import/export with malformed-input rejection.
4. Local-only place lookup and an in-memory test index.
5. Versioned tile-pack manifest and integrity verification.
6. Independent builder, tester, adversary, and documenter evidence before merge.

Phase 1 does not claim production navigation, global offline coverage, live traffic, or a finished renderer.

**Created for Seegool All-in-One Unified by Zachary Dakota Hulse.**