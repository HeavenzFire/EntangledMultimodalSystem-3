# HeavenzFire Services — Free-First Public-Benefit Packaging

**Owner:** Zachary Dakota Hulse  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Policy:** Free access for people without capital; paid services for customers with substantial resources.

## 1. Non-negotiable service principles

- No advertisements.
- No data extraction, data brokerage, or sale of user data.
- No telemetry or phone-home behavior in the local-first core.
- No forced cloud account, subscription, or online dependency for core local operation.
- No artificial degradation of the free core to pressure upgrades.
- No deletion or migration of user-owned data without explicit authorization.
- Users retain control of their local data, keys, exports, and runtime.

## 2. Access model

### Community access — $0

The core, documented self-hosted edition is available at no charge to people and community groups who lack capital. Core functionality must not be withheld solely because a user cannot pay. Provide source, reproducible build instructions, local setup guidance, and portable export formats.

### Sustaining customers — paid by capacity and service

Organizations and customers with substantial resources may pay for optional services that create real operating cost or value:

- Installation, migration, and local deployment assistance.
- Integration engineering and custom adapters.
- Training, accessibility work, and support.
- Audited maintenance, security response, and service-level commitments.
- Dedicated capacity or managed infrastructure only when explicitly requested.

Use transparent quotes and a published scope. Offer sliding-scale, nonprofit, public-interest, and hardship terms. Do not sell access to personal data, user attention, or privileged surveillance.

## 3. Cross-subsidy

Revenue from paid implementation and support contracts may fund community maintenance, accessibility, documentation, security audits, and free deployments. Publish a periodic plain-language accounting of community work funded, without exposing customer or user information.

## 4. Packaging boundaries

- Keep the local-first core separable from optional hosted services.
- Make every networked adapter explicit, opt-in, documented, and disableable.
- Keep ads, behavioral profiling, and data resale out of every tier.
- Do not promise production readiness, autonomous agents, or hardware compatibility until independently tested.
- Select and document the software license only after a dependency/license inventory; this document does not assume or silently change a license.

## 5. Release gates before public distribution

1. Resolve the draft PR dependency graph and review superseded prototypes.
2. Run focused tests and the repository's supported full test suite; distinguish baseline failures from contribution regressions.
3. Build from a clean checkout on supported platforms.
4. Generate an SBOM and review dependency licenses and known vulnerabilities.
5. Verify local-only operation, data export, and absence of telemetry/network calls in the core.
6. Complete threat modeling, adversarial review, and reproducible installation documentation.
7. Publish checksums, signed release provenance, versioned docs, and a rollback/recovery procedure.
8. Keep deployment and release approval with Zachary Dakota Hulse.

## 6. Current status

This is a distribution and service-pricing policy specification, not a claim that the repository has been integrated, licensed, packaged, audited, released, or deployed. Those remain explicit release gates. No Muse app, platform settings, or user data are part of this packaging plan.
