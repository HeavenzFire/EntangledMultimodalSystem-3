/**
 * Seegool Payments Free Tier — W12
 * Tests authored by Zachary Dakota Hulse.
 * Vitest tests; run only after the repository's TypeScript test runner is configured.
 */
import { describe, expect, it } from "vitest";
import { buildFeeQuote } from "../fees";
import type { CurrencyCode } from "../contracts";
const USD = "USD" as CurrencyCode;
const base = { quoteId: "q1", createdAt: "2026-12-15T12:00:00Z", expiresAt: "2026-12-15T12:05:00Z", currency: USD, disclosureVersion: "fees-v1" };
describe("buildFeeQuote", () => {
  it("keeps Seegool core fee zero when only external fees apply", () => {
    const q = buildFeeQuote({ ...base, lines: [{ code: "p", description: "Processor", amountMinor: 35n, currency: USD, chargedBy: "PROVIDER", refundable: "unknown" }] });
    expect(q.totalMinor).toBe(35n); expect(q.seegoolPlatformFeeMinor).toBe(0n);
  });
  it("sums integer minor units exactly", () => {
    const q = buildFeeQuote({ ...base, lines: [
      { code: "p", description: "Provider", amountMinor: 35n, currency: USD, chargedBy: "PROVIDER", refundable: false },
      { code: "n", description: "Network", amountMinor: 2n, currency: USD, chargedBy: "NETWORK", refundable: "unknown" },
      { code: "s", description: "Seegool core", amountMinor: 0n, currency: USD, chargedBy: "SEEGool", refundable: false },
    ] });
    expect(q.totalMinor).toBe(37n); expect(q.seegoolPlatformFeeMinor).toBe(0n);
  });
  it("rejects negative fees", () => expect(() => buildFeeQuote({ ...base, lines: [{ code: "x", description: "x", amountMinor: -1n, currency: USD, chargedBy: "PROVIDER", refundable: false }] })).toThrow("Fee lines cannot be negative"));
  it("rejects mixed currencies", () => expect(() => buildFeeQuote({ ...base, lines: [{ code: "x", description: "x", amountMinor: 1n, currency: "EUR" as CurrencyCode, chargedBy: "PROVIDER", refundable: false }] })).toThrow("Mixed currencies"));
  it("rejects invalid expiry", () => expect(() => buildFeeQuote({ ...base, expiresAt: base.createdAt, lines: [] })).toThrow("Invalid quote window"));
});
