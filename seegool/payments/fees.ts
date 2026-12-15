/**
 * Seegool Payments Free Tier — W12
 * Created by Zachary Dakota Hulse.
 * Pure arithmetic: no network, telemetry, or custody.
 */
import type { CurrencyCode, FeeQuote, MinorUnits } from "./contracts";
export interface FeeLineInput {
  code: string; description: string; amountMinor: bigint; currency: CurrencyCode;
  chargedBy: "SEEGool" | "PROVIDER" | "NETWORK" | "BANK" | "UNKNOWN";
  refundable: boolean | "unknown";
}
export function buildFeeQuote(input: {
  quoteId: string; createdAt: string; expiresAt: string; currency: CurrencyCode;
  lines: readonly FeeLineInput[]; disclosureVersion: string;
}): FeeQuote {
  if (!input.quoteId.trim() || !input.disclosureVersion.trim()) throw new Error("quoteId and disclosureVersion are required");
  const created = Date.parse(input.createdAt), expires = Date.parse(input.expiresAt);
  if (!Number.isFinite(created) || !Number.isFinite(expires) || expires <= created) throw new Error("Invalid quote window");
  for (const line of input.lines) {
    if (line.currency !== input.currency) throw new Error("Mixed currencies are not supported");
    if (line.amountMinor < 0n) throw new Error("Fee lines cannot be negative");
    if (!line.code.trim() || !line.description.trim()) throw new Error("Fee line code and description are required");
  }
  const total = input.lines.reduce((sum, line) => sum + line.amountMinor, 0n);
  const platform = input.lines.filter(line => line.chargedBy === "SEEGool").reduce((sum, line) => sum + line.amountMinor, 0n);
  return Object.freeze({
    quoteId: input.quoteId, createdAt: input.createdAt, expiresAt: input.expiresAt,
    currency: input.currency,
    lines: Object.freeze(input.lines.map(line => Object.freeze({ ...line, amountMinor: line.amountMinor as MinorUnits }))),
    totalMinor: total as MinorUnits, seegoolPlatformFeeMinor: platform as MinorUnits,
    disclosureVersion: input.disclosureVersion,
  });
}
