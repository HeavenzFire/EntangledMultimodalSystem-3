/**
 * Seegool W03 consensus gate.
 * Creator: Zachary Dakota Hulse
 *
 * ACCEPT requires every required independent worker to affirm the same
 * artifact digest. Missing reviews or NEEDS_EVIDENCE produce HOLD.
 * Any REJECT produces REJECT. No merge is authorized by this helper alone;
 * repository policy and human authorization remain separate gates.
 */
import type { ConsensusResult, ReviewAttestation } from "./contracts.js";

export function evaluateConsensus(
  requiredWorkers: readonly string[],
  attestations: readonly ReviewAttestation[],
  expectedDigest: string
): ConsensusResult {
  const required = [...new Set(requiredWorkers)].sort();
  const byWorker = new Map<string, ReviewAttestation[]>();

  for (const attestation of attestations) {
    const entries = byWorker.get(attestation.workerId) ?? [];
    entries.push(attestation);
    byWorker.set(attestation.workerId, entries);
  }

  const relevant = attestations.filter(a => required.includes(a.workerId));
  const hasReject = relevant.some(a => a.verdict === "REJECT" || a.artifactDigest !== expectedDigest);
  const allPresent = required.every(worker => (byWorker.get(worker)?.length ?? 0) === 1);
  const allAffirm = allPresent && required.every(worker => {
    const a = byWorker.get(worker)?.[0];
    return Boolean(a && a.verdict === "AFFIRM" && a.artifactDigest === expectedDigest && a.evidence.length > 0);
  });

  const decision = hasReject ? "REJECT" : allAffirm ? "ACCEPT" : "HOLD";
  return { decision, attestations: relevant, requiredWorkers: required };
}
