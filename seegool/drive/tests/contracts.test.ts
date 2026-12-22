/**
 * Seegool W03 baseline tests.
 * Creator: Zachary Dakota Hulse
 * Run with a TypeScript-aware test runner or compile to JavaScript first.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { validateManifestShape } from "../src/contracts.js";
import { evaluateConsensus } from "../src/consensus.js";
import type { FileVersionManifest, ReviewAttestation } from "../src/contracts.js";

const manifest: FileVersionManifest = {
  fileId: "file-1",
  versionId: "version-1",
  parentVersionIds: [],
  contentDigest: "sha256:abc",
  encryptedSize: 128,
  chunkIds: ["chunk-1"],
  createdAt: "2026-12-15T00:00:00.000Z",
  author: "principal-1",
  operationId: "op-1",
  formatVersion: 1
};

const attestation = (workerId: string, verdict: ReviewAttestation["verdict"] = "AFFIRM"): ReviewAttestation => ({
  workerId,
  subject: "manifest:file-1/version-1",
  verdict,
  evidence: ["test:manifest-shape"],
  rationale: "Independent contract verification",
  timestamp: "2026-12-15T00:00:00.000Z",
  artifactDigest: "sha256:abc"
});

test("accepts a structurally valid encrypted manifest", () => {
  assert.equal(validateManifestShape(manifest), true);
});

test("rejects a manifest without chunks", () => {
  assert.equal(validateManifestShape({ ...manifest, chunkIds: [] }), false);
});

test("accepts only unanimous evidence-backed affirmations", () => {
  const result = evaluateConsensus(["W01", "W02", "W03"], [
    attestation("W01"), attestation("W02"), attestation("W03")
  ], "sha256:abc");
  assert.equal(result.decision, "ACCEPT");
});

test("holds when a required worker has not reviewed", () => {
  const result = evaluateConsensus(["W01", "W02", "W03"], [
    attestation("W01"), attestation("W02")
  ], "sha256:abc");
  assert.equal(result.decision, "HOLD");
});

test("rejects when any required reviewer rejects", () => {
  const result = evaluateConsensus(["W01", "W02"], [
    attestation("W01"), attestation("W02", "REJECT")
  ], "sha256:abc");
  assert.equal(result.decision, "REJECT");
});

test("holds on duplicate reviewer attestations", () => {
  const result = evaluateConsensus(["W01"], [
    attestation("W01"), attestation("W01")
  ], "sha256:abc");
  assert.equal(result.decision, "HOLD");
});
