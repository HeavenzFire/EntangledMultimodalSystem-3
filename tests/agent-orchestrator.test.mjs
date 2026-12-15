import test from "node:test";
import assert from "node:assert/strict";
import { AgentOrchestrator } from "../src/sophia/agent-orchestrator.mjs";
import { TERNARY, SOPHIA_OWNER } from "../src/sophia/environment.mjs";

test("Legion 8 starts exactly 16 isolated service workers", async () => {
  const pool = new AgentOrchestrator();
  try {
    assert.equal(pool.size, 16);
    const result = await pool.run("validate-json", { owner: SOPHIA_OWNER, ok: true });
    assert.equal(result.result.valid, true);
    assert.ok(result.workerId >= 1 && result.workerId <= 16);
  } finally {
    await pool.close();
  }
});

test("copy-test-repeat pipeline passes unanimous deterministic verification", async () => {
  const pool = new AgentOrchestrator();
  try {
    const result = await pool.copyTestRepeat({ owner: SOPHIA_OWNER, version: 8 }, { repeats: 2 });
    assert.equal(result.copied, true);
    assert.equal(result.qualityGate, TERNARY.ALLOW);
    assert.equal(result.repeats, 2);
    assert.ok(result.checks.every(x => x.decision === TERNARY.ALLOW));
  } finally {
    await pool.close();
  }
});

test("unsupported operations and invalid repeat bounds fail closed", async () => {
  const pool = new AgentOrchestrator();
  try {
    await assert.rejects(() => pool.run("shell", "whoami"), /Unsupported/);
    await assert.rejects(() => pool.copyTestRepeat({}, { repeats: 0 }), /repeats/);
  } finally {
    await pool.close();
  }
});

test("closed orchestrator rejects new tasks", async () => {
  const pool = new AgentOrchestrator();
  await pool.close();
  await assert.rejects(() => pool.run("digest", {}), /closed/);
});
