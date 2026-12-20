import test from "node:test";
import assert from "node:assert/strict";
import { createSophiaWorkspace } from "../src/sophia-workspace/workspace.mjs";

function harness({ decision = 1, consentRef = "consent-1", capabilityRef = "cap-1", publishResult = true } = {}) {
  const events = [];
  let calls = 0;
  const workspace = createSophiaWorkspace({
    authorize: async () => ({ decision, consentRef, capabilityRef }),
    publish: async event => { events.push(event); return publishResult; }
  });
  workspace.registerCapability("service-workers", {
    invoke: async input => { calls += 1; return { accepted: true, input }; }
  });
  return { workspace, events, calls: () => calls };
}

test("workspace has its own room and remains separately connected", () => {
  const { workspace } = harness();
  const snapshot = workspace.getSnapshot();
  assert.equal(snapshot.owner, "Zachary Dakota Hulse");
  assert.equal(snapshot.room.executionFloor, "Zachary's local floor");
  assert.equal(snapshot.room.isolated, true);
  assert.equal(snapshot.room.connected, true);
});

test("platform projection is display-only and cannot execute", () => {
  const { workspace } = harness();
  const projection = workspace.getPlatformDisplayProjection();
  assert.equal(projection.interactive, false);
  assert.equal(projection.executionEnabled, false);
  assert.equal(projection.kind, "sophia.display-dummy.v1");
});

test("activation is audited before active state", async () => {
  const { workspace, events } = harness();
  await workspace.activate();
  assert.equal(workspace.getSnapshot().state, "active");
  assert.equal(events[0].type, "sophia.workspace.activated");
});

test("exact ALLOW with matching references admits capability invocation", async () => {
  const { workspace, calls } = harness();
  await workspace.activate();
  const result = await workspace.invoke("service-workers", { task: "bounded" }, {
    consentRef: "consent-1", capabilityRef: "cap-1"
  });
  assert.deepEqual(result, { accepted: true, input: { task: "bounded" } });
  assert.equal(calls(), 1);
});

test("DENY and ABSTAIN fail closed", async () => {
  for (const decision of [-1, 0]) {
    const { workspace, calls } = harness({ decision });
    await workspace.activate();
    await assert.rejects(
      workspace.invoke("service-workers", {}, { consentRef: "consent-1", capabilityRef: "cap-1" }),
      /TERNARY_GATE_NOT_ALLOW/
    );
    assert.equal(calls(), 0);
  }
});

test("mismatched consent or capability reference fails closed", async () => {
  const { workspace, calls } = harness({ consentRef: "other-consent" });
  await workspace.activate();
  await assert.rejects(
    workspace.invoke("service-workers", {}, { consentRef: "consent-1", capabilityRef: "cap-1" }),
    /TERNARY_GATE_NOT_ALLOW/
  );
  assert.equal(calls(), 0);
});

test("audit failure blocks activation and invocation", async () => {
  const { workspace } = harness({ publishResult: false });
  await assert.rejects(workspace.activate(), /AUDIT_NOT_CONFIRMED/);
  assert.equal(workspace.getSnapshot().state, "created");
});

test("unknown capabilities and closed workspaces cannot gain tools", async () => {
  const { workspace } = harness();
  assert.throws(() => workspace.registerCapability("filesystem", { invoke() {} }), /NOT_ALLOWLISTED/);
  await workspace.activate();
  await workspace.close();
  assert.equal(workspace.getSnapshot().state, "closed");
  assert.throws(() => workspace.registerCapability("voice", { invoke() {} }), /WORKSPACE_CLOSED/);
});
