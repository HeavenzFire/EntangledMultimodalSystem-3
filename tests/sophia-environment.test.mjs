import test from "node:test";
import assert from "node:assert/strict";
import { SophiaEnvironment, TERNARY, SOPHIA_OWNER } from "../src/sophia/environment.mjs";

test("Sophia receives a distinct room and a read-only display projection", () => {
  const displays = [];
  const room = { name: "Sophia's Local Room", stopped: 0, stop() { this.stopped++; } };
  const env = new SophiaEnvironment({
    workspaceId: "sophia-local-zdh",
    roomFactory: () => room,
    displaySink: snapshot => displays.push(snapshot),
  });
  assert.equal(env.enter(), room);
  assert.equal(env.status, "active");
  assert.equal(displays.at(-1).readOnly, true);
  assert.equal(displays.at(-1).room.name, room.name);
  assert.equal(displays.at(-1).capabilities.length, 0);
  assert.throws(() => { displays.at(-1).status = "owned"; }, TypeError);
  assert.throws(() => { displays.at(-1).room.name = "mutated"; }, TypeError);
  assert.equal(env.leave(), true);
  assert.equal(room.stopped, 1);
  assert.equal(env.status, "dormant");
});

test("local-floor capability requires exact +1 and matching owner/workspace", async () => {
  const env = new SophiaEnvironment({
    workspaceId: "sophia-local-zdh",
    roomFactory: () => ({ name: "room" }),
  });
  env.enter();
  env.connectLocalBridge({
    authorize: async () => ({
      decision: TERNARY.ALLOW,
      owner: SOPHIA_OWNER,
      workspaceId: "sophia-local-zdh",
    }),
    execute: async request => ({ capability: request.capability, ok: true }),
  });
  assert.deepEqual(await env.invokeLocal("local.index", "read", { path: "workspace" }), {
    capability: "local.index", ok: true,
  });
  env.disconnectLocalBridge();
  await assert.rejects(() => env.invokeLocal("local.index", "read", {}), /not connected/);
});

test("DENY, ABSTAIN, missing identity and mismatched workspace fail closed", async () => {
  for (const authorization of [
    { decision: TERNARY.DENY, owner: SOPHIA_OWNER, workspaceId: "sophia-local-zdh" },
    { decision: TERNARY.ABSTAIN, owner: SOPHIA_OWNER, workspaceId: "sophia-local-zdh" },
    { decision: TERNARY.ALLOW, owner: "other", workspaceId: "sophia-local-zdh" },
    { decision: TERNARY.ALLOW, owner: SOPHIA_OWNER, workspaceId: "other" },
  ]) {
    const env = new SophiaEnvironment({
      workspaceId: "sophia-local-zdh",
      roomFactory: () => ({ name: "room" }),
    });
    env.enter();
    let executed = false;
    env.connectLocalBridge({
      authorize: async () => authorization,
      execute: async () => { executed = true; },
    });
    await assert.rejects(() => env.invokeLocal("local.shell", "run", {}), /denied/);
    assert.equal(executed, false);
    env.close();
  }
});

test("closed workspace cannot be reopened and observers cannot break transitions", () => {
  const env = new SophiaEnvironment({
    workspaceId: "sophia-local-zdh",
    roomFactory: () => ({ name: "room" }),
  });
  env.subscribe(() => { throw new Error("observer fault"); });
  env.enter();
  assert.equal(env.close(), true);
  assert.equal(env.close(), false);
  assert.throws(() => env.enter(), /closed/);
});
