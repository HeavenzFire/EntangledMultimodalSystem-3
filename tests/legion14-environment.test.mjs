import test from "node:test";
import assert from "node:assert/strict";
import {
  createSophiaEnvironment,
  SOPHIA_OWNER,
  MAX_WORKERS,
  ALLOW,
  ABSTAIN,
  DENY
} from "../src/sophia/legion14-environment.mjs";

function fixture(overrides = {}) {
  const published = [];
  const calls = [];
  const adapters = {
    localFloor: {
      async openWorkspace(input) {
        calls.push(["open", input]);
        return { workspaceId: input.workspaceId, roomId: "sophia-room", status: "open",
          journalCount: 3, artifactCount: 2, taskCount: 4 };
      },
      async closeWorkspace(input) { calls.push(["close", input]); return true; }
    },
    room: { async mount(input) { calls.push(["mount", input]); return { id: "room-handle" }; },
      async unmount(input) { calls.push(["unmount", input]); return true; } },
    orchestrator: { async dispatch(input) { calls.push(["dispatch", input]); return { verdict: ALLOW, dispatched: true, completed: true }; } },
    display: { async publish(value) { published.push(value); return true; } },
    authorize: async ({ consentRef, capabilityRef }) => ({
      verdict: ALLOW, consentRef, capabilityRef
    }),
    audit: { async acknowledge() { return true; } },
    ...overrides
  };
  return { env: createSophiaEnvironment(adapters), published, calls };
}

test("opens a distinct local-floor workspace and publishes a redacted projection", async () => {
  const { env, published, calls } = fixture();
  const view = await env.open({ workspaceId: "sophia-main" });
  assert.equal(calls[0][1].storageScope, "local-floor");
  assert.equal(calls[0][1].isolation, "separate");
  assert.equal(calls[0][1].owner, SOPHIA_OWNER);
  assert.equal(view.projectionOnly, true);
  assert.equal(view.journalCount, 3);
  assert.equal("journal" in view, false);
  assert.equal("artifacts" in view, false);
  assert.equal(published.length, 1);
});

test("rejects a second open and malformed workspace IDs", async () => {
  const { env } = fixture();
  await assert.rejects(env.open({ workspaceId: "../platform" }), /workspaceId/);
  await env.open({ workspaceId: "sophia" });
  await assert.rejects(env.open({ workspaceId: "sophia" }), /already open/);
});

test("dispatch requires matching explicit ALLOW and audit acknowledgement", async () => {
  const { env, calls } = fixture();
  await env.open({ workspaceId: "sophia" });
  const workers = [{ id: "worker-b" }, { id: "worker-a" }];
  const accepted = await env.dispatch({
    task: "validate workspace",
    workers,
    consentRef: "consent-1",
    capabilityRef: "cap-1"
  });
  assert.equal(accepted.verdict, ALLOW);
  assert.equal(accepted.dispatched, true);
  const dispatched = calls.find(([name]) => name === "dispatch")[1];
  assert.deepEqual(dispatched.workers.map((worker) => worker.id), ["worker-a", "worker-b"]);
});

test("DENY, ABSTAIN, mismatched references, and missing audit acknowledgement fail closed", async () => {
  for (const verdict of [DENY, ABSTAIN, 99]) {
    const { env, calls } = fixture({
      authorize: async ({ consentRef, capabilityRef }) => ({
        verdict, consentRef, capabilityRef
      })
    });
    await env.open({ workspaceId: "sophia" });
    const result = await env.dispatch({ task: "x", workers: [{ id: "w1" }],
      consentRef: "c", capabilityRef: "p" });
    assert.equal(result.dispatched, false);
    assert.equal(calls.some(([name]) => name === "dispatch"), false);
  }
  const mismatch = fixture({ authorize: async () => ({
    verdict: ALLOW, consentRef: "other", capabilityRef: "p"
  }) });
  await mismatch.env.open({ workspaceId: "sophia" });
  assert.equal((await mismatch.env.dispatch({ task: "x", workers: [{ id: "w1" }],
    consentRef: "c", capabilityRef: "p" })).verdict, ABSTAIN);

  const noAudit = fixture({ audit: { async acknowledge() { return false; } } });
  await noAudit.env.open({ workspaceId: "sophia" });
  const result = await noAudit.env.dispatch({ task: "x", workers: [{ id: "w1" }],
    consentRef: "c", capabilityRef: "p" });
  assert.equal(result.dispatched, false);
  assert.equal(result.verdict, ABSTAIN);
});

test("enforces a maximum of 16 unique workers", async () => {
  const { env, calls } = fixture();
  await env.open({ workspaceId: "sophia" });
  await assert.rejects(env.dispatch({ task: "x",
    workers: Array.from({ length: MAX_WORKERS + 1 }, (_, i) => ({ id: String(i) })),
    consentRef: "c", capabilityRef: "p" }), /workers/);
  await assert.rejects(env.dispatch({ task: "x",
    workers: [{ id: "same" }, { id: "same" }],
    consentRef: "c", capabilityRef: "p" }), /unique/);
  assert.equal(calls.some(([name]) => name === "dispatch"), false);
});

test("rolls back the local workspace if room mounting fails", async () => {
  let closed = 0;
  let attempts = 0;
  const { env } = fixture({
    localFloor: {
      async openWorkspace(input) {
        return { workspaceId: input.workspaceId, roomId: "room", status: "open" };
      },
      async closeWorkspace() { closed += 1; return true; }
    },
    room: {
      async mount() {
        attempts += 1;
        if (attempts === 1) throw new Error("renderer unavailable");
        return { id: "room-handle" };
      }
    }
  });
  await assert.rejects(env.open({ workspaceId: "sophia" }), /renderer unavailable/);
  assert.equal(closed, 1);
  assert.equal((await env.open({ workspaceId: "sophia" })).status, "open");
});

test("closes the room and publishes a display-only closed projection", async () => {
  const { env, published } = fixture();
  await env.open({ workspaceId: "sophia" });
  assert.equal(await env.close(), true);
  assert.deepEqual(published.at(-1), {
    owner: SOPHIA_OWNER, status: "closed", projectionOnly: true
  });
  assert.equal(await env.close(), false);
});


test("orchestrator DENY and missing consensus never become ALLOW", async () => {
  for (const response of [{ verdict: DENY, dispatched: false }, { verdict: ABSTAIN, dispatched: false }, { completed: true }]) {
    const { env, calls } = fixture({ orchestrator: { async dispatch(input) { calls.push(["dispatch", input]); return response; } } });
    await env.open({ workspaceId: "sophia" });
    const result = await env.dispatch({ task: "x", workers: [{ id: "w1" }], consentRef: "c", capabilityRef: "p" });
    assert.notEqual(result.verdict, ALLOW);
    assert.equal(result.dispatched, false);
  }
});

test("display projection must be acknowledged before open succeeds", async () => {
  const { env } = fixture({ display: { async publish() { return false; } } });
  await assert.rejects(env.open({ workspaceId: "sophia" }), /DISPLAY_PROJECTION_NOT_ACKNOWLEDGED/);
});

test("clears local lifecycle state when closed projection acknowledgement fails", async () => {
  let publications = 0;
  const { env } = fixture({
    display: {
      async publish() {
        publications += 1;
        return publications === 1;
      }
    }
  });
  await env.open({ workspaceId: "sophia-close-ack" });
  await assert.rejects(env.close(), /CLOSED_DISPLAY_PROJECTION_NOT_ACKNOWLEDGED/);
  assert.equal(await env.close(), false);
  assert.equal(publications, 2);
});
