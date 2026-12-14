import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const sourceFiles = [
  new URL("../src/webcam/webcam-pipeline.js", import.meta.url),
  new URL("../src/webcam/device-catalog.js", import.meta.url),
  new URL("../src/webcam/webcam-event-ledger.js", import.meta.url),
];

test("webcam modules contain no recording or network-egress primitives", async () => {
  const source = (await Promise.all(sourceFiles.map((url) => readFile(url, "utf8")))).join("\n");
  const forbidden = [
    ["fetch", /\bfetch\s*\(/],
    ["XMLHttpRequest", /\bXMLHttpRequest\b/],
    ["WebSocket", /\bWebSocket\b/],
    ["RTCPeerConnection", /\bRTCPeerConnection\b/],
    ["sendBeacon", /\bsendBeacon\b/],
    ["MediaRecorder", /\bMediaRecorder\b/],
    ["service-worker registration", /serviceWorker\s*\.\s*register/],
  ];
  for (const [name, pattern] of forbidden) {
    assert.doesNotMatch(source, pattern, `Forbidden primitive detected: ${name}`);
  }
  assert.match(source, /getUserMedia/);
  assert.match(source, /enumerateDevices/);
  assert.match(source, /new this\.THREE\.VideoTexture/);
  assert.match(source, /heavenzfire\.event\.v1/);
});

test("capture requests explicitly disable audio", async () => {
  const source = await readFile(sourceFiles[0], "utf8");
  assert.match(source, /audio:\s*false/);
});
