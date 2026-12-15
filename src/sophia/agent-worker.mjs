import { parentPort, workerData } from "node:worker_threads";
import { createHash } from "node:crypto";

function canonical(value) {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return "[" + value.map(canonical).join(",") + "]";
  const keys = Object.keys(value).sort();
  return "{" + keys.map(k => JSON.stringify(k) + ":" + canonical(value[k])).join(",") + "}";
}

function execute(operation, payload) {
  if (operation === "copy") return structuredClone(payload);
  if (operation === "digest") {
    const bytes = canonical(payload);
    return createHash("sha256").update(bytes).digest("hex");
  }
  if (operation === "validate-json") {
    const encoded = JSON.stringify(payload);
    if (encoded === undefined) throw new TypeError("payload is not JSON serializable");
    JSON.parse(encoded);
    return { valid: true, bytes: Buffer.byteLength(encoded) };
  }
  throw new Error("Unsupported service operation");
}

parentPort.on("message", message => {
  if (message?.type === "shutdown") {
    parentPort.postMessage({ type: "stopped", workerId: workerData.workerId });
    return;
  }
  try {
    const result = execute(message.operation, message.payload);
    parentPort.postMessage({
      type: "result",
      taskId: message.taskId,
      workerId: workerData.workerId,
      role: workerData.role,
      result,
    });
  } catch (error) {
    parentPort.postMessage({
      type: "error",
      taskId: message.taskId,
      workerId: workerData.workerId,
      error: error?.message ?? "worker failure",
    });
  }
});
