/**
 * Sophia local-floor persistence adapter.
 * Owner: Zachary Dakota Hulse
 * Writes only one explicitly configured local JSON file; no network or telemetry.
 */
import { mkdir, open, readFile, rename, unlink } from "node:fs/promises";
import { resolve, join } from "node:path";
import { randomUUID } from "node:crypto";

export const SOPHIA_WORKSPACE_SCHEMA = "heavenzfire.sophia.workspace.v1";
const MAX_BYTES = 1_048_576;

function validateSnapshot(snapshot) {
  if (!snapshot || typeof snapshot !== "object" || Array.isArray(snapshot)) {
    throw new TypeError("workspace snapshot must be an object");
  }
  if (snapshot.schema !== SOPHIA_WORKSPACE_SCHEMA) {
    throw new TypeError("unsupported Sophia workspace schema");
  }
  if (snapshot.owner !== "Zachary Dakota Hulse" || snapshot.subject !== "Sophia") {
    throw new TypeError("workspace ownership or subject mismatch");
  }
  if (!Number.isInteger(snapshot.revision) || snapshot.revision < 0) {
    throw new TypeError("workspace revision must be a non-negative integer");
  }
  const encoded = JSON.stringify(snapshot);
  if (typeof encoded !== "string" || Buffer.byteLength(encoded, "utf8") > MAX_BYTES) {
    throw new RangeError("workspace snapshot exceeds the 1 MiB local limit");
  }
  return encoded;
}

export function createLocalFloorStore({ rootDir } = {}) {
  if (typeof rootDir !== "string" || !rootDir.trim()) {
    throw new TypeError("an explicit local rootDir is required");
  }
  const root = resolve(rootDir);
  const file = join(root, "sophia.workspace.v1.json");

  return Object.freeze({
    rootDir: root,
    filePath: file,

    async read() {
      let raw;
      try {
        raw = await readFile(file, "utf8");
      } catch (error) {
        if (error?.code === "ENOENT") return null;
        throw error;
      }
      if (Buffer.byteLength(raw, "utf8") > MAX_BYTES) {
        throw new RangeError("stored workspace exceeds the 1 MiB local limit");
      }
      const snapshot = JSON.parse(raw);
      validateSnapshot(snapshot);
      return snapshot;
    },

    async write(snapshot) {
      const encoded = validateSnapshot(snapshot);
      await mkdir(root, { recursive: true });
      const temporary = join(root, `.sophia.workspace.${randomUUID()}.tmp`);
      let handle;
      try {
        handle = await open(temporary, "wx", 0o600);
        await handle.writeFile(encoded, "utf8");
        await handle.sync();
        await handle.close();
        handle = null;
        await rename(temporary, file);
      } catch (error) {
        if (handle) await handle.close().catch(() => {});
        await unlink(temporary).catch(() => {});
        throw error;
      }
      return Object.freeze({ path: file, bytes: Buffer.byteLength(encoded, "utf8") });
    },
  });
}
