/**
 * Local bootstrap for Sophia's room and workspace.
 * Owner: Zachary Dakota Hulse
 * Requires the existing Three.js-backed RoomEngine and an explicit floor path.
 */
import { createRequire } from "node:module";
import { createLocalFloorStore } from "./local-floor-store.mjs";
import { createSophiaEnvironment } from "./index.mjs";

const require = createRequire(import.meta.url);
const { RoomEngine } = require("../room");

export function createLocalSophiaEnvironment({
  rootDir,
  roomOptions = {},
  environmentOptions = {},
} = {}) {
  if (typeof rootDir !== "string" || !rootDir.trim()) {
    throw new TypeError("choose an explicit local rootDir for Sophia's floor");
  }
  const room = new RoomEngine(roomOptions);
  const localFloor = createLocalFloorStore({ rootDir });
  const environment = createSophiaEnvironment({
    ...environmentOptions,
    room,
    localFloor,
  });
  return Object.freeze({ room, localFloor, environment });
}
