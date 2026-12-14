"use strict";

const engine = require("./room-engine");
const { createRoomCompositionRoot } = require("./composition-root");

module.exports = { ...engine, createRoomCompositionRoot };
