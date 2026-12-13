"use strict";

const STATES = Object.freeze({
  IDLE: "idle", REQUESTING: "requesting", READY: "ready",
  LISTENING: "listening", SPEAKING: "speaking", STOPPING: "stopping", ERROR: "error"
});

const TRANSITIONS = Object.freeze({
  idle: ["requesting"],
  requesting: ["ready", "error", "stopping"],
  ready: ["listening", "speaking", "stopping", "error"],
  listening: ["ready", "speaking", "stopping", "error"],
  speaking: ["ready", "listening", "stopping", "error"],
  stopping: ["idle", "error"],
  error: ["requesting", "stopping", "idle"]
});

class VoiceStateMachine {
  constructor(onTransition = () => {}) {
    this.state = STATES.IDLE;
    this.onTransition = onTransition;
  }
  transition(next, detail = {}) {
    if (!TRANSITIONS[this.state]?.includes(next)) {
      throw new Error(`Illegal voice transition: ${this.state} -> ${next}`);
    }
    const previous = this.state;
    this.state = next;
    this.onTransition({ previous, next, detail, at: Date.now() });
    return this.state;
  }
  is(...states) { return states.includes(this.state); }
}

module.exports = { STATES, TRANSITIONS, VoiceStateMachine };
