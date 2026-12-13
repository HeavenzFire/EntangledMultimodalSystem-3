'use strict';

const { createHash, randomUUID } = require('node:crypto');
const fs = require('node:fs/promises');

class DialogueError extends Error {
  constructor(message, code, details = {}) {
    super(message);
    this.name = 'DialogueError';
    this.code = code;
    this.details = details;
  }
}

function estimateTokens(text) {
  // Conservative, deterministic fallback; inject a model tokenizer for production accuracy.
  return Math.max(1, Math.ceil(Array.from(String(text)).length / 3.6));
}

function messageTokens(message, estimator = estimateTokens) {
  return 4 + estimator(message.content || '') + estimator(message.role || '');
}

class ContextWindowManager {
  constructor({ maxTokens = 8192, reserveTokens = 1024, estimator = estimateTokens } = {}) {
    if (!Number.isInteger(maxTokens) || maxTokens < 128) throw new RangeError('maxTokens must be an integer >= 128');
    if (!Number.isInteger(reserveTokens) || reserveTokens < 0 || reserveTokens >= maxTokens) throw new RangeError('reserveTokens must be in [0, maxTokens)');
    this.maxTokens = maxTokens;
    this.reserveTokens = reserveTokens;
    this.estimator = estimator;
  }

  fit({ system = '', persona = '', turns = [], extra = [] } = {}) {
    const budget = this.maxTokens - this.reserveTokens;
    const protectedMessages = [];
    if (system) protectedMessages.push({ role: 'system', content: String(system), protected: true });
    if (persona) protectedMessages.push({ role: 'system', content: String(persona), protected: true });
    const normalized = turns.map((turn, index) => ({
      id: turn.id ?? String(index),
      groupId: turn.turnId ?? turn.id ?? String(index),
      message: { role: turn.role, content: String(turn.content ?? '') }
    }));
    const groups = [];
    for (const item of normalized) {
      const last = groups[groups.length - 1];
      if (last && last.id === item.groupId) last.items.push(item);
      else groups.push({ id: item.groupId, items: [item] });
    }
    const extras = extra.map((m) => ({ role: m.role, content: String(m.content ?? '') }));
    const count = (messages) => messages.reduce((sum, m) => sum + messageTokens(m, this.estimator), 0);
    const fixed = [...protectedMessages, ...extras];
    const fixedCost = count(fixed);
    if (fixedCost > budget) {
      throw new DialogueError('Protected instructions exceed the context budget', 'CONTEXT_PROTECTED_OVERFLOW', { fixedCost, budget });
    }

    const groupCost = (group) => group.items.reduce((sum, item) => sum + messageTokens(item.message, this.estimator), 0);
    const newestGroup = groups[groups.length - 1];
    const available = budget - fixedCost;
    let keptGroups = [];
    let droppedTurnIds = [];
    let truncated = false;

    // Never prefer stale history over an oversized newest user turn.
    if (newestGroup && groupCost(newestGroup) > available) {
      if (newestGroup.items.length > 1) {
        throw new DialogueError('Newest multi-message turn group exceeds the context budget', 'CONTEXT_GROUP_OVERFLOW', { turnId: newestGroup.id, budget, fixedCost });
      }
      const newest = newestGroup.items[newestGroup.items.length - 1];
      const message = { ...newest.message };
      const remaining = available - 4 - this.estimator(message.role);
      if (remaining < 1) throw new DialogueError('No context budget remains for a dialogue turn', 'CONTEXT_TURN_OVERFLOW', { budget, fixedCost });
      const chars = Array.from(message.content);
      let low = 0;
      let high = chars.length;
      while (low < high) {
        const mid = Math.ceil((low + high) / 2);
        const tail = chars.slice(Math.max(0, chars.length - mid)).join('');
        const candidate = (mid < chars.length ? '…' : '') + tail;
        if (this.estimator(candidate) <= remaining) low = mid;
        else high = mid - 1;
      }
      message.content = (low < chars.length ? '…' : '') + chars.slice(chars.length - low).join('');
      keptGroups = [{ id: newestGroup.id, items: [{ ...newest, message }] }];
      droppedTurnIds = groups.slice(0, -1).map((group) => group.id);
      truncated = true;
    } else {
      let used = fixedCost;
      for (let i = groups.length - 1; i >= 0; i -= 1) {
        const group = groups[i];
        const cost = groupCost(group);
        if (used + cost <= budget) {
          keptGroups.unshift(group);
          used += cost;
        } else {
          // Keep a contiguous suffix; never splice older context around a dropped turn.
          for (let j = i; j >= 0; j -= 1) droppedTurnIds.unshift(groups[j].id);
          break;
        }
      }
    }

    const messages = [
      ...protectedMessages.map(({ role, content }) => ({ role, content })),
      ...keptGroups.flatMap((group) => group.items.map((item) => item.message)),
      ...extras
    ];
    return Object.freeze({
      messages: Object.freeze(messages.map((m) => Object.freeze({ ...m }))),
      estimatedTokens: count(messages),
      budget,
      droppedTurnIds: Object.freeze(droppedTurnIds),
      truncated
    });
  }
}

class TurnCoordinator {
  constructor() {
    this.active = null;
    this._tail = Promise.resolve();
  }

  async run(executor, { mode = 'queue', turnId = randomUUID() } = {}) {
    if (!['queue', 'interrupt'].includes(mode)) throw new TypeError("mode must be 'queue' or 'interrupt'");
    if (mode === 'interrupt' && this.active) this.active.controller.abort(new DialogueError('Interrupted by a newer user turn', 'BARGE_IN'));
    const previous = this._tail;
    let release;
    this._tail = new Promise((resolve) => { release = resolve; });
    await previous;
    const controller = new AbortController();
    const active = { turnId, controller, startedAt: Date.now() };
    this.active = active;
    try {
      return await executor(controller.signal);
    } finally {
      if (this.active === active) this.active = null;
      release();
    }
  }

  interrupt(reason = 'User interruption') {
    if (!this.active) return false;
    this.active.controller.abort(new DialogueError(reason, 'BARGE_IN'));
    return true;
  }

  get isBusy() { return this.active !== null; }
}

class PersonaConsistencyGuard {
  constructor({ forbiddenPatterns = [], requiredPhrases = [], maxOutputChars = 100_000 } = {}) {
    this.forbiddenPatterns = forbiddenPatterns.map((pattern) => pattern instanceof RegExp ? pattern : new RegExp(String(pattern), 'i'));
    this.requiredPhrases = requiredPhrases.map((phrase) => String(phrase).toLocaleLowerCase());
    this.maxOutputChars = maxOutputChars;
  }

  inspect(output) {
    const text = String(output ?? '');
    const violations = [];
    if (!text.trim()) violations.push({ code: 'EMPTY_OUTPUT' });
    if (text.length > this.maxOutputChars) violations.push({ code: 'OUTPUT_TOO_LONG', limit: this.maxOutputChars, actual: text.length });
    for (const pattern of this.forbiddenPatterns) {
      pattern.lastIndex = 0;
      if (pattern.test(text)) violations.push({ code: 'FORBIDDEN_PATTERN', pattern: pattern.source });
    }
    const lower = text.toLocaleLowerCase();
    for (const phrase of this.requiredPhrases) {
      if (!lower.includes(phrase)) violations.push({ code: 'REQUIRED_PHRASE_MISSING', phrase });
    }
    return Object.freeze({ consistent: violations.length === 0, violations: Object.freeze(violations) });
  }

  assert(output) {
    const result = this.inspect(output);
    if (!result.consistent) throw new DialogueError('Persona consistency check failed', 'PERSONA_INCONSISTENT', { violations: result.violations });
    return result;
  }
}

function canonicalize(value) {
  if (Array.isArray(value)) return value.map(canonicalize);
  if (value && typeof value === 'object') {
    return Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])]));
  }
  return value;
}

function digest(value) {
  return createHash('sha256').update(JSON.stringify(canonicalize(value))).digest('hex');
}

class JsonlTranscriptSink {
  constructor(path) {
    if (!path || typeof path !== 'string') throw new TypeError('A local JSONL path is required');
    this.path = path;
  }

  async append(entry) {
    await fs.mkdir(require('node:path').dirname(this.path), { recursive: true });
    await fs.appendFile(this.path, JSON.stringify(entry) + '\n', { encoding: 'utf8', flag: 'a', mode: 0o600 });
  }

  async readAll() {
    try {
      const raw = await fs.readFile(this.path, 'utf8');
      return raw.split('\n').filter(Boolean).map((line) => JSON.parse(line));
    } catch (error) {
      if (error.code === 'ENOENT') return [];
      throw error;
    }
  }
}

class TranscriptLedger {
  constructor({ sink = null, clock = () => new Date().toISOString() } = {}) {
    this.sink = sink;
    this.clock = clock;
    this.entries = [];
    this._tail = Promise.resolve();
    this._head = '0'.repeat(64);
    this._ready = Promise.resolve();
    if (this.sink && typeof this.sink.readAll === 'function') {
      this._ready = Promise.resolve().then(() => this.sink.readAll()).then((entries) => {
        const verification = TranscriptLedger.verify(entries);
        if (!verification.valid) {
          throw new DialogueError('Existing transcript ledger failed integrity verification', 'LEDGER_INTEGRITY_FAILURE', verification);
        }
        this.entries = entries.slice();
        this._head = entries.length ? entries[entries.length - 1].hash : '0'.repeat(64);
      });
    }
  }

  append(event) {
    const operation = this._tail.then(async () => {
      await this._ready;
      const body = {
        ...event,
        sequence: this.entries.length + 1,
        timestamp: this.clock(),
        previousHash: this._head
      };
      const entry = Object.freeze({ ...body, hash: digest(body) });
      if (this.sink) await this.sink.append(entry);
      this.entries.push(entry);
      this._head = entry.hash;
      return entry;
    });
    this._tail = operation.catch(() => {});
    return operation;
  }

  snapshot() { return Object.freeze(this.entries.slice()); }

  static verify(entries) {
    let previousHash = '0'.repeat(64);
    for (let index = 0; index < entries.length; index += 1) {
      const entry = entries[index];
      const { hash, ...body } = entry;
      if (body.sequence !== index + 1 || body.previousHash !== previousHash || digest(body) !== hash) {
        return Object.freeze({ valid: false, index, reason: 'HASH_CHAIN_MISMATCH' });
      }
      previousHash = hash;
    }
    return Object.freeze({ valid: true, entries: entries.length, head: previousHash });
  }

  async verifySink() {
    await this._tail;
    await this._ready;
    if (!this.sink || typeof this.sink.readAll !== 'function') {
      throw new DialogueError('The configured ledger sink cannot be read back', 'LEDGER_READBACK_UNAVAILABLE');
    }
    return TranscriptLedger.verify(await this.sink.readAll());
  }
}

class DialogueEngine {
  constructor({ persona = {}, contextManager = new ContextWindowManager(), personaGuard = new PersonaConsistencyGuard(), ledger = new TranscriptLedger(), coordinator = new TurnCoordinator(), systemPrompt = '' } = {}) {
    this.persona = Object.freeze({ ...persona });
    this.contextManager = contextManager;
    this.personaGuard = personaGuard;
    this.ledger = ledger;
    this.coordinator = coordinator;
    this.systemPrompt = systemPrompt;
    this.history = [];
  }

  async respond({ user, generate, mode = 'queue', turnId = randomUUID(), metadata = {} } = {}) {
    if (typeof user !== 'string' || !user.trim()) throw new TypeError('user must be a non-empty string');
    if (typeof generate !== 'function') throw new TypeError('generate must be a function');
    return this.coordinator.run(async (signal) => {
      const userTurn = { id: turnId, turnId, role: 'user', content: user, timestamp: new Date().toISOString() };
      await this.ledger.append({ type: 'turn.user', turnId, speaker: 'user', content: user, metadata });
      this.history.push(userTurn);
      try {
        const context = this.contextManager.fit({
          system: this.systemPrompt,
          persona: this.persona.instructions || '',
          turns: this.history
        });
        if (context.droppedTurnIds.length) {
          const dropped = new Set(context.droppedTurnIds);
          this.history = this.history.filter((turn) => !dropped.has(turn.turnId || turn.id));
        }
        const output = await generate({ messages: context.messages, signal, turnId, context });
        if (signal.aborted) throw signal.reason || new DialogueError('Turn aborted', 'TURN_ABORTED');
        const text = typeof output === 'string' ? output : output?.content;
        this.personaGuard.assert(text);
        const assistantTurn = { id: randomUUID(), turnId, role: 'assistant', content: text, timestamp: new Date().toISOString() };
        await this.ledger.append({
          type: 'turn.assistant',
          turnId,
          speaker: 'assistant',
          content: text,
          personaId: this.persona.id || null,
          context: { estimatedTokens: context.estimatedTokens, budget: context.budget, droppedTurnIds: context.droppedTurnIds, truncated: context.truncated }
        });
        this.history.push(assistantTurn);
        return Object.freeze({ turnId, output: text, context, persona: this.persona.id || null });
      } catch (error) {
        const aborted = signal.aborted || error?.code === 'BARGE_IN' || error?.name === 'AbortError';
        await this.ledger.append({ type: aborted ? 'turn.interrupted' : 'turn.failed', turnId, speaker: 'system', code: error?.code || error?.name || 'ERROR' });
        throw error;
      }
    }, { mode, turnId });
  }

  interrupt(reason) { return this.coordinator.interrupt(reason); }
  get isBusy() { return this.coordinator.isBusy; }
}

module.exports = {
  ContextWindowManager,
  DialogueEngine,
  DialogueError,
  JsonlTranscriptSink,
  PersonaConsistencyGuard,
  TranscriptLedger,
  TurnCoordinator,
  estimateTokens
};
