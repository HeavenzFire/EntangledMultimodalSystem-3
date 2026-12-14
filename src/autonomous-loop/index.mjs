import { randomUUID } from "node:crypto";

export class AutonomousLoopError extends Error {
  constructor(code, message) {
    super(message);
    this.name = "AutonomousLoopError";
    this.code = code;
  }
}

const positiveInteger = (value, name) => {
  if (!Number.isSafeInteger(value) || value < 1) throw new TypeError(name + " must be a positive safe integer");
};

const snapshot = (state, runId, iterations, startedAt, finishedAt, reason, error) =>
  Object.freeze({
    state, runId, iterations: Object.freeze([...iterations]),
    startedAt, finishedAt, reason: reason ?? null,
    error: error ? Object.freeze({ code: error.code ?? "LOOP_FAILED", message: String(error.message ?? error) }) : null
  });

/**
 * Bounded, fail-closed orchestration. All authority and side effects are
 * injected by the host. This class does not spawn processes, access networks,
 * select tools, or grant capabilities.
 *
 * authorize must bind the run to a trusted host principal. audit must durably
 * append before returning. Neither event labels nor caller-provided strings
 * authenticate an identity.
 */
export class AutonomousLoop {
  #runIteration;
  #authorize;
  #audit;
  #continueWhen;
  #retryable;
  #clock;
  #config;
  #state = "idle";
  #controller = null;
  #runPromise = null;
  #stopReason = null;
  #runId = null;
  #iterations = [];
  #startedAt = null;
  #finishedAt = null;

  constructor({
    runIteration, authorize, audit,
    continueWhen = () => true,
    retryable = () => false,
    clock = () => Date.now(),
    maxIterations = 1,
    maxRetries = 0,
    maxRuntimeMs = 120000,
    iterationTimeoutMs = 30000,
    retryDelayMs = 0
  }) {
    for (const [name, fn] of Object.entries({ runIteration, authorize, audit, continueWhen, retryable, clock })) {
      if (typeof fn !== "function") throw new TypeError(name + " must be a function");
    }
    positiveInteger(maxIterations, "maxIterations");
    if (!Number.isSafeInteger(maxRetries) || maxRetries < 0) throw new TypeError("maxRetries must be a non-negative safe integer");
    positiveInteger(maxRuntimeMs, "maxRuntimeMs");
    positiveInteger(iterationTimeoutMs, "iterationTimeoutMs");
    if (!Number.isSafeInteger(retryDelayMs) || retryDelayMs < 0) throw new TypeError("retryDelayMs must be a non-negative safe integer");
    this.#runIteration = runIteration;
    this.#authorize = authorize;
    this.#audit = audit;
    this.#continueWhen = continueWhen;
    this.#retryable = retryable;
    this.#clock = clock;
    this.#config = Object.freeze({ maxIterations, maxRetries, maxRuntimeMs, iterationTimeoutMs, retryDelayMs });
  }

  get state() { return this.#state; }

  start({ signal } = {}) {
    if (this.#state !== "idle") throw new AutonomousLoopError("ALREADY_STARTED", "A loop instance can be started exactly once");
    if (signal !== undefined && (typeof signal !== "object" || typeof signal.addEventListener !== "function")) {
      throw new TypeError("signal must be an AbortSignal");
    }
    this.#runId = randomUUID();
    this.#controller = new AbortController();
    if (signal?.aborted) this.#controller.abort(signal.reason);
    else signal?.addEventListener("abort", () => this.#controller?.abort(signal.reason), { once: true });
    this.#runPromise = this.#execute();
    return this.#runPromise;
  }

  async stop(reason = "operator_stop") {
    if (this.#state === "idle") {
      this.#state = "stopped";
      this.#stopReason = reason;
      this.#finishedAt = this.#clock();
      return this.#report();
    }
    if (this.#state === "running") {
      this.#state = "stopping";
      this.#stopReason = reason;
      this.#controller.abort(new AutonomousLoopError("STOP_REQUESTED", reason));
    }
    if (this.#runPromise) await this.#runPromise;
    return this.#report();
  }

  #report(error) {
    return snapshot(this.#state, this.#runId, this.#iterations, this.#startedAt, this.#finishedAt, this.#stopReason, error);
  }

  async #record(type, details = {}) {
    const record = Object.freeze({
      schema: "heavenzfire.autonomous-loop.v1",
      run_id: this.#runId,
      type,
      occurred_at: new Date(this.#clock()).toISOString(),
      iteration: details.iteration ?? null,
      attempt: details.attempt ?? null,
      idempotency_key: details.idempotencyKey ?? null,
      status: details.status ?? null,
      reason: details.reason ?? null,
      error_code: details.errorCode ?? null
    });
    const accepted = await this.#audit(record);
    if (accepted !== true) throw new AutonomousLoopError("AUDIT_REJECTED", "Audit adapter must return exactly true after durable append");
  }

  async #delay(ms, signal) {
    if (ms === 0) return;
    if (signal.aborted) throw signal.reason ?? new AutonomousLoopError("STOP_REQUESTED", "Loop stopped");
    await new Promise((resolve, reject) => {
      const timer = setTimeout(done, ms);
      function done() { cleanup(); resolve(); }
      function aborted() { clearTimeout(timer); cleanup(); reject(signal.reason ?? new AutonomousLoopError("STOP_REQUESTED", "Loop stopped")); }
      function cleanup() { signal.removeEventListener("abort", aborted); }
      signal.addEventListener("abort", aborted, { once: true });
    });
  }

  async #execute() {
    this.#state = "running";
    this.#startedAt = this.#clock();
    const deadline = this.#startedAt + this.#config.maxRuntimeMs;
    try {
      await this.#record("loop.started");
      let lastResult = null;
      for (let iteration = 1; iteration <= this.#config.maxIterations; iteration++) {
        if (this.#controller.signal.aborted) break;
        if (this.#clock() >= deadline) {
          this.#stopReason = "runtime_budget_exhausted";
          break;
        }
        const keepGoing = await this.#continueWhen({ iteration, lastResult, signal: this.#controller.signal });
        if (keepGoing !== true) {
          this.#stopReason = "continuation_policy_stopped";
          break;
        }
        const authorized = await this.#authorize({ runId: this.#runId, iteration, signal: this.#controller.signal });
        if (authorized !== true) throw new AutonomousLoopError("AUTHORIZATION_DENIED", "Host authorization did not return exactly true");
        const idempotencyKey = this.#runId + ":" + iteration;
        await this.#record("loop.iteration.started", { iteration, attempt: 1, idempotencyKey, status: "started" });
        let completed = false;
        let lastError = null;
        for (let attempt = 1; attempt <= this.#config.maxRetries + 1; attempt++) {
          if (this.#controller.signal.aborted) break;
          if (this.#clock() >= deadline) {
            this.#stopReason = "runtime_budget_exhausted";
            break;
          }
          const attemptController = new AbortController();
          const combinedSignal = AbortSignal.any([this.#controller.signal, attemptController.signal]);
          let timer;
          let onAbort;
          try {
            const timeout = new Promise((_, reject) => {
              timer = setTimeout(() => {
                const error = new AutonomousLoopError("ITERATION_TIMEOUT", "Iteration exceeded its time budget");
                attemptController.abort(error);
                reject(error);
              }, Math.min(this.#config.iterationTimeoutMs, Math.max(1, deadline - this.#clock())));
            });
            const aborted = new Promise((_, reject) => {
              onAbort = () => reject(combinedSignal.reason ?? new AutonomousLoopError("STOP_REQUESTED", "Loop stopped"));
              if (combinedSignal.aborted) onAbort();
              else combinedSignal.addEventListener("abort", onAbort, { once: true });
            });
            const work = Promise.resolve().then(() => this.#runIteration({
              runId: this.#runId, iteration, attempt, idempotencyKey,
              deadlineAt: deadline, signal: combinedSignal
            }));
            lastResult = await Promise.race([work, timeout, aborted]);
            clearTimeout(timer);
            timer = undefined;
            if (onAbort) {
              combinedSignal.removeEventListener("abort", onAbort);
              onAbort = null;
            }
            completed = true;
            await this.#record("loop.iteration.completed", { iteration, attempt, idempotencyKey, status: "completed" });
            this.#iterations.push(Object.freeze({ iteration, attempts: attempt, status: "completed" }));
            break;
          } catch (error) {
            lastError = error;
            await this.#record("loop.iteration.failed", {
              iteration, attempt, idempotencyKey, status: "failed",
              errorCode: error.code ?? "ITERATION_FAILED", reason: error.message
            });
            if (this.#controller.signal.aborted) break;
            const canRetry = attempt <= this.#config.maxRetries && this.#retryable(error) === true;
            if (!canRetry) break;
            await this.#record("loop.iteration.retrying", { iteration, attempt, idempotencyKey, status: "retrying" });
            await this.#delay(this.#config.retryDelayMs, this.#controller.signal);
          } finally {
            clearTimeout(timer);
            if (onAbort) combinedSignal.removeEventListener("abort", onAbort);
          }
        }
        if (!completed) {
          if (this.#controller.signal.aborted) break;
          throw lastError ?? new AutonomousLoopError("ITERATION_NOT_COMPLETED", "Iteration did not complete");
        }
      }
      if (this.#controller.signal.aborted || this.#state === "stopping") {
        this.#state = "stopped";
        this.#stopReason ??= "abort_signal";
      } else if (this.#stopReason === "runtime_budget_exhausted" || this.#stopReason === "continuation_policy_stopped") {
        this.#state = "stopped";
      } else {
        this.#state = "completed";
        this.#stopReason = "max_iterations_reached";
      }
      await this.#record("loop.finished", { status: this.#state, reason: this.#stopReason });
    } catch (error) {
      if (this.#controller.signal.aborted && (this.#state === "stopping" || error.code === "STOP_REQUESTED")) {
        this.#state = "stopped";
        this.#stopReason ??= "abort_signal";
        try {
          await this.#record("loop.finished", { status: "stopped", reason: this.#stopReason });
        } catch {
          this.#state = "failed";
          this.#stopReason = "audit_failure";
        }
      } else {
        this.#state = "failed";
        this.#stopReason = error.code ?? "loop_failed";
        try {
          await this.#record("loop.failed", { status: "failed", reason: error.message, errorCode: error.code ?? "LOOP_FAILED" });
        } catch {
          this.#stopReason = "audit_failure";
        }
      }
      this.#finishedAt = this.#clock();
      return this.#report(error);
    }
    this.#finishedAt = this.#clock();
    return this.#report();
  }
}
