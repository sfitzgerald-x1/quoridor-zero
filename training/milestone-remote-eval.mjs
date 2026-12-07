// A `createNetworkEvaluator`-shaped evaluator backed by the GPU inference
// server (`distributed/inference-server.py`).
//
// Why this file exists
// --------------------
// `puctSearch` calls `evaluate(config, state)` SYNCHRONOUSLY, once per
// simulation, and returns the chosen action synchronously. There is no batched
// or async entry point on that path -- self-play gets its batching from the
// Rust batched-PUCT worker, which the milestone harness does not use, because a
// milestone must measure the same `runMatch`/`evaluateCheckpoint` code the
// release gate uses.
//
// So the round trip has to be made to look synchronous. A worker thread owns
// the socket and does the (async) HTTP; the main thread parks on
// `Atomics.wait` over a SharedArrayBuffer until the worker publishes the
// answer. The main thread is idle-blocked, not spinning, and the evaluator's
// signature is byte-for-byte the one `puctSearch` already takes:
//
//     evaluate(config, state) -> { policy: Float32Array(209), value: number }
//
// Parity with the scalar path
// ---------------------------
// The server returns RAW UNMASKED logits (same contract as
// `inference-client.mjs`). The legal mask and the masked softmax are applied
// HERE, with the same MASK_FILL / max-subtract / exact-zero-for-illegal
// arithmetic as `createNetworkEvaluator`, so the only numerical difference
// between the two paths is the trunk's bf16 GPU forward versus the scalar f64
// JS forward. Keeping the softmax on this side is what makes the scalar path a
// usable parity reference rather than a differently-shaped computation.
//
// Failure semantics are `inference-client.mjs`'s, for the same reason: a
// silently-wrong evaluation still produces a plausible-looking score. Every
// failure -- non-200, wrong response length, non-finite value, a model-version
// mismatch, a dead worker -- throws out of `evaluate` and fails the opponent.

import { Worker } from 'node:worker_threads';

const POLICY_SIZE = 209;
const MASK_FILL = -1e9; // same sentinel normal-duel-nn-runtime.mjs uses

// SharedArrayBuffer control slots.
// The main thread waits on CTL_STATE; the worker waits on CTL_SEQ. Two slots,
// each with exactly one waiter, is what keeps the handshake from deadlocking:
// if both sides waited on one slot, the worker would have to re-arm its wait
// while the main thread still held the old value, `Atomics.waitAsync` would
// return `not-equal` synchronously, and the two would never meet again. The
// main thread is BLOCKED in `Atomics.wait` for the whole round trip, so it
// cannot run its own event loop -- a worker `error` event would sit undelivered
// forever. Every wait therefore has a deadline, and death is detected by the
// deadline, not by the event that cannot arrive.
const CTL_STATE = 0;   // 0 idle, 1 request pending, 2 response ready, 3 error
const CTL_ERRLEN = 1;
const CTL_SEQ = 2;     // bumped by the main thread once per request
const CTL_READY = 3;   // worker has booted and is parked on CTL_SEQ
const CTL_SLOTS = 8;

// The worker is inlined rather than shipped as a second file: the cluster job
// stages a tarball, and one fewer path to get wrong there is worth the string.
const WORKER_SOURCE = `
import { workerData } from 'node:worker_threads';
import http from 'node:http';
import { Buffer } from 'node:buffer';

const { sab, url, featureLen, policySize, requireVersion, timeoutMs } = workerData;
const ctl = new Int32Array(sab, 0, ${CTL_SLOTS});
const features = new Float32Array(sab, ${CTL_SLOTS} * 4, featureLen);
const response = new Float32Array(sab, ${CTL_SLOTS} * 4 + featureLen * 4, policySize + 1);
const errBytes = new Uint8Array(
  sab, ${CTL_SLOTS} * 4 + featureLen * 4 + (policySize + 1) * 4, 1024);

const target = new URL('/infer', url);
const agent = new http.Agent({ keepAlive: true, keepAliveMsecs: 30000, maxSockets: 2 });
const headers = {
  'content-type': 'application/octet-stream',
  'content-length': featureLen * 4,
  connection: 'keep-alive'
};
if (requireVersion) headers['x-require-model-version'] = requireVersion;

const fail = (message) => {
  const bytes = Buffer.from(String(message).slice(0, 1000), 'utf8');
  errBytes.set(bytes);
  Atomics.store(ctl, ${CTL_ERRLEN}, bytes.length);
  Atomics.store(ctl, ${CTL_STATE}, 3);
  Atomics.notify(ctl, ${CTL_STATE});
  settle();
};

function infer() {
  // One position per request. Copy out of the SAB before the socket write:
  // the main thread owns that region again the moment we answer.
  const body = Buffer.from(features.slice(0).buffer);
  const req = http.request({
    protocol: target.protocol, hostname: target.hostname, port: target.port,
    path: target.pathname, method: 'POST', agent, headers
  }, (res) => {
    const chunks = [];
    let total = 0;
    res.on('data', (c) => { chunks.push(c); total += c.length; });
    res.on('end', () => {
      const payload = Buffer.concat(chunks, total);
      if (res.statusCode !== 200) {
        return fail('inference ' + res.statusCode + ': ' + payload.toString('utf8').slice(0, 300));
      }
      const expected = (policySize + 1) * 4;
      if (payload.length !== expected) {
        return fail('short response: got ' + payload.length + ' bytes, expected ' + expected);
      }
      const out = new Float32Array(payload.buffer, payload.byteOffset, policySize + 1);
      response.set(out);
      Atomics.store(ctl, ${CTL_STATE}, 2);
      Atomics.notify(ctl, ${CTL_STATE});
      settle();
    });
  });
  req.setNoDelay(true);
  req.setTimeout(timeoutMs, () => req.destroy(new Error('inference timeout after ' + timeoutMs + 'ms')));
  req.on('error', (err) => fail('inference transport: ' + err.message));
  req.end(body);
}

// Wait for the main thread to publish a new request sequence number, serve it,
// then wait for the next one. The worker never waits on CTL_STATE, so the main
// thread can reset it without a notify and without racing us.
async function pump() {
  let seen = Atomics.load(ctl, ${CTL_SEQ});
  for (;;) {
    let now = Atomics.load(ctl, ${CTL_SEQ});
    while (now === seen) {
      const w = Atomics.waitAsync(ctl, ${CTL_SEQ}, now);
      if (w.async) await w.value;
      now = Atomics.load(ctl, ${CTL_SEQ});
    }
    seen = now;
    infer();
    // One request in flight at a time: the main thread is blocked until we
    // answer, so it cannot have queued another.
    await once;
  }
}

// A pending Atomics.waitAsync is not a libuv handle, and an idle keep-alive
// agent holds no socket, so without this the worker's event loop drains and the
// thread exits the moment pump() first awaits -- leaving the main thread parked
// on a request nobody is left to serve.
const keepAlive = setInterval(() => {}, 60000);

// Published before the first wait. The main thread will not issue a request
// until it sees this: once it blocks in Atomics.wait it cannot service the
// worker's boot, so the boot has to be complete first.
Atomics.store(ctl, ${CTL_READY}, 1);
Atomics.notify(ctl, ${CTL_READY});

let release = null;
let once = null;
const arm = () => { once = new Promise((r) => { release = r; }); };
arm();
const settle = () => { const r = release; arm(); r(); };
pump();
`;

/**
 * Ask the server what it is holding. Returns the parsed /healthz body.
 * A milestone that cannot answer "which generation did I just measure?" is not
 * a measurement, so this is a hard precondition, not a diagnostic.
 */
export async function probeInference(url) {
  const res = await fetch(new URL('/healthz', url));
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(`inference server ${url} unhealthy (${res.status}): ${JSON.stringify(body)}`);
  }
  return body;
}

/**
 * @param {object} opts
 * @param {string} opts.url             base URL, e.g. http://127.0.0.1:8080
 * @param {Function} opts.encodeState   the 10-plane encoder from the staged js/
 * @param {Function} opts.legalMaskFloat
 * @param {number} opts.featureLen      planes * rows * columns
 * @param {string} [opts.requireVersion] server must serve exactly this
 * @returns {{evaluate: Function, stats: object, close: Function}}
 */
export async function createRemoteNetworkEvaluator({
  url,
  encodeState,
  legalMaskFloat,
  featureLen,
  requireVersion = '',
  timeoutMs = Number(process.env.QZ_INFERENCE_TIMEOUT_MS ?? 15000),
  // Comfortably past the client's own per-attempt timeout, so a slow server
  // surfaces as the client's error rather than as this backstop.
  deadlineMs = Number(process.env.QZ_INFERENCE_DEADLINE_MS ?? 45000)
}) {
  const bytes = CTL_SLOTS * 4 + featureLen * 4 + (POLICY_SIZE + 1) * 4 + 1024;
  const sab = new SharedArrayBuffer(bytes);
  const ctl = new Int32Array(sab, 0, CTL_SLOTS);
  const featureView = new Float32Array(sab, CTL_SLOTS * 4, featureLen);
  const responseView = new Float32Array(sab, CTL_SLOTS * 4 + featureLen * 4, POLICY_SIZE + 1);
  const errView = new Uint8Array(
    sab, CTL_SLOTS * 4 + featureLen * 4 + (POLICY_SIZE + 1) * 4, 1024);

  // A data: URL, not `{eval: true}`: eval'd worker source is treated as
  // CommonJS, and this worker is an ES module (it imports node:worker_threads).
  // The CJS path fails at parse time with the main thread already blocked in
  // Atomics.wait, which is the least debuggable failure available.
  const worker = new Worker(
    new URL(`data:text/javascript,${encodeURIComponent(WORKER_SOURCE)}`),
    { workerData: { sab, url, featureLen, policySize: POLICY_SIZE, requireVersion, timeoutMs } });
  worker.unref();
  let workerError = null;
  worker.on('error', (err) => {
    workerError = err;
    process.stderr.write(`milestone: inference worker error: ${err.stack ?? err.message}\n`);
  });

  // Boot barrier. Polled with setTimeout rather than Atomics.wait so this
  // thread's event loop stays free for whatever the worker's own startup needs
  // from it -- blocking here is the deadlock this barrier exists to avoid.
  const bootDeadline = Date.now() + 30000;
  while (Atomics.load(ctl, CTL_READY) !== 1) {
    if (workerError) throw new Error(`inference worker failed to start: ${workerError.message}`);
    if (Date.now() > bootDeadline) throw new Error('inference worker did not become ready in 30s');
    await new Promise((r) => setTimeout(r, 10));
  }

  const stats = { calls: 0, waitNs: 0n };
  const masked = new Float64Array(POLICY_SIZE);

  /**
   * Publish the features already sitting in `featureView` and park until the
   * worker answers. On return the raw logits are in `responseView[0..209)` and
   * the value in `responseView[209]`. Throws on every failure path.
   */
  function infer() {
    if (workerError) throw new Error(`inference worker died: ${workerError.message}`);
    const started = process.hrtime.bigint();
    Atomics.store(ctl, CTL_STATE, 1);
    Atomics.add(ctl, CTL_SEQ, 1);
    Atomics.notify(ctl, CTL_SEQ);
    // Park until the worker publishes. `Atomics.wait` returns on every notify
    // and on timeout, so re-check the state rather than trusting one wake.
    // The deadline is the only liveness guarantee available: this thread is
    // blocked, so a dead worker's `error` event cannot be delivered and a hang
    // would otherwise be permanent and silent.
    const deadline = Date.now() + deadlineMs;
    for (;;) {
      const state_ = Atomics.load(ctl, CTL_STATE);
      if (state_ === 2 || state_ === 3) break;
      if (Date.now() > deadline) {
        Atomics.store(ctl, CTL_STATE, 0);
        throw new Error(
          `inference worker did not answer within ${deadlineMs}ms`
          + (workerError ? `: ${workerError.message}` : ' (no response, no error)'));
      }
      Atomics.wait(ctl, CTL_STATE, state_, 250);
    }
    stats.waitNs += process.hrtime.bigint() - started;
    stats.calls += 1;

    if (Atomics.load(ctl, CTL_STATE) === 3) {
      const len = Atomics.load(ctl, CTL_ERRLEN);
      const message = Buffer.from(errView.slice(0, len)).toString('utf8');
      Atomics.store(ctl, CTL_STATE, 0);
      throw new Error(message);
    }

    const value = responseView[POLICY_SIZE];
    if (!Number.isFinite(value)) {
      Atomics.store(ctl, CTL_STATE, 0);
      throw new Error('non-finite value from inference server');
    }
    return value;
  }

  /**
   * Masked softmax over the logits `infer()` left in `responseView`, written
   * into `policyOut`. Identical in form to `createNetworkEvaluator`'s and to
   * `createFeatureEvaluator`'s: same MASK_FILL, same max-subtract, exact zero
   * for illegal codes. Both entry points below go through this, so the tree
   * that consumes it cannot tell them apart.
   */
  function softmaxInto(mask, policyOut) {
    const logits = responseView;
    let max = -Infinity;
    for (let code = 0; code < POLICY_SIZE; code += 1) {
      const logit = mask[code] > 0 ? logits[code] : MASK_FILL;
      masked[code] = logit;
      if (logit > max) max = logit;
    }
    let total = 0;
    for (let code = 0; code < POLICY_SIZE; code += 1) {
      if (mask[code] <= 0) { policyOut[code] = 0; continue; }
      const weight = Math.exp(masked[code] - max);
      policyOut[code] = weight;
      total += weight;
    }
    if (total > 0) {
      for (let code = 0; code < POLICY_SIZE; code += 1) {
        if (policyOut[code] !== 0) policyOut[code] /= total;
      }
    }
  }

  /** `puctSearch`'s evaluator: state in, `{policy, value}` out. */
  function evaluate(config, state) {
    const features = encodeState(config, state);
    if (features.length !== featureLen) {
      // The encoder and the server disagree about how wide a position is. That
      // is exactly the 8-vs-10-plane failure, caught before it can be scored.
      throw new Error(`encoder produced ${features.length} floats, server expects ${featureLen}`);
    }
    featureView.set(features);
    const value = infer();
    const policy = new Float32Array(POLICY_SIZE);
    softmaxInto(legalMaskFloat(config, state), policy);
    Atomics.store(ctl, CTL_STATE, 0);
    return { policy, value };
  }

  /**
   * The native tree's evaluator: the Rust search hands out ONE leaf's encoded
   * features and its legal mask as live views into wasm memory, and wants the
   * probabilities written back into `policyOut` and the value returned. Same
   * signature as `createFeatureEvaluator`'s return, so
   * `js/normal-duel-wasm-puct-search.mjs` takes either without knowing which.
   *
   * This is what makes `QZ_EVAL_RUST_TREE=1` usable on the remote path at all:
   * the local feature evaluator is bolted to the scalar trunk in
   * `normal-duel-nn-runtime.mjs`, which is 8-plane/dense-head only and cannot
   * serve a 10-plane conv-head checkpoint. Here the trunk is the GPU server, so
   * the architecture lives server-side and this side only has to agree on the
   * feature width -- which is asserted, not assumed.
   *
   * Batch of one, deliberately: the tree is serial, so there is nothing to
   * coalesce on this side. The server coalesces across CALLERS, which is where
   * the batching a milestone can actually get comes from.
   */
  function evaluateFeatures(features, mask, policyOut) {
    if (features.length !== featureLen) {
      throw new Error(
        `native tree produced ${features.length} floats per leaf, server expects ${featureLen}`);
    }
    if (mask.length !== POLICY_SIZE || policyOut.length !== POLICY_SIZE) {
      throw new Error(
        `native tree policy width ${mask.length}/${policyOut.length}, expected ${POLICY_SIZE}`);
    }
    // `features` is a window onto wasm memory; `set` copies out of it into the
    // SAB before the worker is woken, so a later heap growth cannot be read.
    featureView.set(features);
    const value = infer();
    // `mask` and `policyOut` are also wasm views, and are still live: nothing
    // between here and now called into wasm, and `Atomics.wait` cannot grow the
    // wasm heap. Written before CTL_STATE is released so a throw above leaves
    // the tree's policy buffer untouched rather than half-filled.
    softmaxInto(mask, policyOut);
    Atomics.store(ctl, CTL_STATE, 0);
    return value;
  }

  return { evaluate, evaluateFeatures, stats, close: () => worker.terminate() };
}
