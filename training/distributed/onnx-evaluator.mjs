/**
 * Synchronous ONNX evaluator for cluster self-play.
 *
 * `puctSearch` calls `evaluate(config, state)` synchronously, and
 * `onnxruntime-node` has no `runSync`. Rather than fork the search into an
 * async variant (its backup sign convention and sequential-halving schedule
 * were mutation-tested; duplicating them is how those bugs come back), this
 * module puts the ONNX session on a `worker_threads` Worker and bridges to it
 * with a `SharedArrayBuffer` + `Atomics.wait`:
 *
 *     main:   write planes -> store REQ=seq -> notify -> Atomics.wait(RES)
 *     worker: waitAsync(REQ) -> await session.run() -> write outputs
 *             -> store RES=seq -> notify
 *
 * The main thread is genuinely blocked inside `Atomics.wait`, so `evaluate`
 * returns a value rather than a promise and the search is untouched.
 *
 * The forward pass is the same graph as `js/normal-duel-nn-runtime.mjs`; only
 * the kernel changes. Masking and softmax are reproduced here operation for
 * operation, including skipping illegal entries instead of exponentiating a
 * -1e9 fill, so illegal actions come out as exactly `+0` and not a denormal.
 */

import { trainingDir } from '../paths.mjs';
import { Worker } from 'node:worker_threads';

const ROWS = 9;
const COLUMNS = 9;
const CELLS = ROWS * COLUMNS;
const INPUT_PLANES = 10;
const FEATURE_LEN = INPUT_PLANES * CELLS; // 810
const POLICY_SIZE = 209;

/** int32 control slots, then the float32 input and output windows. */
const CTRL_SLOTS = 8;
const CTRL_BYTES = CTRL_SLOTS * 4;
const REQ = 0;   // request sequence number, written by the main thread
const RES = 1;   // response sequence number, written by the worker
const ERR = 2;   // 1 when the worker stored an error instead of outputs
const INPUT_BYTES = FEATURE_LEN * 4;
const OUTPUT_LEN = POLICY_SIZE + 1; // 209 logits + 1 value
const OUTPUT_BYTES = OUTPUT_LEN * 4;
const SAB_BYTES = CTRL_BYTES + INPUT_BYTES + OUTPUT_BYTES;

const READY = 1;      // RES value the worker stores once the session is live
const SHUTDOWN = -1;  // REQ value that ends the worker loop
const FIRST_SEQ = 2;  // request sequence numbers start above READY

const DEFAULT_INIT_TIMEOUT_MS = 120_000;
const DEFAULT_CALL_TIMEOUT_MS = 120_000;

/** Search order for `onnxruntime-node`; `QZ_ORT_PATH` wins when set. */
const ORT_SEARCH_PATH = [
  process.env.QZ_ORT_PATH,
  trainingDir
].filter(Boolean);

export class OnnxEvaluatorError extends Error {
  constructor(reason) { super(reason); this.name = 'OnnxEvaluatorError'; this.reason = reason; }
}

function fail(reason) { throw new OnnxEvaluatorError(reason); }

/**
 * Worker source, kept inline so the evaluator ships as a single file and no
 * sibling path has to survive being copied onto the shared filesystem.
 */
const WORKER_SOURCE = `
import { workerData } from 'node:worker_threads';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import { join } from 'node:path';

const { sab, modelPath, ortSearchPath, ctrlSlots, featureLen, policySize } = workerData;

const ctrl = new Int32Array(sab, 0, ctrlSlots);
const input = new Float32Array(sab, ctrlSlots * 4, featureLen);
const output = new Float32Array(sab, ctrlSlots * 4 + featureLen * 4, policySize + 1);

const REQ = 0, RES = 1, ERR = 2, ERR_MSG = 3;
const READY = 1, SHUTDOWN = -1;

function reportFatal(error) {
  Atomics.store(ctrl, ERR, 1);
  Atomics.store(ctrl, ERR_MSG, 1);
  // Any RES bump unblocks the main thread; it checks ERR before reading.
  Atomics.store(ctrl, RES, Atomics.load(ctrl, REQ) || READY);
  Atomics.notify(ctrl, RES);
  console.error('[onnx-evaluator worker]', error && error.stack ? error.stack : String(error));
}

function loadOrt() {
  const errors = [];
  for (const base of ortSearchPath) {
    try {
      const require = createRequire(join(base, 'qz-onnx-evaluator-resolver.cjs'));
      return require('onnxruntime-node');
    } catch (error) { errors.push(base + ': ' + error.message); }
  }
  try { return createRequire(pathToFileURL(process.cwd() + '/x.cjs'))('onnxruntime-node'); }
  catch (error) { errors.push('cwd: ' + error.message); }
  throw new Error('onnxruntime-node not resolvable from any of [' + errors.join(' | ') + ']');
}

let session;
try {
  const ort = loadOrt();
  const runtime = ort.default ?? ort;
  session = await runtime.InferenceSession.create(modelPath, {
    intraOpNumThreads: 1,
    interOpNumThreads: 1
  });
  globalThis.__ortTensor = runtime.Tensor;
} catch (error) {
  reportFatal(error);
  throw error;
}

const Tensor = globalThis.__ortTensor;
// One reused host buffer: ORT copies out of it before run() resolves.
const feed = new Float32Array(featureLen);
const dims = [1, ${INPUT_PLANES}, ${ROWS}, ${COLUMNS}];

// \`Atomics.waitAsync\` does not ref the event loop: with nothing else pending,
// Node drains the loop while the worker is parked and the thread exits mid-await
// ("unsettled top-level await"). One long ref'd timer keeps the loop alive for
// the life of the session and costs nothing.
const keepalive = setInterval(() => {}, 1 << 30);

// Seed \`seen\` from the live REQ so the handshake itself is not mistaken for a
// request and answered with a forward pass over an empty input buffer.
let seen = Atomics.load(ctrl, REQ);

Atomics.store(ctrl, RES, READY);
Atomics.notify(ctrl, RES);

for (;;) {
  let request = Atomics.load(ctrl, REQ);
  if (request === seen) {
    const waiter = Atomics.waitAsync(ctrl, REQ, request);
    if (waiter.async) await waiter.value;
    request = Atomics.load(ctrl, REQ);
  }
  if (request === SHUTDOWN) break;
  if (request === seen) continue;
  seen = request;

  try {
    feed.set(input);
    const outputs = await session.run({ planes: new Tensor('float32', feed, dims) });
    const policy = outputs.policy.data;
    const value = outputs.value.data;
    for (let i = 0; i < policySize; i += 1) output[i] = policy[i];
    output[policySize] = value[0];
    Atomics.store(ctrl, ERR, 0);
  } catch (error) {
    Atomics.store(ctrl, ERR, 1);
    console.error('[onnx-evaluator worker] run failed:', error && error.stack ? error.stack : String(error));
  }
  Atomics.store(ctrl, RES, request);
  Atomics.notify(ctrl, RES);
}

clearInterval(keepalive);
`;

/** Block until `ctrl[slot]` reaches `target`, or throw on timeout. */
function waitFor(ctrl, slot, target, timeoutMs, reason) {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const current = Atomics.load(ctrl, slot);
    if (current === target) return;
    const remaining = deadline - Date.now();
    if (remaining <= 0) fail(reason);
    Atomics.wait(ctrl, slot, current, remaining);
  }
}

/**
 * Build a drop-in replacement for `createNetworkEvaluator`, backed by an ONNX
 * session running on a worker thread.
 *
 *     evaluate(config, state) -> { policy: Float32Array(209), value: number }
 *
 * `encodeState` and `legalMaskFloat` are injected so this module never has to
 * reach into the engine repo itself; pass the ones from
 * `js/normal-duel-nn-encoding.mjs`. `config` is the default board config used
 * when `evaluate` is called without one.
 */
export function createOnnxEvaluator({
  modelPath,
  encodeState,
  legalMaskFloat,
  config: defaultConfig,
  initTimeoutMs = DEFAULT_INIT_TIMEOUT_MS,
  callTimeoutMs = DEFAULT_CALL_TIMEOUT_MS
} = {}) {
  if (typeof modelPath !== 'string' || modelPath.length === 0) fail('invalid_model_path');
  if (typeof encodeState !== 'function') fail('invalid_encode_state');
  if (typeof legalMaskFloat !== 'function') fail('invalid_legal_mask_float');

  const sab = new SharedArrayBuffer(SAB_BYTES);
  const ctrl = new Int32Array(sab, 0, CTRL_SLOTS);
  const input = new Float32Array(sab, CTRL_BYTES, FEATURE_LEN);
  const output = new Float32Array(sab, CTRL_BYTES + INPUT_BYTES, OUTPUT_LEN);

  const worker = new Worker(WORKER_SOURCE, {
    eval: true,
    workerData: {
      sab,
      modelPath,
      ortSearchPath: ORT_SEARCH_PATH,
      ctrlSlots: CTRL_SLOTS,
      featureLen: FEATURE_LEN,
      policySize: POLICY_SIZE
    }
  });
  // The bridge is the only channel that matters; don't hold the event loop open.
  worker.unref();

  let closed = false;
  let bootFailure = null;
  worker.on('error', (error) => { bootFailure = error; });

  waitFor(ctrl, RES, READY, initTimeoutMs, 'onnx_worker_init_timeout');
  if (Atomics.load(ctrl, ERR) === 1) {
    fail(`onnx_worker_init_failed${bootFailure ? `: ${bootFailure.message}` : ''}`);
  }

  let seq = FIRST_SEQ - 1;
  /** Cumulative bridge overhead accounting, for the benchmark in the tests. */
  const stats = { calls: 0, waitNs: 0n };

  function runForward(features) {
    if (closed) fail('evaluator_closed');
    for (let i = 0; i < FEATURE_LEN; i += 1) input[i] = features[i];

    seq += 1;
    const started = process.hrtime.bigint();
    Atomics.store(ctrl, REQ, seq);
    Atomics.notify(ctrl, REQ);
    waitFor(ctrl, RES, seq, callTimeoutMs, 'onnx_worker_call_timeout');
    stats.calls += 1;
    stats.waitNs += process.hrtime.bigint() - started;

    if (Atomics.load(ctrl, ERR) === 1) fail('onnx_worker_run_failed');
  }

  function evaluate(config, state) {
    const activeConfig = config === undefined ? defaultConfig : config;
    if (activeConfig === undefined) fail('invalid_config');

    // Same two calls, in the same order, as the scalar runtime: both
    // re-validate the state and copy out of it; neither is mutated here.
    const features = encodeState(activeConfig, state);
    if (features.length !== FEATURE_LEN) fail('invalid_features_length');
    const mask = legalMaskFloat(activeConfig, state);
    if (mask.length !== POLICY_SIZE) fail('unsupported_policy_size');

    runForward(features);

    // Mask before the softmax, and skip illegal codes rather than
    // exponentiating a large negative fill, so they stay exactly +0.
    let max = -Infinity;
    for (let code = 0; code < POLICY_SIZE; code += 1) {
      if (mask[code] > 0 && output[code] > max) max = output[code];
    }

    const policy = new Float32Array(POLICY_SIZE);
    let total = 0;
    for (let code = 0; code < POLICY_SIZE; code += 1) {
      if (mask[code] <= 0) continue;
      const weight = Math.exp(output[code] - max);
      policy[code] = weight;
      total += weight;
    }
    // Terminal states have no legal actions; hand back the all-zero policy
    // rather than dividing by zero, exactly as the scalar runtime does.
    if (total > 0) {
      for (let code = 0; code < POLICY_SIZE; code += 1) {
        if (policy[code] !== 0) policy[code] /= total;
      }
    }

    const raw = output[POLICY_SIZE];
    const value = raw > 1 ? 1 : (raw < -1 ? -1 : raw);
    return { policy, value };
  }

  /** Mean wall time a caller spends inside `evaluate`'s blocking bridge, ms. */
  evaluate.bridgeStats = () => ({
    calls: stats.calls,
    meanRoundTripMs: stats.calls === 0 ? 0 : Number(stats.waitNs) / stats.calls / 1e6
  });

  function close() {
    if (closed) return;
    closed = true;
    Atomics.store(ctrl, REQ, SHUTDOWN);
    Atomics.notify(ctrl, REQ);
    // The loop may be parked inside an ORT call; terminate is the backstop.
    worker.terminate();
  }

  return { evaluate, close, bridgeStats: evaluate.bridgeStats };
}

export default createOnnxEvaluator;
