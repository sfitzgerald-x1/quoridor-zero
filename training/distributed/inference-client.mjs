// Client for the GPU inference server (`distributed/inference-server.py`).
//
// Replaces the per-worker ONNX session in `batched-selfplay.mjs` with one HTTP
// round trip per collected leaf-set. The worker's contract is unchanged: hand
// in a features Float32Array and a count, get back `{ logits, values }` with
// RAW UNMASKED logits, because the worker owns the masked softmax and that
// masking is bit-exact against the Rust/JS parity suite.
//
// Failure semantics, which are the whole reason this file is careful
// ------------------------------------------------------------------
// A zeroed policy still trains. So does a policy from the previous iteration's
// network. Both are silent, both poison the run, and neither shows up as a
// crash. Every failure path here therefore THROWS rather than returning
// anything a caller could mistake for an evaluation:
//
//   * non-200                  -> throw (including 409 version mismatch)
//   * short/absent body        -> throw (never zero-fill a partial response)
//   * wrong response length    -> throw (catches a protocol/shape drift)
//   * non-finite value in the  -> throw (catches a NaN trunk before it becomes
//     response                          a training target)
//   * request timeout          -> retry a bounded number of times, then throw
//
// Retries exist because a rolling model reload or a brief socket hiccup should
// not kill a 20-minute shard, but they are bounded and they are counted; a
// worker that retried its way through a wave reports it.
//
// Pipelining
// ----------
// Each worker issues ~6144 sequential round trips per wave (48 plies x 128
// sims). Sequential is fine ONLY if each trip is short and the server is
// coalescing across workers -- which it is, that is its job. What must not
// happen is the agent-side HTTP stack serialising our requests behind a single
// socket's queue or tearing down a connection per request, so we keep an
// explicit keep-alive agent with a connection budget and TCP_NODELAY.

import http from 'node:http';
import { Buffer } from 'node:buffer';

const POLICY_SIZE = 209;

export class InferenceError extends Error {
  constructor(message, { status = null, retryable = false } = {}) {
    super(message);
    this.name = 'InferenceError';
    this.status = status;
    this.retryable = retryable;
  }
}

/**
 * @param {object} opts
 * @param {string} opts.url            base URL, e.g. http://127.0.0.1:8080
 * @param {number} opts.featureLen     floats per position (810 for 10 planes)
 * @param {number} [opts.timeoutMs]    per-attempt timeout
 * @param {number} [opts.retries]      attempts after the first
 * @param {string} [opts.requireVersion] fail unless the server serves this
 */
export function createRemoteInference({
  url,
  featureLen,
  timeoutMs = Number(process.env.QZ_INFERENCE_TIMEOUT_MS ?? 15000),
  retries = Number(process.env.QZ_INFERENCE_RETRIES ?? 3),
  requireVersion = process.env.QZ_REQUIRE_MODEL_VERSION || ''
}) {
  const target = new URL('/infer', url);
  const agent = new http.Agent({
    keepAlive: true,
    keepAliveMsecs: 30000,
    // One worker is sequential, but a spare socket means a reconnect after an
    // idle timeout does not stall the next request behind a fresh handshake.
    maxSockets: 4,
    maxFreeSockets: 4,
    scheduling: 'fifo'
  });

  const stats = {
    calls: 0, positions: 0, runNs: 0n, retries: 0,
    modelVersions: new Set(), maxLatencyNs: 0n
  };

  function attempt(body, n) {
    return new Promise((resolve, reject) => {
      const headers = {
        'content-type': 'application/octet-stream',
        'content-length': body.length,
        connection: 'keep-alive'
      };
      if (requireVersion) headers['x-require-model-version'] = requireVersion;

      const req = http.request({
        protocol: target.protocol,
        hostname: target.hostname,
        port: target.port,
        path: target.pathname,
        method: 'POST',
        agent,
        headers
      }, (res) => {
        const chunks = [];
        let total = 0;
        res.on('data', (c) => { chunks.push(c); total += c.length; });
        res.on('end', () => {
          const payload = Buffer.concat(chunks, total);
          if (res.statusCode !== 200) {
            // 409 is a model-version mismatch: NEVER retry it. The server is
            // healthy and is telling us it holds different weights; retrying
            // just burns the wave. Fail the shard so the orchestrator sees it.
            const retryable = res.statusCode !== 409 && res.statusCode !== 400;
            return reject(new InferenceError(
              `inference ${res.statusCode}: ${payload.toString('utf8').slice(0, 300)}`,
              { status: res.statusCode, retryable }
            ));
          }
          const expected = n * (POLICY_SIZE + 1) * 4;
          if (payload.length !== expected) {
            return reject(new InferenceError(
              `short response: got ${payload.length} bytes, expected ${expected} for n=${n}`,
              { retryable: true }
            ));
          }
          resolve({ payload, version: res.headers['x-model-version'] || '' });
        });
      });

      req.setNoDelay(true);
      req.setTimeout(timeoutMs, () => {
        req.destroy(new InferenceError(
          `inference timeout after ${timeoutMs}ms (n=${n})`, { retryable: true }));
      });
      req.on('error', (err) => reject(
        err instanceof InferenceError
          ? err
          : new InferenceError(`inference transport: ${err.message}`, { retryable: true })
      ));
      req.end(body);
    });
  }

  /**
   * @param {Float32Array} features  at least n*featureLen floats
   * @param {number} n               positions in this request
   * @returns {Promise<{logits: Float32Array, values: Float32Array}>}
   */
  async function run(features, n) {
    if (!(n > 0)) throw new InferenceError(`refusing to evaluate n=${n}`);
    const view = features.subarray(0, n * featureLen);
    // Copy into a Buffer view: `features` is a window onto wasm memory, and a
    // heap growth mid-flight would detach it. One memcpy per request at
    // n*3.24KB is nothing next to a 1ms round trip.
    const body = Buffer.from(view.buffer.slice(
      view.byteOffset, view.byteOffset + view.byteLength));

    const started = process.hrtime.bigint();
    let lastError = null;
    for (let tryIndex = 0; tryIndex <= retries; tryIndex += 1) {
      if (tryIndex > 0) {
        stats.retries += 1;
        await new Promise((r) => setTimeout(r, Math.min(500, 25 * (1 << tryIndex))));
      }
      try {
        const { payload, version } = await attempt(body, n);
        const elapsed = process.hrtime.bigint() - started;
        stats.runNs += elapsed;
        if (elapsed > stats.maxLatencyNs) stats.maxLatencyNs = elapsed;
        stats.calls += 1;
        stats.positions += n;
        if (version) stats.modelVersions.add(version);

        // Zero-copy out of the response buffer. Buffer.concat gives a fresh
        // ArrayBuffer, so these views are private to this call.
        const logits = new Float32Array(
          payload.buffer, payload.byteOffset, n * POLICY_SIZE);
        const values = new Float32Array(
          payload.buffer, payload.byteOffset + n * POLICY_SIZE * 4, n);

        // A NaN trunk is a training-data poisoner that looks exactly like a
        // working run. Spot-check the values (cheap, n entries) -- the policy
        // is guarded downstream by the entropy assertion the worker already
        // emits, and checking 209n floats every call is not.
        for (let i = 0; i < n; i += 1) {
          if (!Number.isFinite(values[i])) {
            throw new InferenceError(
              `non-finite value at slot ${i} from model ${version}`);
          }
        }
        return { logits, values };
      } catch (err) {
        lastError = err;
        if (!(err instanceof InferenceError) || !err.retryable) throw err;
      }
    }
    throw new InferenceError(
      `inference failed after ${retries + 1} attempts: ${lastError?.message}`,
      { status: lastError?.status ?? null }
    );
  }

  async function health() {
    const res = await fetch(new URL('/healthz', url));
    if (!res.ok) throw new InferenceError(`server unhealthy: ${res.status}`);
    return res.json();
  }

  return {
    run,
    stats,
    health,
    close: () => agent.destroy()
  };
}
