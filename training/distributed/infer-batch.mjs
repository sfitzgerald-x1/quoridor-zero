// One request, N positions -- the way /infer was designed to be called.
//
// The contract has always been batched: `body: N * 810 float32`, response
// `N * 209 policy || N * 1 values`. The server's whole architecture is built on it -- it
// queues arrivals and cuts batches near a 1024-position target, and its own header notes
// a datacenter GPU is 6-16x worse per position at batch 64 than at batch 1024.
//
// Every eval harness nonetheless sent ONE POSITION PER REQUEST, via Promise.all over
// individual fetches. Measured against a live CPU server at 128 sims: 527 evaluations per
// turn taking 13.6 s, ~39 evals/sec, while the production self-play path -- which does
// batch -- gets 103 evals/sec through the same kind of server. The harness was paying
// per-request overhead 527 times a turn to defeat a batching server.
//
// Policy is returned RAW and UNMASKED by design (the worker owns the masked softmax, and
// that masking is bit-exact against the Rust/JS parity suite), so the softmax lives here,
// applied per position over that position's own legal actions.
const POLICY_SIZE = 209;
const FEATURE_LEN = 810;

/** Build a batched evaluator bound to one served net. `encode` and `legalOf` are passed
 *  in so this module needs neither the engine nor the encoder.
 *
 *  maxBatch defaults to 64 because a request LARGER than the server's own max_batch is
 *  not merely slow, it is a 503: the server pre-allocates one staging tensor of
 *  max_batch rows, and its coalescing loop can only requeue an oversized item, never
 *  split it. At 64 positions per request, ~500 evaluations take about ten requests.
 *  Choose a batch size at or below the serving endpoint’s limit. */
export function makeBatchEvaluator({ url, requireVersion = null, encode, legalOf,
                                     maxBatch = 64, fetchImpl = fetch, cache = false }) {
  let pinned = requireVersion;

  /* ------------------------------------------------------------------ cache
   * An evaluation cache, NOT tree reuse.
   *
   * The network is fixed for a run, so a repeated position's answer is identical
   * to recomputing it. Serving it from a cache therefore leaves the search
   * bit-identical and only removes a round trip -- unlike inheriting a tree,
   * which hands sequential halving estimates built under a different allocation
   * and measured between -206 and +27 Elo depending on the configuration.
   *
   * Measured opportunity at 512 sims / width 12 over 30 plies: 48.3% of all
   * evaluations are repeats -- 18.4% within a single turn (this game's walls
   * commute, so the same position is reached by different move orders and the
   * tree, being a tree rather than a DAG, evaluates each arrival separately) and
   * 29.9% across turns. That is 1.93x fewer round trips.
   *
   * Keyed on the FEATURE VECTOR, never on the position: the features are what the
   * network actually sees, so if the encoding carries ply or repetition state
   * then two identical boards are legitimately different inputs and this cannot
   * confuse them.
   *
   * GENERATIONS: entries are bucketed by a caller-supplied generation, and whole
   * buckets below the current one are dropped at once. Walls are only ever added
   * in this ruleset -- `apply` pushes to `walls` and decrements stock, and there
   * is no action that removes one -- so with the generation set to the wall
   * count, every entry below the current count describes a position the game can
   * no longer reach. Dropping a bucket is a single map delete, and the caller is
   * expected to do it AFTER a move is served rather than before, so it never sits
   * on the path to a move.
   */
  const buckets = cache ? new Map() : null;      // generation -> Map(key -> entry)
  let generation = 0;
  let hits = 0;
  let misses = 0;

  const keyOf = (features) => {
    // Latin-1 over the raw bytes: a string key with no hashing and no collisions,
    // which matters because a collision here would serve one position's policy for
    // another and look like a search bug rather than a cache bug.
    const bytes = new Uint8Array(features.buffer, features.byteOffset, features.byteLength);
    return Buffer.from(bytes).toString('latin1');
  };

  const cacheGet = (key) => {
    for (const bucket of buckets.values()) {
      const hit = bucket.get(key);
      if (hit) return hit;
    }
    return undefined;
  };

  const cachePut = (key, entry) => {
    let bucket = buckets.get(generation);
    if (!bucket) { bucket = new Map(); buckets.set(generation, bucket); }
    bucket.set(key, entry);
  };
  async function fetchRetry(u, opts) {
    let last;
    for (let a = 0; a < 3; a += 1) {
      try { return await fetchImpl(u, opts); }
      catch (err) { last = err; await new Promise((r) => setTimeout(r, 500 * (a + 1))); }
    }
    throw last;
  }

  /** states -> [{policy, value}], in the same order. One HTTP request per chunk. */
  async function evaluateBatch(states) {
    if (states.length === 0) return [];
    const out = new Array(states.length);
    for (let start = 0; start < states.length; start += maxBatch) {
      const chunk = states.slice(start, start + maxBatch);
      const flat = new Float32Array(chunk.length * FEATURE_LEN);
      chunk.forEach((st, i) => flat.set(encode(st), i * FEATURE_LEN));
      const headers = { 'content-type': 'application/octet-stream' };
      if (pinned) headers['x-require-model-version'] = pinned;
      const res = await fetchRetry(`${url}/infer`, {
        method: 'POST', headers, body: Buffer.from(flat.buffer),
      });
      if (res.status === 409) throw new Error(`model version changed mid-run: ${await res.text()}`);
      if (!res.ok) throw new Error(`infer ${res.status}: ${await res.text()}`);
      const got = res.headers.get('x-model-version');
      if (!pinned && got) pinned = got;
      const buf = new Float32Array(await res.arrayBuffer());
      const want = chunk.length * (POLICY_SIZE + 1);
      if (buf.length !== want) {
        throw new Error(`infer returned ${buf.length} floats for ${chunk.length} positions, want ${want}`);
      }
      // LAYOUT: all policies first, then all values -- NOT interleaved per position.
      // Reading it as (209+1) per position would silently mix one position's logits with
      // another's, and every number downstream would still look plausible.
      const values = buf.subarray(chunk.length * POLICY_SIZE);
      for (let i = 0; i < chunk.length; i += 1) {
        const logits = buf.subarray(i * POLICY_SIZE, (i + 1) * POLICY_SIZE);
        const legal = legalOf(chunk[i]);
        const policy = new Float32Array(POLICY_SIZE);
        let max = -Infinity;
        for (const c of legal) if (logits[c] > max) max = logits[c];
        let sum = 0;
        for (const c of legal) { const e = Math.exp(logits[c] - max); policy[c] = e; sum += e; }
        for (const c of legal) policy[c] /= sum;
        out[start + i] = { policy, value: values[i] };
      }
    }
    return out;
  }

  /** Raw-features variant for the native tree, which hands out feature blocks straight
   *  from wasm memory and wants the UNMASKED logits back (it owns the mask itself).
   *  Skips encode() and the softmax: doing either here would duplicate work the caller
   *  has already done or is about to do differently. */
  async function evaluateFeatureBatch(featureBlocks) {
    if (featureBlocks.length === 0) return [];
    if (buckets) return cachedFeatureBatch(featureBlocks);
    return uncachedFeatureBatch(featureBlocks);
  }

  /** Serve what is already known, send only what is not, in the caller's order. */
  async function cachedFeatureBatch(featureBlocks) {
    const out = new Array(featureBlocks.length);
    const missIndex = [];
    const missBlocks = [];
    const missKeys = [];
    for (let i = 0; i < featureBlocks.length; i += 1) {
      const key = keyOf(featureBlocks[i]);
      const hit = cacheGet(key);
      if (hit) { out[i] = hit; hits += 1; continue; }
      misses += 1;
      missIndex.push(i); missBlocks.push(featureBlocks[i]); missKeys.push(key);
    }
    if (missBlocks.length) {
      const fresh = await uncachedFeatureBatch(missBlocks);
      for (let i = 0; i < fresh.length; i += 1) {
        // The response buffer is shared across a chunk, so `logits` is a view into
        // it. Copy before storing: keeping the view alive would pin the whole
        // response and, worse, alias whatever else lands in that buffer.
        const entry = { logits: Float32Array.from(fresh[i].logits), value: fresh[i].value };
        cachePut(missKeys[i], entry);
        out[missIndex[i]] = entry;
      }
    }
    return out;
  }

  async function uncachedFeatureBatch(featureBlocks) {
    const out = new Array(featureBlocks.length);
    for (let start = 0; start < featureBlocks.length; start += maxBatch) {
      const chunk = featureBlocks.slice(start, start + maxBatch);
      const flat = new Float32Array(chunk.length * FEATURE_LEN);
      chunk.forEach((f, i) => flat.set(f, i * FEATURE_LEN));
      const headers = { 'content-type': 'application/octet-stream' };
      if (pinned) headers['x-require-model-version'] = pinned;
      const res = await fetchRetry(`${url}/infer`, {
        method: 'POST', headers, body: Buffer.from(flat.buffer),
      });
      if (res.status === 409) throw new Error(`model version changed mid-run: ${await res.text()}`);
      if (!res.ok) throw new Error(`infer ${res.status}: ${await res.text()}`);
      const buf = new Float32Array(await res.arrayBuffer());
      const want = chunk.length * (POLICY_SIZE + 1);
      if (buf.length !== want) {
        throw new Error(`infer returned ${buf.length} floats for ${chunk.length} positions, want ${want}`);
      }
      const values = buf.subarray(chunk.length * POLICY_SIZE);
      for (let i = 0; i < chunk.length; i += 1) {
        out[start + i] = {
          logits: buf.subarray(i * POLICY_SIZE, (i + 1) * POLICY_SIZE),
          value: values[i],
        };
      }
    }
    return out;
  }

  return {
    evaluateBatch,
    evaluateFeatureBatch,
    version: () => pinned,

    /// The generation new entries are filed under. Set it to the current wall
    /// count before searching.
    setGeneration(g) { generation = g; },

    /// Drop every bucket below `g`. Walls are only added, so those positions are
    /// unreachable. Call this AFTER a move has been served: it is a handful of map
    /// deletes, but there is no reason for even that to sit in front of a move.
    evictBelow(g) {
      if (!buckets) return 0;
      let dropped = 0;
      for (const key of [...buckets.keys()]) {
        if (key < g) { dropped += buckets.get(key).size; buckets.delete(key); }
      }
      return dropped;
    },

    cacheStats() {
      let entries = 0;
      if (buckets) for (const b of buckets.values()) entries += b.size;
      return { hits, misses, entries, buckets: buckets ? buckets.size : 0 };
    },
  };
}
