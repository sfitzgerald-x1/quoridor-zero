// The cache must be invisible: identical answers, and a generation drop must
// never remove something still reachable.
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const HERE = path.dirname(fileURLToPath(import.meta.url));
const mod = await import(`${HERE}/infer-batch.mjs`);
const FEATURE_LEN = 810, P = 209;
let sent = 0;
const fakeFetch = async (_u, opts) => {
  const body = new Float32Array(opts.body.buffer, opts.body.byteOffset, opts.body.byteLength / 4);
  const n = body.length / FEATURE_LEN;
  sent += n;
  const out = new Float32Array(n * P + n);
  for (let i = 0; i < n; i += 1) {
    for (let c = 0; c < P; c += 1) out[i * P + c] = body[i * FEATURE_LEN] + c * 0.001;
    out[n * P + i] = body[i * FEATURE_LEN] / 100;
  }
  return { ok: true, status: 200, arrayBuffer: async () => out.buffer };
};
const block = (seed) => { const f = new Float32Array(FEATURE_LEN); f[0] = seed; return f; };

const plain = mod.makeBatchEvaluator({ url: 'http://x', encode: null, legalOf: null, fetchImpl: fakeFetch });
const cached = mod.makeBatchEvaluator({ url: 'http://x', encode: null, legalOf: null, fetchImpl: fakeFetch, cache: true });

const blocks = [block(1), block(2), block(1), block(3), block(2)];
const a = await plain.evaluateFeatureBatch(blocks);
const b = await cached.evaluateFeatureBatch(blocks);
for (let i = 0; i < blocks.length; i += 1) {
  assert.equal(a[i].value, b[i].value, `value at ${i}`);
  assert.deepEqual(Array.from(a[i].logits), Array.from(b[i].logits), `logits at ${i}`);
}
console.log('ok   a cached batch answers exactly as an uncached one');

sent = 0;
await cached.evaluateFeatureBatch([block(1), block(2), block(3)]);
assert.equal(sent, 0, 'a fully cached batch must send nothing');
console.log('ok   repeats are served without a round trip');

cached.setGeneration(5);
await cached.evaluateFeatureBatch([block(9)]);
const before = cached.cacheStats().entries;
const dropped = cached.evictBelow(5);
assert.ok(dropped > 0, 'older generations should have been dropped');
assert.equal(cached.cacheStats().entries, before - dropped);
sent = 0;
await cached.evaluateFeatureBatch([block(9)]);
assert.equal(sent, 0, 'the current generation must survive its own eviction');
console.log('ok   evicting below a generation keeps the current one');

sent = 0;
await cached.evaluateFeatureBatch([block(1)]);
assert.equal(sent, 1, 'an evicted entry must be recomputed, not served stale');
console.log('ok   an evicted entry is recomputed');
console.log('all ok');
