// The batched evaluator must send ONE request for N positions, and must not scramble
// which logits belong to which position.
//
//   node distributed/infer-batch.test.mjs        (no engine, no server: a stub fetch)
//
// The trap worth pinning is the response LAYOUT. /infer returns all N policies and THEN
// all N values, not (policy,value) per position. A reader that assumed the interleaved
// layout would hand position i the logits of position i plus a value belonging to some
// other position, and every downstream number -- Elo, blunder rate, TD -- would still look
// entirely plausible. It is only detectable by constructing positions whose correct
// answers differ and checking each one lands where it belongs.
import { makeBatchEvaluator } from './infer-batch.mjs';

const POLICY = 209, FEATURES = 810;
let failures = 0;
const check = (n, ok) => { if (ok) console.log(`ok   ${n}`); else { failures += 1; console.log(`FAIL ${n}`); } };

// Fake states: an id, a legal set, and a distinctive encoding.
const mk = (id, legal) => ({ id, legal });
const encode = (st) => { const f = new Float32Array(FEATURES); f[0] = st.id; return f; };
const legalOf = (st) => st.legal;

// A server that answers in the REAL layout: N*209 logits, then N*1 values. Position i's
// logits are i-flavoured so a mix-up is visible.
let requests = 0, positionsSeen = [];
const fakeFetch = async (url, opts) => {
  requests += 1;
  const inFloats = new Float32Array(opts.body.buffer, opts.body.byteOffset, opts.body.length / 4);
  const n = inFloats.length / FEATURES;
  positionsSeen.push(n);
  const out = new Float32Array(n * POLICY + n);
  for (let i = 0; i < n; i += 1) {
    const id = inFloats[i * FEATURES];
    for (let c = 0; c < POLICY; c += 1) out[i * POLICY + c] = (c === id) ? 10 : 0;  // argmax at code `id`
    out[n * POLICY + i] = id / 100;                                                  // value encodes id
  }
  return { ok: true, status: 200, headers: { get: () => 'v-test' },
           arrayBuffer: async () => out.buffer };
};

const states = [mk(3, [1, 3, 5]), mk(7, [2, 7, 9]), mk(11, [4, 11, 20])];
const ev = makeBatchEvaluator({ url: 'http://x', encode, legalOf, fetchImpl: fakeFetch });
const got = await ev.evaluateBatch(states);

check('one request carried all three positions', requests === 1 && positionsSeen[0] === 3);
check('each position got ITS OWN value',
      Math.abs(got[0].value - 0.03) < 1e-6 && Math.abs(got[1].value - 0.07) < 1e-6
      && Math.abs(got[2].value - 0.11) < 1e-6);
// The argmax of each returned policy must be that position's own id -- the direct test
// that logits were not sliced from a neighbour.
const argmax = (p, legal) => legal.reduce((b, c) => (p[c] > p[b] ? c : b), legal[0]);
check('each position got ITS OWN logits',
      argmax(got[0].policy, states[0].legal) === 3
      && argmax(got[1].policy, states[1].legal) === 7
      && argmax(got[2].policy, states[2].legal) === 11);
check('softmax is normalised over legal actions only',
      Math.abs(states[0].legal.reduce((a, c) => a + got[0].policy[c], 0) - 1) < 1e-6
      && got[0].policy[0] === 0);

// Chunking: more positions than maxBatch must split, and still keep the order.
requests = 0; positionsSeen = [];
const many = Array.from({ length: 7 }, (_, i) => mk(i + 1, [i + 1, 100]));
const ev2 = makeBatchEvaluator({ url: 'http://x', encode, legalOf, maxBatch: 3, fetchImpl: fakeFetch });
const got2 = await ev2.evaluateBatch(many);
check('a batch larger than maxBatch is chunked', requests === 3 && positionsSeen.join(',') === '3,3,1');
check('order survives chunking', got2.every((g, i) => Math.abs(g.value - (i + 1) / 100) < 1e-6));

// Refusals.
const bad = async () => ({ ok: true, status: 200, headers: { get: () => null },
  arrayBuffer: async () => new Float32Array(5).buffer });
let threw = false;
try { await makeBatchEvaluator({ url: 'http://x', encode, legalOf, fetchImpl: bad }).evaluateBatch(states); }
catch (e) { threw = /want/.test(e.message); }
check('a short response is refused, not silently reshaped', threw);

let pinThrew = false;
const conflict = async () => ({ ok: false, status: 409, headers: { get: () => null }, text: async () => 'changed' });
try { await makeBatchEvaluator({ url: 'http://x', requireVersion: 'v1', encode, legalOf, fetchImpl: conflict }).evaluateBatch(states); }
catch (e) { pinThrew = /model version changed/.test(e.message); }
check('a 409 version conflict aborts the run', pinThrew);
check('an empty batch makes no request', (await ev.evaluateBatch([])).length === 0);

console.log(failures === 0 ? '\nall ok' : `\n${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
