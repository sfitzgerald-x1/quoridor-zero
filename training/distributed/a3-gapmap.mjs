// A3: where, exactly, do two nets disagree?
//
//   node distributed/a3-gapmap.mjs \
//     --url-a http://127.0.0.1:8080 --label-a 085 --require-a pool-iter-085 \
//     --url-b http://127.0.0.1:8081  --label-b 051 --require-b pool-iter-051 \
//     --corpus runs/a2/corpus-085.jsonl \
//     --out runs/a3/gap-085-051.jsonl
//
// P0 established that the endgame is at ceiling -- the champion is perfect over every
// position the oracle can decide -- so the ~370 Elo between these two nets is spent
// somewhere the oracle cannot see. This run puts coordinates on it: both nets are asked
// the SAME frozen positions, and their disagreement is bucketed by ply and by walls
// remaining. Whatever bucket carries the disagreement is where the levers have to bite.
//
// Measured on RAW forwards, not search. Search-chosen divergence is the more faithful
// question and about a hundred times the compute; the plan runs it, if at all, as a
// follow-up probe on whichever buckets this pass lights up. Reported here so the number
// is never mistaken for the other one.
import fs from 'node:fs';
import { A2_CONFIG, replay, mean, median, jsd } from './a2-lib.mjs';

const eng = await import('../../js/normal-duel-engine.mjs');
const enc = await import('../../js/normal-duel-nn-encoding.mjs');

const args = {};
for (let i = 2; i < process.argv.length; i += 2) args[process.argv[i].replace(/^--/, '')] = process.argv[i + 1];
const A = { url: args['url-a'], label: args['label-a'] ?? 'a', require: args['require-a'] ?? null };
const B = { url: args['url-b'], label: args['label-b'] ?? 'b', require: args['require-b'] ?? null };
const CORPUS = args.corpus; const OUT = args.out;
if (!A.url || !B.url || !CORPUS || !OUT) throw new Error('--url-a, --url-b, --corpus and --out are required');

const checked = eng.validateConfig(A2_CONFIG);
const P = 209;

async function fetchRetry(url, opts) {
  let last;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    try { return await fetch(url, opts); } catch (err) { last = err; await new Promise((r) => setTimeout(r, 500 * (attempt + 1))); }
  }
  throw last;
}

async function evaluate(net, state) {
  const feats = enc.encodeState(checked, state);
  const body = Buffer.from(new Float32Array(feats).buffer);
  const headers = { 'content-type': 'application/octet-stream' };
  if (net.require) headers['x-require-model-version'] = net.require;
  const res = await fetchRetry(`${net.url}/infer`, { method: 'POST', headers, body });
  if (res.status === 409) throw new Error(`${net.label}: model version changed mid-run: ${await res.text()}`);
  if (!res.ok) throw new Error(`${net.label}: infer ${res.status}: ${await res.text()}`);
  const buf = new Float32Array(await res.arrayBuffer());
  if (buf.length !== P + 1) throw new Error(`infer returned ${buf.length} floats, want ${P + 1}`);
  const legal = eng.legalActionCodes(checked, state);
  const policy = new Float32Array(P);
  let max = -Infinity;
  for (const code of legal) if (buf[code] > max) max = buf[code];
  let sum = 0;
  for (const code of legal) { const e = Math.exp(buf[code] - max); policy[code] = e; sum += e; }
  for (const code of legal) policy[code] /= sum;
  let best = -1, bestP = -1;
  for (const code of legal) if (policy[code] > bestP) { bestP = policy[code]; best = code; }
  return { policy, value: buf[P], argmax: best, legal };
}

const rows = fs.readFileSync(CORPUS, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
fs.mkdirSync(OUT.replace(/\/[^/]*$/, ''), { recursive: true });
fs.writeFileSync(OUT, '');

const byWalls = new Map();   // walls remaining -> {dv:[], jsd:[], disagree, n}
const byPlyBucket = new Map();
let games = 0, plies = 0, disagreeTotal = 0;
const bucketOf = (ply) => `${Math.floor(ply / 10) * 10}-${Math.floor(ply / 10) * 10 + 9}`;
const slot = (m, k) => { if (!m.has(k)) m.set(k, { dv: [], jsd: [], disagree: 0, n: 0 }); return m.get(k); };

for (const row of rows) {
  const { states } = replay(eng, checked, row);
  for (let i = 0; i < states.length; i += 48) {
    const chunk = states.slice(i, i + 48);
    const [as, bs] = await Promise.all([
      Promise.all(chunk.map((s) => evaluate(A, s))),
      Promise.all(chunk.map((s) => evaluate(B, s))),
    ]);
    for (let j = 0; j < chunk.length; j += 1) {
      const s = chunk[j]; const ea = as[j]; const eb = bs[j];
      const walls = s.position.stock.A + s.position.stock.B;
      const dv = Math.abs(ea.value - eb.value);
      const d = jsd(ea.policy, eb.policy, ea.legal);
      const disagree = ea.argmax !== eb.argmax ? 1 : 0;
      disagreeTotal += disagree; plies += 1;
      for (const m of [slot(byWalls, walls), slot(byPlyBucket, bucketOf(s.ply))]) {
        m.dv.push(dv); m.jsd.push(d); m.disagree += disagree; m.n += 1;
      }
      fs.appendFileSync(OUT, JSON.stringify({
        seed: row.seed, ply: s.ply, walls, turn: s.position.turn,
        vA: ea.value, vB: eb.value, dv, jsd: d, argmaxA: ea.argmax, argmaxB: eb.argmax, disagree,
      }) + '\n');
    }
  }
  games += 1;
  if (games % 25 === 0) console.error(`[gap] ${games}/${rows.length} games, ${plies} plies`);
}

const fold = (m) => Object.fromEntries([...m].sort((x, y) => (typeof x[0] === 'number' ? y[0] - x[0] : String(x[0]).localeCompare(String(y[0]))))
  .map(([k, v]) => [k, { n: v.n, argmaxDisagreeRate: +(v.disagree / v.n).toFixed(4),
                         dvMedian: median(v.dv), dvMean: mean(v.dv), jsdMedian: median(v.jsd) }]));

console.log(JSON.stringify({
  corpus: CORPUS, a: A.label, b: B.label, games, plies,
  argmaxDisagreeRate: +(disagreeTotal / plies).toFixed(4),
  byWallsRemaining: fold(byWalls), byPlyBucket: fold(byPlyBucket),
}, null, 1));
