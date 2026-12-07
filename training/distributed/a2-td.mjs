// A2, part 2: evaluate ONE net on the frozen corpus and report its value-smoothness
// profile -- plus, where the oracle reaches, whether that profile means anything.
//
//   node distributed/a2-td.mjs \
//     --url http://127.0.0.1:8080 --label 085 --corpus runs/a2/corpus-085.jsonl \
//     --require-version pool-iter-085 --validate-oracle 1 \
//     --out runs/a2/td-085.jsonl
//
// THE METRIC. Values are mover-perspective, so along a game the exact value alternates
// sign: v*(s_t) = -v*(s_{t+1}) whenever the move played preserves the game-theoretic
// value. |v(s_t) + v(s_{t+1})| is therefore zero for a perfect value function on an
// optimally played transition, and grows with value noise. Because the corpus is FROZEN,
// the moves are identical for every net evaluated here, so the move-quality term is
// common-mode and differences between nets isolate value smoothness.
//
// WHAT MAKES IT TRUSTWORTHY. On its own this is still just a number that correlates with
// strength, and "the stronger net scores better" would be passed by any such number --
// circular, review finding 4. So where the P0 oracle reaches (both stocks exhausted) this
// run ALSO solves the position exactly and reports whether TD actually tracks true value
// error: the correlation between TD and |v - v*|, and TD on wrong-signed positions versus
// right-signed ones. Until those separate, TD is reported as a DIAGNOSTIC and gates
// nothing.
//
// Cost: one forward per position, NO search. The search was paid once, in a2-corpus.mjs.
import fs from 'node:fs';
import { createSolver, inDomain, Unsolved, horizonValue } from './p0-race-solver.mjs';
import { A2_CONFIG, replay, outcomeFor, tdOf, mean, median, pearson } from './a2-lib.mjs';

const eng = await import('../../js/normal-duel-engine.mjs');
const enc = await import('../../js/normal-duel-nn-encoding.mjs');

const args = {};
for (let i = 2; i < process.argv.length; i += 2) args[process.argv[i].replace(/^--/, '')] = process.argv[i + 1];
const URL_ = args.url; const LABEL = args.label ?? 'net';
const CORPUS = args.corpus; const OUT = args.out;
const REQUIRE = args['require-version'] ?? null;
const VALIDATE = args['validate-oracle'] === '1';
const LIMIT = args.limit ? Number(args.limit) : Infinity;
if (!URL_ || !CORPUS || !OUT) throw new Error('--url, --corpus and --out are required');

const CONFIG = A2_CONFIG;
const checked = eng.validateConfig(CONFIG);
const P = 209;
const solver = VALIDATE ? createSolver({ config: CONFIG }) : null;

async function fetchRetry(url, opts) {
  let last;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    try { return await fetch(url, opts); } catch (err) { last = err; await new Promise((r) => setTimeout(r, 500 * (attempt + 1))); }
  }
  throw last;
}

let pinnedVersion = REQUIRE;
async function valueOf(state) {
  const feats = enc.encodeState(checked, state);
  const body = Buffer.from(new Float32Array(feats).buffer);
  const headers = { 'content-type': 'application/octet-stream' };
  if (pinnedVersion) headers['x-require-model-version'] = pinnedVersion;
  const res = await fetchRetry(`${URL_}/infer`, { method: 'POST', headers, body });
  if (res.status === 409) throw new Error(`model version changed mid-run: ${await res.text()}`);
  if (!res.ok) throw new Error(`infer ${res.status}: ${await res.text()}`);
  const got = res.headers.get('x-model-version');
  if (!pinnedVersion && got) { pinnedVersion = got; console.error(`[${LABEL}] pinned model_version=${got}`); }
  const buf = new Float32Array(await res.arrayBuffer());
  if (buf.length !== P + 1) throw new Error(`infer returned ${buf.length} floats, want ${P + 1}`);
  return buf[P];
}


const rows = fs.readFileSync(CORPUS, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
fs.mkdirSync(OUT.replace(/\/[^/]*$/, ''), { recursive: true });
fs.writeFileSync(OUT, '');

const tds = []; const termErrs = []; const oracle = [];
const byWalls = new Map();   // walls remaining (A+B) -> [td...]
const byPhase = new Map();   // 'opening'|'wall'|'race' -> [td...]
let games = 0, plies = 0, capped = 0;

const push = (m, k, v) => { if (!m.has(k)) m.set(k, []); m.get(k).push(v); };

for (const row of rows) {
  if (games >= LIMIT) break;
  const { states, final } = replay(eng, checked, row);
  // One game's positions go out together: the server's whole design is cross-request
  // batching, and awaiting them one at a time is pure latency.
  const values = [];
  for (let i = 0; i < states.length; i += 64) {
    values.push(...await Promise.all(states.slice(i, i + 64).map((s) => valueOf(s))));
  }
  games += 1; plies += states.length;
  if (final.outcome.kind === 'ongoing') capped += 1;

  for (let t = 0; t < states.length; t += 1) {
    const s = states[t]; const v = values[t];
    const stockSum = s.position.stock.A + s.position.stock.B;
    const td = t + 1 < states.length ? tdOf(v, values[t + 1]) : null;
    const z = outcomeFor(s, final);
    let vStar = null, absErr = null, signOk = null;
    if (VALIDATE && inDomain(s, { maxStock: 0 })) {
      try {
        const raw = solver.solve(s);
        vStar = horizonValue(raw, solver.distanceOfState(s), s.ply, checked.plyCap);
        absErr = Math.abs(v - vStar);
        signOk = Math.sign(v) === Math.sign(vStar) || vStar === 0;
        if (td !== null) oracle.push({ td, absErr, signOk });
      } catch (err) { if (!(err instanceof Unsolved)) throw err; }
    }
    if (td !== null) {
      tds.push(td);
      push(byWalls, stockSum, td);
      push(byPhase, stockSum === 20 ? 'opening' : (stockSum === 0 ? 'race' : 'wall'), td);
    }
    if (t === states.length - 1) termErrs.push(Math.abs(v - z));
    fs.appendFileSync(OUT, JSON.stringify({
      seed: row.seed, ply: s.ply, turn: s.position.turn, stockA: s.position.stock.A, stockB: s.position.stock.B,
      v, td, z: t === states.length - 1 ? z : null, vStar, absErr, signOk,
    }) + '\n');
  }
  if (games % 25 === 0) console.error(`[${LABEL}] ${games}/${rows.length} games, ${plies} plies`);
}


const summary = {
  label: LABEL, modelVersion: pinnedVersion, corpus: CORPUS,
  games, plies, capped, transitions: tds.length,
  tdMedian: median(tds), tdMean: mean(tds),
  terminalAbsErrMean: mean(termErrs),
  byPhase: Object.fromEntries([...byPhase].map(([k, v]) => [k, { n: v.length, median: median(v), mean: mean(v) }])),
  byWallsRemaining: Object.fromEntries([...byWalls].sort((a, b) => b[0] - a[0])
    .map(([k, v]) => [k, { n: v.length, median: median(v) }])),
};
if (VALIDATE) {
  // The instrument's own exam: does TD track TRUE value error where truth exists?
  const wrong = oracle.filter((o) => !o.signOk).map((o) => o.td);
  const right = oracle.filter((o) => o.signOk).map((o) => o.td);
  summary.oracleValidation = {
    n: oracle.length,
    pearson_td_vs_absErr: pearson(oracle.map((o) => o.td), oracle.map((o) => o.absErr)),
    tdMedian_wrongSign: median(wrong), nWrongSign: wrong.length,
    tdMedian_rightSign: median(right), nRightSign: right.length,
    absErrMean: mean(oracle.map((o) => o.absErr)),
  };
}
console.log(JSON.stringify(summary));
