// Q0: where does the search lose the right move? (Q-HEAD-PLAN section 2)
//
//   node distributed/q0-mechanism.mjs \
//     --url http://127.0.0.1:8081 --label 051 --require-version pool-iter-051 \
//     --games 200 --seed-base 180000000 --out .../q0-051.jsonl
//
// P0 established that 051's endgame blunders were SEARCH blunders on plies where its raw
// policy was ALREADY CORRECT. That leaves three distinct ways the search can lose a move
// the policy already had, and they call for three different fixes:
//
//   SELECTION   gumbel never put it in the considered set   -> maxConsidered / sampling
//   EVICTION    it was considered and cut in a halving round -> the Q0 lifeline
//   FINAL RANK  it survived every cut and lost the last one  -> per-move value (the Q-head)
//
// Section 11 already showed root WIDTH is not it, which cuts against SELECTION. This run
// measures the split directly, and measures it TWICE: over all decision points, and over
// the subset where the oracle says a blunder actually happened. The second is the one
// that matters -- a mechanism that dominates everywhere but not among blunders is not
// the mechanism behind the blunders.
import fs from 'node:fs';
import { createSolver, inDomain, Unsolved, horizonValue } from './p0-race-solver.mjs';
import { lifelineRootSearch } from './lifeline-search.mjs';
import { A2_CONFIG } from './a2-lib.mjs';

const eng = await import('../../js/normal-duel-engine.mjs');
const enc = await import('../../js/normal-duel-nn-encoding.mjs');
const { createLcg32 } = await import('../../js/lcg32.mjs');

const args = {};
for (let i = 2; i < process.argv.length; i += 2) args[process.argv[i].replace(/^--/, '')] = process.argv[i + 1];
const URL_ = args.url, LABEL = args.label ?? 'net', OUT = args.out;
const GAMES = Number(args.games ?? 100), SEED_BASE = Number(args['seed-base'] ?? 180000000);
const SIMS = Number(args.sims ?? 128), MAXC = Number(args.maxc ?? 6);
const REQUIRE = args['require-version'] ?? null;
if (!URL_ || !OUT) throw new Error('--url and --out are required');

const checked = eng.validateConfig(A2_CONFIG);
const P = 209;
const solver = createSolver({ config: A2_CONFIG });

async function fetchRetry(url, opts) {
  let last;
  for (let a = 0; a < 3; a += 1) {
    try { return await fetch(url, opts); } catch (e) { last = e; await new Promise(r => setTimeout(r, 500 * (a + 1))); }
  }
  throw last;
}
let pinned = REQUIRE;
async function evaluateHttp(cfg, state) {
  const body = Buffer.from(new Float32Array(enc.encodeState(cfg, state)).buffer);
  const headers = { 'content-type': 'application/octet-stream' };
  if (pinned) headers['x-require-model-version'] = pinned;
  const res = await fetchRetry(`${URL_}/infer`, { method: 'POST', headers, body });
  if (res.status === 409) throw new Error(`model version changed mid-run: ${await res.text()}`);
  if (!res.ok) throw new Error(`infer ${res.status}`);
  const buf = new Float32Array(await res.arrayBuffer());
  if (buf.length !== P + 1) throw new Error(`infer returned ${buf.length} floats`);
  const legal = eng.legalActionCodes(cfg, state);
  const policy = new Float32Array(P);
  let max = -Infinity;
  for (const c of legal) if (buf[c] > max) max = buf[c];
  let sum = 0;
  for (const c of legal) { const e = Math.exp(buf[c] - max); policy[c] = e; sum += e; }
  for (const c of legal) policy[c] /= sum;
  return { policy, value: buf[P] };
}
function cachedEvaluate(cache, misses) {
  return (cfg, state) => {
    const k = state.positionKey + '|' + state.ply;
    const hit = cache.get(k);
    if (hit) return hit;
    misses.push(state);
    return { policy: new Float32Array(P).fill(1 / P), value: 0 };
  };
}

fs.mkdirSync(OUT.replace(/\/[^/]*$/, ''), { recursive: true });
fs.writeFileSync(OUT, '');

const bucket = { notConsidered: 0, evicted: 0, survivedLost: 0, won: 0 };
const blunderBucket = { notConsidered: 0, evicted: 0, survivedLost: 0, won: 0 };
let plies = 0, decisions = 0, blunders = 0, policyWasRight = 0, games = 0;

for (let g = 0; g < GAMES; g += 1) {
  let state = eng.createInitialState(checked);
  const seed = SEED_BASE + g;
  while (state.outcome.kind === 'ongoing' && state.ply < checked.plyCap) {
    const cache = new Map();
    let result = null;
    for (let round = 0; round < SIMS + 8; round += 1) {
      const misses = [];
      const r = createLcg32((seed ^ (state.ply * 2654435761)) >>> 0);
      result = lifelineRootSearch({ config: checked, state, evaluate: cachedEvaluate(cache, misses),
        simulations: SIMS, maxConsidered: MAXC, random: r, diagnose: true });
      if (misses.length === 0) break;
      const seen = new Map();
      for (const s of misses) {
        const k = s.positionKey + '|' + s.ply;
        if (seen.has(k) || cache.has(k)) continue;
        seen.set(k, s);
      }
      const entries = [...seen.entries()];
      const evals = await Promise.all(entries.map(([, st]) => evaluateHttp(checked, st)));
      entries.forEach(([k], i) => cache.set(k, evals[i]));
      result = null;
    }
    if (result === null) throw new Error('search did not converge');
    plies += 1;
    const d = result.diagnostics;
    const where = !d.argmaxConsidered ? 'notConsidered'
                : d.argmaxEvicted ? 'evicted'
                : d.argmaxWon ? 'won' : 'survivedLost';
    bucket[where] += 1;

    // Oracle cross-reference, where truth exists.
    if (inDomain(state, { maxStock: 0 })) {
      let vs = null;
      try { vs = solver.actionValues(state); } catch (e) { if (!(e instanceof Unsolved)) throw e; }
      if (vs && vs.length) {
        const best = Math.max(...vs.map(x => x.v));
        const worst = Math.min(...vs.map(x => x.v));
        if (best !== worst) {                       // a real decision point
          decisions += 1;
          const chosen = vs.find(x => x.code === result.actionCode);
          const argmaxV = vs.find(x => x.code === d.globalArgmax);
          const isBlunder = chosen && chosen.v < best;
          // The case P0 named: the RAW POLICY was already right and search lost it.
          const policyRight = argmaxV && argmaxV.v === best;
          if (policyRight) policyWasRight += 1;
          if (isBlunder) {
            blunders += 1;
            if (policyRight) blunderBucket[where] += 1;
          }
          fs.appendFileSync(OUT, JSON.stringify({
            seed, ply: state.ply, where, isBlunder: !!isBlunder,
            policyRight: !!policyRight, vBest: best, vChosen: chosen ? chosen.v : null,
            vArgmax: argmaxV ? argmaxV.v : null, considered: d.consideredCodes.length,
          }) + '\n');
        }
      }
    }
    state = eng.applyAction(checked, state, eng.decodeAction(checked, result.actionCode));
  }
  games += 1;
  if (games % 25 === 0) console.error(`[${LABEL}] ${games}/${GAMES} games, ${plies} plies, ${blunders} blunders`);
}

console.log(JSON.stringify({
  label: LABEL, modelVersion: pinned, games, plies,
  allDecisions: bucket,
  oracleDecisionPoints: decisions, blunders, policyWasRight,
  // The headline: among blunders where the raw policy ALREADY HAD the winning move,
  // which stage lost it.
  blundersWherePolicyWasRight: blunderBucket,
}, null, 1));
