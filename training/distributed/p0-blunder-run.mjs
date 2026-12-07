// P0 blunder run: play games at PRODUCT settings, solve the walls-exhausted plies
// exactly, and report the agent's distance from optimal. See P0-ORACLE-PLAN.md.
//
//   node distributed/p0-blunder-run.mjs \
//     --url http://127.0.0.1:8080 --label 085 --games 400 --seed-base 90000000 \
//     --out runs/p0-oracle/decisions-085.jsonl
//
// One process plays games SEQUENTIALLY; parallelism comes from running many processes
// (the harness starts WORKERS of these with disjoint seed ranges). evaluate() POSTS the
// raw 810-float32 block to /infer and pins the model version on every request -- a 409
// aborts the run rather than silently measuring a different network.
import { writeFileSync, appendFileSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { createSolver, inDomain, Unsolved, repetitionTainted } from './p0-race-solver.mjs';
import { createStock1Solver, inTotalStockDomain, totalStock } from './p1-stock1-solver.mjs';

const eng = await import('../../js/normal-duel-engine.mjs');
const enc = await import('../../js/normal-duel-nn-encoding.mjs');
const search = await import('../../js/normal-duel-gumbel-search.mjs');
const { createLcg32 } = await import('../../js/lcg32.mjs');

const args = {};
for (let i = 2; i < process.argv.length; i += 2) args[process.argv[i].replace(/^--/, '')] = process.argv[i + 1];
const URL_ = args.url; const LABEL = args.label ?? 'net';
const GAMES = Number(args.games ?? 50); const SEED_BASE = Number(args['seed-base'] ?? 90000000);
const OUT = args.out; const SIMS = Number(args.sims ?? 128); const MAXC = Number(args.maxc ?? 6);
const REQUIRE = args['require-version'] ?? null;
// Which oracle. `stock0` is P0: both players out of walls, the position the retrograde
// table decides exactly. `stock1` is A1's extension -- total stock <= 1, so one wall may
// still be placed -- which nearly doubles the reach (census: 9.94% -> 18.89% of plies)
// and is the first exact measurement that reaches INTO the wall phase rather than after
// it. Same harness either way, so the two numbers are comparable by construction.
const DOMAIN = args.domain ?? 'stock0';
if (!['stock0', 'stock1'].includes(DOMAIN)) throw new Error(`--domain must be stock0 or stock1, got ${DOMAIN}`);
if (!URL_ || !OUT) throw new Error('--url and --out are required');
mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, ''); // a crashed rerun must not stack rows onto the old ones

async function fetchRetry(url, opts) {
  let last;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    try { return await fetch(url, opts); } catch (e) { last = e; await new Promise((r) => setTimeout(r, 500 * (attempt + 1))); }
  }
  throw last;
}

const CONFIG = {
  ruleset: 'normal-duel-v1', rows: 9, columns: 9,
  start: { A: { r: 8, c: 4 }, B: { r: 0, c: 4 } },
  goalRows: { A: 0, B: 8 }, initialStock: { A: 10, B: 10 },
  jumpRule: 'permissive-adjacent-exit-v1', repetitionThreshold: 3, plyCap: 200,
  firstPlayer: 'A',
};
const checked = eng.validateConfig(CONFIG);
const F = 810, P = 209;

// Pin the version on the FIRST call and require it ever after.
let pinnedVersion = REQUIRE; // operator intent first; otherwise pin from the first reply
async function evaluateHttp(cfg, state) {
  const feats = enc.encodeState(cfg, state);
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
  // The server returns RAW UNMASKED LOGITS (its header says so; the self-play worker
  // owns the masked softmax). readEvaluation rejects any negative entry, so handing the
  // logits straight to the search crashes on the first real evaluation -- review
  // finding 1, proven with a probe before this ever ran end to end. Masked softmax over
  // the LEGAL actions of the evaluated state, zeros elsewhere, max-subtracted.
  const legal = eng.legalActionCodes(cfg, state);
  const policy = new Float32Array(P);
  let max = -Infinity;
  for (const code of legal) if (buf[code] > max) max = buf[code];
  let sum = 0;
  for (const code of legal) { const e = Math.exp(buf[code] - max); policy[code] = e; sum += e; }
  for (const code of legal) policy[code] /= sum;
  return { policy, value: buf[P], logits: buf.subarray(0, P) };
}

// gumbelRootSearch's evaluate is SYNCHRONOUS, so games are driven by a replay trick:
// play each ply by first fetching the evaluations the search will need... which is not
// knowable ahead of time. Instead: run the search with a synchronous cache-backed
// evaluate, filling the cache by re-running the search until it makes no new requests.
// Bounded: each rerun adds >=1 cached state; sims bounds distinct states per ply.
function makeCachedEvaluate(cache, misses) {
  return (cfg, state) => {
    const k = state.positionKey + '|' + state.ply;
    const hit = cache.get(k);
    if (hit) return hit;
    misses.push(state);
    return { policy: new Float32Array(P).fill(1 / P), value: 0 };
  };
}

async function playGame(seed) {
  const random = createLcg32(seed);
  let state = eng.createInitialState(checked);
  const plies = [];
  while (state.outcome.kind === 'ongoing' && state.ply < checked.plyCap) {
    const cache = new Map();
    let result = null;
    for (let round = 0; round < SIMS + 8; round += 1) {
      const misses = [];
      // The random stream must be IDENTICAL across reruns of the same ply, or the
      // search tree (and its evaluate set) never converges: reseed per attempt.
      const r = createLcg32((seed ^ (state.ply * 2654435761)) >>> 0);
      result = search.gumbelRootSearch({
        config: checked, state, evaluate: makeCachedEvaluate(cache, misses),
        simulations: SIMS, maxConsidered: MAXC, random: r,
      });
      if (misses.length === 0) break;
      const seen = new Map();
      for (const s of misses) {
        const k = s.positionKey + '|' + s.ply;
        if (seen.has(k) || cache.has(k)) continue;
        seen.set(k, s);
      }
      // One round's misses go out TOGETHER: the inference server's whole design is
      // cross-request batching, and awaiting them serially is pure latency.
      const entries = [...seen.entries()];
      const evals = await Promise.all(entries.map(([, st]) => evaluateHttp(checked, st)));
      entries.forEach(([k], i) => cache.set(k, evals[i]));
      result = null;
    }
    if (result === null) throw new Error('search did not converge to a cached evaluation set');
    const rootEval = cache.get(state.positionKey + '|' + state.ply);
    plies.push({ state, actionCode: result.actionCode, netValue: rootEval ? rootEval.value : null,
                 netPolicy: rootEval ? Array.from(rootEval.policy) : null });
    state = eng.applyAction(checked, state, eng.decodeAction(checked, result.actionCode));
  }
  return { plies, final: state };
}

function rawArgmaxAction(state, policy) {
  let best = -1, bestP = -1;
  for (const code of eng.legalActionCodes(checked, state)) {
    const p = policy[code];
    if (p > bestP) { bestP = p; best = code; }
  }
  return best;
}

const summary = { domain: DOMAIN, byStratum: {}, label: LABEL, url: URL_, sims: SIMS, maxConsidered: MAXC, games: 0,
  plies: 0, decisionPoints: 0, unsolved: 0, repTainted: 0,
  blundersSearch: 0, blundersRaw: 0,
  cat: { winToDraw: 0, winToLoss: 0, drawToLoss: 0 },
  valueAbsErr: 0, decided: 0, signAgree: 0, repDraws: 0, capDraws: 0 };

for (let g = 0; g < GAMES; g += 1) {
  const seed = (SEED_BASE + g) >>> 0;
  const { plies, final } = await playGame(seed);
  summary.games += 1;
  if (final.outcome.kind !== 'win') {
    if (final.outcome.kind === 'repetition') summary.repDraws += 1; else summary.capDraws += 1;
  }
  // One solver per game: A1's strata are per (wall config, holder) and a game visits
  // exactly one of them, so the table is built once and every later query is a lookup.
  const solver = DOMAIN === 'stock1'
    ? createStock1Solver({ config: CONFIG })
    : createSolver({ config: CONFIG });
  const inScope = DOMAIN === 'stock1'
    ? (st) => inTotalStockDomain(st, { maxTotalStock: 1 })
    : (st) => inDomain(st);
  for (const ply of plies) {
    if (!inScope(ply.state)) continue;
    // Everything the analysis could want, per row -- the review's rule: a schema gap
    // here means re-generating every game.
    let av, vStar, vChosen, vRaw;
    try {
      av = solver.actionValues(ply.state);           // every legal action, valued
      vStar = av.reduce((m, x) => Math.max(m, x.v), -1);
      vChosen = av.find((x) => x.code === ply.actionCode).v;
      const rawCode = ply.netPolicy ? rawArgmaxAction(ply.state, ply.netPolicy) : ply.actionCode;
      vRaw = av.find((x) => x.code === rawCode)?.v ?? solver.valueOfAction(ply.state, rawCode);
    } catch (e) {
      if (e instanceof Unsolved) { summary.unsolved += 1; continue; }
      throw e;
    }
    const distinct = new Set(av.map((x) => x.v));
    const isDecision = distinct.size >= 2;           // a blunder is impossible otherwise
    const taint = repetitionTainted(ply.state);
    summary.plies += 1;
    const stratum = totalStock(ply.state) === 0 ? 'stock0' : 'stock1';
    const byS = (summary.byStratum[stratum] ??= { plies: 0, decisionPoints: 0, blundersSearch: 0, blundersRaw: 0 });
    byS.plies += 1;
    if (isDecision) byS.decisionPoints += 1;
    if (isDecision && vChosen < vStar) byS.blundersSearch += 1;
    if (isDecision && vRaw < vStar) byS.blundersRaw += 1;
    if (taint) summary.repTainted += 1;
    if (isDecision) summary.decisionPoints += 1;
    if (isDecision && vChosen < vStar) {
      summary.blundersSearch += 1;
      if (vStar === 1 && vChosen === 0) summary.cat.winToDraw += 1;
      else if (vStar === 1 && vChosen === -1) summary.cat.winToLoss += 1;
      else summary.cat.drawToLoss += 1;
    }
    if (isDecision && vRaw < vStar) summary.blundersRaw += 1;
    if (ply.netValue !== null) {
      summary.valueAbsErr += Math.abs(ply.netValue - vStar);
      if (vStar !== 0) { summary.decided += 1; if (Math.sign(ply.netValue) === vStar) summary.signAgree += 1; }
    }
    appendFileSync(OUT, JSON.stringify({
      seed, ply: ply.state.ply, position: ply.state.position, actionCode: ply.actionCode,
      // Which stratum this row came from, so a stock1 run can be split into the plies P0
      // already covered and the ones A1 adds -- without that the two runs' numbers are
      // pooled and the extension's own contribution is invisible.
      totalStock: totalStock(ply.state),
      actionValues: av, vStar, vChosen, vRaw, isDecision, taint,
      dist: vStar !== 0 ? solver.distanceOfState(ply.state) : null,
      netValue: ply.netValue,
    }) + '\n');
  }
  if ((g + 1) % 10 === 0) console.error(`[${LABEL}] ${g + 1}/${GAMES} games, ${summary.decisions} decisions, ` +
    `blunder ${(100 * summary.blundersSearch / Math.max(1, summary.decisionPoints)).toFixed(2)}% of ${summary.decisionPoints} decision points`);
}
summary.modelVersion = pinnedVersion;
summary.valueAbsErr = summary.plies ? summary.valueAbsErr / summary.plies : null;
writeFileSync(OUT.replace(/\.jsonl$/, '.summary.json'), JSON.stringify(summary, null, 1));
console.log(JSON.stringify(summary));
