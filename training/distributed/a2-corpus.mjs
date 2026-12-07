// A2, part 1: build the FROZEN transition corpus.
//
//   node distributed/a2-corpus.mjs \
//     --url http://127.0.0.1:8080 --label 085 --games 200 --seed-base 91000000 \
//     --require-version pool-iter-085 --out runs/a2/corpus-085.jsonl
//
// WHY A CORPUS AND NOT A NUMBER. The obvious TD instrument -- play games with each net
// and average |v(s_t) + v(s_{t+1})| over its own games -- measures two things at once.
// Values are mover-perspective, so v(s_t) = -v(s_{t+1}) holds exactly only when the move
// played PRESERVES the game-theoretic value; a suboptimal move legitimately changes it.
// A weaker net therefore scores worse for two independent reasons (its values are noisier
// AND its moves are worse), and the metric cannot say which. Freezing the transitions
// makes the generator's move quality common-mode: every net is asked the same questions,
// so a difference is a difference in VALUE SMOOTHNESS alone. Review finding 4.
//
// The corpus stores seed + action codes, not serialized states. Replay through the real
// engine is what makes every position in it legal by construction -- the campaign has
// already paid for hand-fabricated fixtures once (illegal states, a day gone), and a
// serialized-state corpus would let engine drift pass unnoticed. The replayer asserts the
// recorded outcome, so drift is loud.
//
// Cost lives HERE, once: games are played at product settings (128 sims), so this is the
// P0-shaped workload. Every later read (a2-td.mjs, any arm, any milestone) is one forward
// per position with no search at all.
import fs from 'node:fs';

const eng = await import('../../js/normal-duel-engine.mjs');
const enc = await import('../../js/normal-duel-nn-encoding.mjs');
const search = await import('../../js/normal-duel-gumbel-search.mjs');
const { createLcg32 } = await import('../../js/lcg32.mjs');
const { A2_CONFIG } = await import('./a2-lib.mjs');

const args = {};
for (let i = 2; i < process.argv.length; i += 2) args[process.argv[i].replace(/^--/, '')] = process.argv[i + 1];
const URL_ = args.url; const LABEL = args.label ?? 'net';
const GAMES = Number(args.games ?? 50); const SEED_BASE = Number(args['seed-base'] ?? 91000000);
const OUT = args.out; const SIMS = Number(args.sims ?? 128); const MAXC = Number(args.maxc ?? 6);
const REQUIRE = args['require-version'] ?? null;
if (!URL_ || !OUT) throw new Error('--url and --out are required');

async function fetchRetry(url, opts) {
  let last;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    try { return await fetch(url, opts); } catch (err) { last = err; await new Promise((r) => setTimeout(r, 500 * (attempt + 1))); }
  }
  throw last;
}

const CONFIG = A2_CONFIG;
const checked = eng.validateConfig(CONFIG);
const F = 810, P = 209;

let pinnedVersion = REQUIRE;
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
  // The server returns RAW UNMASKED LOGITS; readEvaluation rejects negatives, so the
  // masked softmax over legal actions belongs here (the same seam P0 found the hard way).
  const legal = eng.legalActionCodes(cfg, state);
  const policy = new Float32Array(P);
  let max = -Infinity;
  for (const code of legal) if (buf[code] > max) max = buf[code];
  let sum = 0;
  for (const code of legal) { const e = Math.exp(buf[code] - max); policy[code] = e; sum += e; }
  for (const code of legal) policy[code] /= sum;
  return { policy, value: buf[P] };
}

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
  let state = eng.createInitialState(checked);
  const actions = [];
  while (state.outcome.kind === 'ongoing' && state.ply < checked.plyCap) {
    const cache = new Map();
    let result = null;
    for (let round = 0; round < SIMS + 8; round += 1) {
      const misses = [];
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
      const entries = [...seen.entries()];
      const evals = await Promise.all(entries.map(([, st]) => evaluateHttp(checked, st)));
      entries.forEach(([k], i) => cache.set(k, evals[i]));
      result = null;
    }
    if (result === null) throw new Error('search did not converge to a cached evaluation set');
    actions.push(result.actionCode);
    state = eng.applyAction(checked, state, eng.decodeAction(checked, result.actionCode));
  }
  return { actions, final: state };
}

fs.mkdirSync(OUT.replace(/\/[^/]*$/, ''), { recursive: true });
fs.writeFileSync(OUT, '');
const summary = { label: LABEL, url: URL_, sims: SIMS, maxConsidered: MAXC, games: 0,
                  plies: 0, decisive: 0, capped: 0, modelVersion: null };
for (let g = 0; g < GAMES; g += 1) {
  const seed = SEED_BASE + g;
  const { actions, final } = await playGame(seed);
  summary.games += 1; summary.plies += actions.length;
  if (final.outcome.kind === 'ongoing') summary.capped += 1; else summary.decisive += 1;
  fs.appendFileSync(OUT, JSON.stringify({
    seed, generator: LABEL, modelVersion: pinnedVersion, sims: SIMS,
    actions, plies: actions.length,
    outcome: final.outcome.kind, winner: final.outcome.winner ?? null, finalPly: final.ply,
  }) + '\n');
  if ((g + 1) % 10 === 0) console.error(`[${LABEL}] ${g + 1}/${GAMES} games, ${summary.plies} plies`);
}
summary.modelVersion = pinnedVersion;
console.log(JSON.stringify(summary));
