// A direct, PAIRED match between two served networks -- the primary readout for the
// wall-phase A/B (WALL-PHASE-PLAN section 4-C).
//
//   node distributed/ab-match.mjs \
//     --url-a http://127.0.0.1:8080 --label-a aux --require-a wp-aux-iter-015 \
//     --url-b http://127.0.0.1:8081 --label-b ctl --require-b wp-ctl-iter-015 \
//     --pairs 500 --sims 128 --out runs/wallphase-ab/m15.jsonl
//
// WHY NOT THE POOL. pool-roundrobin ranks a pool by Bradley-Terry over many pairs, and
// the milestone evaluator plays fixed reference opponents (selfprev resolves inside ONE run).
// Neither can answer "is arm A better than arm B", which is the only question Track C
// asks. Anchoring both arms against 051 or 000 instead would put the comparison where
// both score ~0.9 and per-edge variance balloons; anchoring against their shared seed
// puts it at ~50% by construction. Playing them against EACH OTHER is the read with
// power.
//
// PAIRED, and that is the point. Every pair plays the SAME seed twice with the seats
// swapped, so the first-move advantage -- measured at 0.581 in this game, larger than any
// effect we are hunting -- cancels within the pair instead of being averaged over and
// hoped away. The confidence interval is computed over PAIRS, not games: the two games of
// a pair share an opening and are not independent observations, and treating them as
// independent would narrow the interval by roughly sqrt(2) and manufacture significance.
import fs from 'node:fs';

const eng = await import('../../js/normal-duel-engine.mjs');
const enc = await import('../../js/normal-duel-nn-encoding.mjs');
const search = await import('../../js/normal-duel-gumbel-search.mjs');
const { createLcg32 } = await import('../../js/lcg32.mjs');
const { A2_CONFIG, pairedMatchStats } = await import('./a2-lib.mjs');
const { loadSearch } = await import('./search-mode.mjs');
const { makeBatchEvaluator } = await import('./infer-batch.mjs');

const args = {};
for (let i = 2; i < process.argv.length; i += 2) args[process.argv[i].replace(/^--/, '')] = process.argv[i + 1];
const A = { url: args['url-a'], label: args['label-a'] ?? 'a', require: args['require-a'] ?? null };
const B = { url: args['url-b'], label: args['label-b'] ?? 'b', require: args['require-b'] ?? null };
const PAIRS = Number(args.pairs ?? 100);
const SIMS = Number(args.sims ?? 128);
// PER SIDE, for the same reason the searcher is: a sims LADDER is a match between two
// budgets, and a single match-wide value cannot express it. --sims sets both; --sims-a /
// --sims-b override. (The searcher had this exact bug and it presented as a tidy 0.500
// null, so the pattern is now explicit rather than discovered twice.)
const SIMS_A = Number(args['sims-a'] ?? SIMS);
const SIMS_B = Number(args['sims-b'] ?? SIMS);
// Q5: play a side with NO SEARCH -- the raw policy argmax, one forward per ply.
//
// The loop's training targets ARE search outputs, so "does search beat the prior at this
// strength" is the question of whether the loop trains toward something better than
// itself. It has never been measured here. A side set policy-only uses the same served
// net as its searching opponent; the only difference is whether the move comes from the
// network's own argmax or from the search built on it.
const POLICY_ONLY_A = args['policy-only-a'] === '1';
const POLICY_ONLY_B = args['policy-only-b'] === '1';
const MAXC = Number(args.maxc ?? 6);
// PER SIDE. Fourth setting to need this (searcher, policy-only, sims, now root width),
// so it is worth naming the rule: ANY property of a PLAYER must be per side, because the
// experiment that matters is always A-versus-B on that property. A match-wide value
// cannot express the comparison, and the failure mode is always the same -- both sides
// get the same setting and the result reads as a clean, believable tie.
const MAXC_A = Number(args['maxc-a'] ?? MAXC);
const MAXC_B = Number(args['maxc-b'] ?? MAXC);
// Which search plays the games. Defaults to `gumbel` so every existing result stays
// reproducible, but the default is a DEPTH-1 search whose `sims` is inert above ~8 --
// pass --search puct for the tree. The mode is stamped into the summary because a match
// score is meaningless without knowing which of the two produced it.
// PER SIDE, not per match. The searcher is a property of the PLAYER, exactly like the
// served weights and the policy-only flag: a single match-wide searcher cannot express
// "the tree versus the depth-1 search", which is the one comparison that matters after
// discovering the eval harness never had a tree. The first cut of this had one searcher
// for both sides; with the same weights on both, that is a net playing itself, and it
// showed up as every pair splitting exactly and both games of a pair running to the same
// ply count.
//
// --search sets both (the ordinary case); --search-a / --search-b override per side.
const SEARCH_BOTH = args.search ?? 'gumbel';
const SEARCH_A = args['search-a'] ?? SEARCH_BOTH;
const SEARCH_B = args['search-b'] ?? SEARCH_BOTH;
const CPUCT = Number(args.cpuct ?? 1.4);
// Per side, by the rule above -- the fifth. cPuct is a genuine tuning knob rather than a
// constant of nature: the PUCT exploration term grows with sqrt(N), so a value tuned at a
// small budget over-explores at a large one, spending extra simulations on breadth the
// search cannot convert. Testing that requires two different values in one match.
const BATCH   = Number(args.batch ?? 1);
const VLOSS   = Number(args['virtual-loss'] ?? 0);
// PER SIDE, like every other player property here. A batch width or virtual loss
// shared by both sides cannot express the comparison it exists for -- and one
// shared searcher is exactly how this harness twice played A-vs-A while
// reporting an A/B.
const BATCH_A = Number(args['batch-a'] ?? BATCH);
// Per-side wasm release. Unset = the process-wide default (QZ_WASM_RELEASE or the
// candidate path), so a match between two ENGINES is opt-in and stamped below.
const WASM_RELEASE_A = process.env.WASM_RELEASE_A || null;
const WASM_RELEASE_B = process.env.WASM_RELEASE_B || null;
const BATCH_B = Number(args['batch-b'] ?? BATCH);
const VLOSS_A = Number(args['vl-a'] ?? VLOSS);
const VLOSS_B = Number(args['vl-b'] ?? VLOSS);
const REUSE   = args.reuse === '1';
// PER SIDE, so reuse can be measured against no-reuse in one match rather than
// across two runs whose only common ground is a seed.
const REUSE_A = args['reuse-a'] === '1' || REUSE;
const REUSE_B = args['reuse-b'] === '1' || REUSE;
const CPUCT_A = Number(args['cpuct-a'] ?? CPUCT);
const CPUCT_B = Number(args['cpuct-b'] ?? CPUCT);
const searcherA = await loadSearch(SEARCH_A, undefined, WASM_RELEASE_A || undefined);
const searcherB = await loadSearch(SEARCH_B, undefined, WASM_RELEASE_B || undefined);
// The evaluation cache. Bit-identical by construction -- a cached answer IS the
// network's answer, since the weights are fixed for a run -- so this is a runtime
// switch and never a strength one. Default on; the flag exists to measure what it
// is worth, not to choose between two players.
const CACHE = args.cache !== '0';
const BOOK_PATH = args.book ?? '';
// Balanced openings, because starting every game from the initial position makes
// a paired seat-swapped match blind to small differences. With near-equal players
// the first mover won 128 of 128 games, so every pair scored exactly 0.5 and the
// match reported 0.0 Elo with a zero-width interval -- not a measurement of
// equality but an instrument that reads zero whatever it is pointed at.
//
// Both games of a pair share one opening: that is what makes the pair a
// comparison rather than two unrelated games.
const BOOK = BOOK_PATH
  ? JSON.parse(fs.readFileSync(BOOK_PATH, 'utf8')).openings
  : null;
if (BOOK_PATH && (!Array.isArray(BOOK) || BOOK.length === 0)) {
  throw new Error(`book at ${BOOK_PATH} has no openings`);
}
// QZ_MIXSEED_BEGIN -- extracted verbatim by distributed/q5-search-vs-prior.test.mjs
/** 32-bit avalanche, so neighbouring seeds land on unrelated openings. */
function mixSeed(value) {
  let x = value >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x21f0aaad) >>> 0;
  x = Math.imul(x ^ (x >>> 15), 0x735a2d97) >>> 0;
  return (x ^ (x >>> 15)) >>> 0;
}
// QZ_MIXSEED_END

const SEED_BASE = Number(args['seed-base'] ?? 120000000);
const OUT = args.out;
if (!A.url || !B.url || !OUT) throw new Error('--url-a, --url-b and --out are required');

const checked = eng.validateConfig(A2_CONFIG);
const P = 209;

async function fetchRetry(url, opts) {
  let last;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    try { return await fetch(url, opts); } catch (err) { last = err; await new Promise((r) => setTimeout(r, 500 * (attempt + 1))); }
  }
  throw last;
}

// One evaluator per net, batched. The search asks for a whole ROUND of missing states at
// a time; sending them as one request instead of N is what the server was built for. A
// per-position request measured 39 evals/sec against a live server where the batching
// production path gets 103, and the harness was paying that 527 times per turn at 128
// sims.
const evaluators = new Map([
  [A, makeBatchEvaluator({ cache: CACHE, url: A.url, requireVersion: A.require,
      encode: (st) => enc.encodeState(checked, st),
      legalOf: (st) => eng.legalActionCodes(checked, st) })],
  [B, makeBatchEvaluator({ cache: CACHE, url: B.url, requireVersion: B.require,
      encode: (st) => enc.encodeState(checked, st),
      legalOf: (st) => eng.legalActionCodes(checked, st) })],
]);
const evaluateManyOn = (net, states) => evaluators.get(net).evaluateBatch(states);
async function evaluateOn(net, state) {
  const [one] = await evaluateManyOn(net, [state]);
  return one;
}

// gumbelRootSearch's evaluate is synchronous, so each ply is replayed until the search
// asks for nothing new -- the same convergence trick p0-blunder-run uses, and bounded the
// same way (every rerun adds at least one cached state; sims bounds the distinct states).
function cachedEvaluate(cache, misses) {
  return (cfg, state) => {
    const k = state.positionKey + '|' + state.ply;
    const hit = cache.get(k);
    if (hit) return hit;
    misses.push(state);
    return { policy: new Float32Array(P).fill(1 / P), value: 0 };
  };
}

// `first` is the net that plays as A (the seat with the first move).
async function playGame(seed, first, second, opening = null) {
  let state = eng.createInitialState(checked);
  if (opening) {
    for (const code of opening.actionCodes) {
      state = eng.applyAction(checked, state, eng.decodeAction(checked, code));
    }
    // The book carries the position its moves should produce. Checking it here
    // turns a book generated against a different ruleset into an immediate,
    // legible failure rather than a silently different set of games.
    if (opening.positionKey && state.positionKey !== opening.positionKey) {
      throw new Error(`opening ${opening.id} did not reproduce its recorded position`);
    }
  }
  // Every action code in play order. Tree reuse needs the path from a side's OLD
  // root to the current position, which is exactly the last two entries: that
  // side's previous move, then the opponent's reply.
  const played = [];
  let plies = 0;
  while (state.outcome.kind === 'ongoing' && state.ply < checked.plyCap) {
    const mover = state.position.turn === 'A' ? first : second;
    // Keyed on WHICH NET is moving, not on which seat: seats swap between the two games
    // of a pair, and a flag that followed the seat would give each net one searched game
    // and one unsearched one -- averaging the very difference the probe measures.
    const policyOnly = mover === A ? POLICY_ONLY_A : POLICY_ONLY_B;
    if (policyOnly) {
      // One forward, argmax over legal actions. No tree, no gumbel, no halving.
      const ev = await evaluateOn(mover, state);
      let best = -Infinity, code = -1;
      for (const c of eng.legalActionCodes(checked, state)) {
        if (ev.policy[c] > best) { best = ev.policy[c]; code = c; }
      }
      state = eng.applyAction(checked, state, eng.decodeAction(checked, code));
      plies += 1;
      continue;
    }
    const mySearcher = mover === A ? searcherA : searcherB;
    const moverSims = mover === A ? SIMS_A : SIMS_B;
    const moverMaxc = mover === A ? MAXC_A : MAXC_B;
    const moverCpuct = mover === A ? CPUCT_A : CPUCT_B;
    const moverBatch = mover === A ? BATCH_A : BATCH_B;
    const moverVloss = mover === A ? VLOSS_A : VLOSS_B;
    const moverReuse = mover === A ? REUSE_A : REUSE_B;
    // The two plies since this side last searched: its own previous move, then the
    // opponent's reply. That is exactly the path from its old root to this position.
    const sinceCodes = played.length >= 2 ? played.slice(-2) : null;

    // The NATIVE tree needs no replay loop: its descent is resumable, so the pump awaits
    // one evaluation per leaf. The synchronous JS searches cannot do that -- their
    // `evaluate` must return immediately -- so they replay the whole ply until the search
    // asks for nothing new, which re-runs the entire tree ~10 times per turn AND inflates
    // network calls about 4x by exploring trees built on not-yet-cached values.
    let result = null;
    if (mySearcher.needsAsync) {
      result = await mySearcher.runAsync({
        config: checked, state, simulations: moverSims, maxConsidered: moverMaxc,
        seed: (seed ^ (state.ply * 2654435761)) >>> 0, cPuct: moverCpuct,
        batch: moverBatch, virtualLoss: moverVloss,
        reuse: moverReuse, sinceCodes,
        evaluateBatchAsync: (blocks) => evaluators.get(mover).evaluateFeatureBatch(blocks),
        evaluateAsync: async (features, mask, policyOut) => {
          const [ev] = await evaluators.get(mover).evaluateFeatureBatch([features]);
          // The tree owns the mask; the masked softmax is written straight into wasm
          // memory. Illegal codes get exactly zero, not merely a small number.
          let max = -Infinity;
          for (let c = 0; c < P; c += 1) if (mask[c] > 0 && ev.logits[c] > max) max = ev.logits[c];
          let sum = 0;
          for (let c = 0; c < P; c += 1) {
            const e = mask[c] > 0 ? Math.exp(ev.logits[c] - max) : 0;
            policyOut[c] = e; sum += e;
          }
          for (let c = 0; c < P; c += 1) policyOut[c] /= sum;
          return ev.value;
        },
      });
    } else {
    const cache = new Map();
    for (let round = 0; round < moverSims + 8; round += 1) {
      const misses = [];
      // Identical random stream across reruns of the same ply, or the search tree never
      // converges to a stable evaluation set.
      const r = createLcg32((seed ^ (state.ply * 2654435761)) >>> 0);
      result = (mover === A ? searcherA : searcherB).run({
        config: checked, state, evaluate: cachedEvaluate(cache, misses),
        simulations: moverSims, maxConsidered: moverMaxc, random: r, cPuct: moverCpuct,
      });
      if (misses.length === 0) break;
      const seen = new Map();
      for (const s of misses) {
        const k = s.positionKey + '|' + s.ply;
        if (seen.has(k) || cache.has(k)) continue;
        seen.set(k, s);
      }
      const entries = [...seen.entries()];
      const evals = await evaluateManyOn(mover, entries.map(([, st]) => st));
      entries.forEach(([k], i) => cache.set(k, evals[i]));
      result = null;
    }
    if (result === null) throw new Error('search did not converge to a cached evaluation set');
    }
    played.push(result.actionCode);
    state = eng.applyAction(checked, state, eng.decodeAction(checked, result.actionCode));
    // AFTER the move, never before it. Walls are only ever added, so every cached
    // position with fewer than the current count is unreachable and its bucket can
    // go. Doing it here keeps even these few map deletes off the path to a move.
    const generation = state.position.walls.length;
    for (const evaluator of evaluators.values()) {
      evaluator.setGeneration(generation);
      evaluator.evictBelow(generation);
    }
    plies += 1;
  }
  // Score from the perspective of whichever net played seat A.
  let scoreForFirst = 0.5;
  if (state.outcome.kind === 'win') scoreForFirst = state.outcome.winner === 'A' ? 1 : 0;
  return { scoreForFirst, plies, outcome: state.outcome.kind };
}

fs.mkdirSync(OUT.replace(/\/[^/]*$/, ''), { recursive: true });
fs.writeFileSync(OUT, '');
const pairScores = [];   // A's mean score in each pair, in {0, 0.25, 0.5, 0.75, 1}
let aWins = 0, bWins = 0, draws = 0, games = 0;

for (let p = 0; p < PAIRS; p += 1) {
  const seed = (SEED_BASE + p) >>> 0;
  // HASHED, not added. `SEED_BASE + p` looks like it varies per worker, but the
  // stride of 10000 was divisible by the book size (200). An entire arm
  // sampled only 2 of 200 openings. Changing the number of pairs per worker
  // changed the opening set, confounding a width comparison by 60 Elo.
  //
  // cluster-selfplay.mjs carries this exact warning about its own book rotation,
  // for the same reason: a bare addition contributes zero rotation whenever the
  // stride divides the book size. Hashing removes the dependence on both.
  const opening = BOOK ? BOOK[mixSeed(SEED_BASE + p) % BOOK.length] : null;
  // Same seed, both seatings. A's score in game 2 is 1 - (B's score as first).
  const g1 = await playGame(seed, A, B, opening);
  const g2 = await playGame(seed, B, A, opening);
  const aScore1 = g1.scoreForFirst;
  const aScore2 = 1 - g2.scoreForFirst;
  for (const s of [aScore1, aScore2]) {
    games += 1;
    if (s === 1) aWins += 1; else if (s === 0) bWins += 1; else draws += 1;
  }
  pairScores.push((aScore1 + aScore2) / 2);
  fs.appendFileSync(OUT, JSON.stringify({
    seed, aAsFirst: aScore1, aAsSecond: aScore2, pairScore: (aScore1 + aScore2) / 2,
    plies: [g1.plies, g2.plies], outcomes: [g1.outcome, g2.outcome],
  }) + '\n');
  if ((p + 1) % 25 === 0) {
    const m = pairScores.reduce((x, y) => x + y, 0) / pairScores.length;
    console.error(`[ab] ${p + 1}/${PAIRS} pairs, A score ${(100 * m).toFixed(1)}%`);
  }
}

const stats = pairedMatchStats(pairScores);
console.log(JSON.stringify({
  a: A.label, b: B.label, requireA: A.require, requireB: B.require,
  // Per-side only: a single match-wide value in the record would be ambiguous the moment
  // the two sides differ, which is exactly when the record matters.
  simsA: SIMS_A, simsB: SIMS_B, maxConsideredA: MAXC_A, maxConsideredB: MAXC_B,
  cPuctA: CPUCT_A, cPuctB: CPUCT_B,
  batchA: BATCH_A, batchB: BATCH_B,
  wasmReleaseA: WASM_RELEASE_A, wasmReleaseB: WASM_RELEASE_B,
  reuseA: REUSE_A, reuseB: REUSE_B,
  book: BOOK_PATH || null, bookOpenings: BOOK ? BOOK.length : 0,
  evalCache: CACHE,
  virtualLossA: VLOSS_A, virtualLossB: VLOSS_B,
  // RECORDED because the result depends on them and the search description does not
  // reveal them: a policy-only side never reaches its searcher, so its `searchB` string
  // still names whatever searcher it was configured with. Reading the Q7 artifact alone,
  // `searchB: "gumbel(root-only, depth-1...)"` is indistinguishable between "B played a
  // depth-1 search" and "B played no search at all" -- a 340-Elo difference in what the
  // match means. The flags settle it in the record rather than in the job spec.
  policyOnlyA: POLICY_ONLY_A, policyOnlyB: POLICY_ONLY_B,
  searchDescA: POLICY_ONLY_A ? 'raw policy argmax (NO SEARCH)' : undefined,
  searchDescB: POLICY_ONLY_B ? 'raw policy argmax (NO SEARCH)' : undefined,
  searchA: searcherA.describe(SIMS_A, MAXC_A, CPUCT_A, BATCH_A, VLOSS_A),
  searchB: searcherB.describe(SIMS_B, MAXC_B, CPUCT_B, BATCH_B, VLOSS_B),
  aWins, bWins, draws, ...stats,
}, null, 1));
