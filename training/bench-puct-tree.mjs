/**
 * A/B the JS PUCT tree against the native one on IDENTICAL inputs.
 *
 * Method
 * ------
 * A projection is not a measurement, so this plays a real game. One game is
 * played through with the JS tree, timing every `puctSearch` call and recording
 * the state it searched from. The recorded states are then replayed through the
 * wasm wrapper at the same simulations, the same maxConsidered, the same seed
 * and the same weights. Both trees therefore search the same positions with the
 * same network, and the per-game number is the sum over the game's plies.
 *
 * Replaying the JS game's states (rather than letting the Rust tree play its
 * own) is deliberate: two independently played games differ in length and in
 * position complexity, which is exactly the confound that would make the
 * comparison meaningless.
 *
 * The network is the scalar JS forward pass on both sides, so the network cost
 * is paid identically and what the difference isolates is the tree.
 *
 *   node bench-puct-tree.mjs --weights run/weights/iter-000 [--sims 128] [--considered 8]
 *                            [--plies 48] [--games 1]
 */
import { repoRoot, wasmRelease } from './paths.mjs';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const RL = repoRoot;
const RELEASE = wasmRelease;

const argv = process.argv.slice(2);
const arg = (name, fallback) => {
  const i = argv.indexOf(`--${name}`);
  return i === -1 ? fallback : argv[i + 1];
};
const num = (name, fallback) => Number(arg(name, fallback));

const CFG = {
  weights: arg('weights', join(HERE, 'run', 'weights', 'iter-000')),
  sims: num('sims', 128),
  considered: num('considered', 8),
  plies: num('plies', 48),
  games: num('games', 1),
  seed: num('seed', 1000003)
};

const { applyLegalAction, createInitialState, decodeAction, legalActionCodes } =
  await import('../js/normal-duel-engine.mjs');
const { createLcg32 } = await import('../js/lcg32.mjs');
const { puctSearch } = await import('../js/normal-duel-puct-search.mjs');
const { loadWeights, createNetworkEvaluator, createFeatureEvaluator } =
  await import('../js/normal-duel-nn-runtime.mjs');
const { loadWasmPuct, wasmPuctSearch } = await import('../js/normal-duel-wasm-puct-search.mjs');

const CONFIG = Object.freeze({
  ruleset: 'normal-duel-v1',
  rows: 9,
  columns: 9,
  start: { A: { r: 8, c: 4 }, B: { r: 0, c: 4 } },
  goalRows: { A: 0, B: 8 },
  initialStock: { A: 10, B: 10 },
  jumpRule: 'permissive-adjacent-exit-v1',
  repetitionThreshold: 3,
  plyCap: 200,
  firstPlayer: 'A'
});

const say = (msg) => process.stdout.write(`${msg}\n`);

/**
 * `--evaluator network` is the real trunk; it requires a checkpoint whose plane
 * count matches the resolved encoder. `--evaluator mock` is the shared parity
 * evaluator, byte-identical between the two paths and cheap, which isolates the
 * TREE: the network term is the same work on either side, so excluding it does
 * not favour one tree, it only removes the constant they share.
 */
let evaluate;
let evaluateFeatures;
if (arg('evaluator', 'network') === 'mock') {
  const { hashFeatures, mix32, mockEvaluator } =
    await import('../js/normal-duel-mock-evaluator.mjs');
  const unit = (word) => (word >>> 8) / 16777216;
  evaluate = mockEvaluator;
  evaluateFeatures = (features, _mask, policyOut) => {
    const hash = hashFeatures(features);
    for (let code = 0; code < policyOut.length; code += 1) {
      policyOut[code] = unit(mix32((hash ^ Math.imul(code, 0x9e3779b1)) >>> 0));
    }
    return unit(mix32((hash ^ 0xdeadbeef) >>> 0)) * 2 - 1;
  };
  say('bench: evaluator=mock (tree time only; the network term is excluded)');
} else {
  const manifestSource = readFileSync(join(CFG.weights, 'weights.manifest.json'), 'utf8');
  const { NN_INPUT_PLANES } = await import('../js/normal-duel-nn-encoding.mjs');
  const checkpointPlanes = JSON.parse(manifestSource)?.input?.planes;
  // Without this the JS path silently feeds a 810-float encoding to a trunk
  // built for 648 and reports a time for a forward pass that computed nonsense.
  if (checkpointPlanes !== NN_INPUT_PLANES) {
    throw new Error(`plane mismatch: checkpoint ${CFG.weights} is ${checkpointPlanes}-plane, `
      + `the encoder at ${RL} produces ${NN_INPUT_PLANES}. Use a matching checkpoint `
      + 'or --evaluator mock.');
  }
  const weights = loadWeights(manifestSource, readFileSync(join(CFG.weights, 'weights.bin')));
  // Same weights, two entry points into the same forward pass: the state-shaped
  // one the JS tree needs and the feature-shaped one the native tree needs.
  evaluate = createNetworkEvaluator(weights);
  evaluateFeatures = createFeatureEvaluator(weights);
}
const handle = await loadWasmPuct(RELEASE);

say(`bench: weights=${CFG.weights} sims=${CFG.sims} considered=${CFG.considered} `
  + `plies<=${CFG.plies} games=${CFG.games}`);

const totals = { js: 0, rust: 0, plies: 0, agree: 0 };

for (let game = 0; game < CFG.games; game += 1) {
  const gameSeed = (CFG.seed + game * 100_003) >>> 0;

  /* ---- pass 1: play the game with the JS tree, timing each search ---- */
  const searched = [];
  let state = createInitialState(CONFIG);
  let jsSeconds = 0;
  for (let ply = 0; ply < CFG.plies && state.outcome.kind === 'ongoing'; ply += 1) {
    // One fresh stream per ply, so the recorded seed reproduces the search in
    // isolation on replay. The Rust wrapper is seeded per search by construction.
    const seed = (gameSeed + ply * 7919) >>> 0;
    const started = performance.now();
    const result = puctSearch({
      config: CONFIG,
      state,
      evaluate,
      simulations: CFG.sims,
      maxConsidered: CFG.considered,
      random: createLcg32(seed)
    });
    jsSeconds += (performance.now() - started) / 1000;
    searched.push({ state, seed, actionCode: result.actionCode });
    state = applyLegalAction(CONFIG, state, decodeAction(CONFIG, result.actionCode));
  }

  /* ---- pass 2: replay the same states through the native tree ---- */
  let rustSeconds = 0;
  let agree = 0;
  for (const entry of searched) {
    const started = performance.now();
    const result = wasmPuctSearch({
      handle,
      config: CONFIG,
      state: entry.state,
      evaluateFeatures,
      simulations: CFG.sims,
      maxConsidered: CFG.considered,
      seed: entry.seed
    });
    rustSeconds += (performance.now() - started) / 1000;
    if (!legalActionCodes(CONFIG, entry.state).includes(result.actionCode)) {
      throw new Error(`illegal action from native tree at ply ${agree}`);
    }
    if (result.actionCode === entry.actionCode) agree += 1;
  }

  const plies = searched.length;
  totals.js += jsSeconds;
  totals.rust += rustSeconds;
  totals.plies += plies;
  totals.agree += agree;
  say(`game ${game}: plies=${plies}  js=${jsSeconds.toFixed(2)}s `
    + `(${(1000 * jsSeconds / plies).toFixed(1)} ms/ply)  `
    + `rust=${rustSeconds.toFixed(2)}s (${(1000 * rustSeconds / plies).toFixed(1)} ms/ply)  `
    + `speedup=${(jsSeconds / rustSeconds).toFixed(2)}x  `
    + `same move ${agree}/${plies}`);
}

const perGame = (seconds) => (seconds / CFG.games).toFixed(2);
say('');
say(`RESULT over ${CFG.games} game(s), ${totals.plies} plies, sims=${CFG.sims}:`);
say(`  JS tree   : ${perGame(totals.js)} s/game  (${(1000 * totals.js / totals.plies).toFixed(1)} ms/ply)`);
say(`  Rust tree : ${perGame(totals.rust)} s/game  (${(1000 * totals.rust / totals.plies).toFixed(1)} ms/ply)`);
say(`  speedup   : ${(totals.js / totals.rust).toFixed(2)}x  (saves ${((totals.js - totals.rust) / CFG.games).toFixed(2)} s/game)`);
say(`  same move : ${totals.agree}/${totals.plies} plies`);
