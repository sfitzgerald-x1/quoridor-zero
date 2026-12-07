// Verification for the native-PUCT-tree-on-GPU-inference wiring.
//
// Run against a local or remote inference server serving a 10-plane checkpoint.
//
//   1. does the native tree run at all when its evaluator is the GPU server
//   2. does it choose the JS tree's move, same state, same seed, same weights
//
// (2) is the assertion, not a report line. The two trees are already proven
// equal on a mock evaluator (`tests/normal-duel-wasm-search-wrapper-parity`,
// `rust/normal-duel-core/tests/js_puct_parity.rs`), so a disagreement here is
// not a search difference -- it is this wiring feeding the tree something the
// JS path was not fed: wrong feature stride, wrong mask alignment, unmasked
// logits, a value in the wrong frame. Which is exactly what needs catching.
//
// Then it times one full game per tree with the network in the loop, because
// the tree-only 325x was measured against a mock and is not the number anyone
// will actually get.
import { openingBook, wasmRelease } from './paths.mjs';
import { readFileSync } from 'node:fs';

const RELEASE = wasmRelease;
const URL_ = process.env.QZ_INFERENCE_URL || 'http://127.0.0.1:8080';
const SIMS = Number(process.env.QZ_SIMS ?? 128);
const CONSIDERED = Number(process.env.QZ_CONSIDERED ?? 16);
const PARITY_PLIES = Number(process.env.QZ_PARITY_PLIES ?? 8);
const TIMED_PLIES = Number(process.env.QZ_TIMED_PLIES ?? 0); // 0 = to game end

const { puctSearch } = await import('../js/normal-duel-puct-search.mjs');
const { loadWasmPuct, wasmPuctSearch } = await import('../js/normal-duel-wasm-puct-search.mjs');
const { createInitialState, legalActionCodes, decodeAction, applyLegalAction } =
  await import('../js/normal-duel-engine.mjs');
const { createLcg32 } = await import('../js/lcg32.mjs');
const { NN_INPUT_PLANES } = await import('../js/normal-duel-nn-encoding.mjs');
const { encodeState, legalMaskFloat } = await import('../js/normal-duel-nn-encoding.mjs');
const { createRemoteNetworkEvaluator, probeInference } =
  await import('./milestone-remote-eval.mjs');

const CONFIG = Object.freeze(JSON.parse(readFileSync(openingBook, 'utf8')).config);
const say = (line) => process.stdout.write(`${line}\n`);

const health = await probeInference(URL_);
say(`server ${URL_}: ${JSON.stringify(health)}`);
say(`encoder planes: ${NN_INPUT_PLANES}, featureLen ${NN_INPUT_PLANES * CONFIG.rows * CONFIG.columns}`);

const remote = await createRemoteNetworkEvaluator({
  url: URL_,
  encodeState,
  legalMaskFloat,
  featureLen: NN_INPUT_PLANES * CONFIG.rows * CONFIG.columns,
  requireVersion: process.env.QZ_REQUIRE_MODEL_VERSION || ''
});
if (typeof remote.evaluateFeatures !== 'function') {
  throw new Error('remote evaluator exposes no evaluateFeatures -- the wiring is not in this copy');
}
const handle = await loadWasmPuct(RELEASE);

// The wasm tree is the authority on how wide a leaf is. If it disagrees with
// the encoder, every request is cut at the wrong stride and the server returns
// a policy over garbage that still looks like a policy.
say('wasm loaded; running parity walk');

/** One pseudo-random legal line, the same spread the wrapper parity test uses. */
function statesAlongALine(count, seed) {
  const random = createLcg32(seed);
  const states = [];
  let state = createInitialState(CONFIG);
  while (states.length < count) {
    if (state.outcome.kind !== 'ongoing') break;
    states.push(state);
    const legal = legalActionCodes(CONFIG, state);
    state = applyLegalAction(CONFIG, state, decodeAction(CONFIG, legal[random() % legal.length]));
  }
  return states;
}

/* ------------------------------------------------------------------ *
 * (2) same state, same seed, same weights -> same move
 * ------------------------------------------------------------------ */
let mismatches = 0;
let valueMaxAbsDelta = 0;
const states = statesAlongALine(PARITY_PLIES, 0x5eed1234);
for (const [index, state] of states.entries()) {
  const seed = (1_000_003 + index * 7919 + SIMS * 104_729) >>> 0;
  const js = puctSearch({
    config: CONFIG,
    state,
    evaluate: remote.evaluate,
    simulations: SIMS,
    maxConsidered: CONSIDERED,
    random: createLcg32(seed)
  });
  const rust = wasmPuctSearch({
    handle,
    config: CONFIG,
    state,
    evaluateFeatures: remote.evaluateFeatures,
    simulations: SIMS,
    maxConsidered: CONSIDERED,
    seed
  });
  const delta = Math.abs(rust.rootValue - js.rootValue);
  if (delta > valueMaxAbsDelta) valueMaxAbsDelta = delta;
  const agree = rust.actionCode === js.actionCode;
  if (!agree) mismatches += 1;
  say(`  ply ${index}: js=${js.actionCode} rust=${rust.actionCode} ${agree ? 'OK' : 'MISMATCH'}`
    + ` rootValue js=${js.rootValue.toFixed(6)} rust=${rust.rootValue.toFixed(6)} d=${delta.toExponential(2)}`
    + ` sims=${js.simulationsUsed}/${rust.simulationsUsed}`);
}
say(`parity: ${states.length - mismatches}/${states.length} plies chose the same move,`
  + ` max |rootValue delta| = ${valueMaxAbsDelta.toExponential(3)}`);

/* ------------------------------------------------------------------ *
 * per-game time WITH the GPU network in the loop
 * ------------------------------------------------------------------ */
function playGame(kind, seed) {
  const random = createLcg32(seed);
  let state = createInitialState(CONFIG);
  let plies = 0;
  const started = process.hrtime.bigint();
  const callsAtStart = remote.stats.calls;
  while (state.outcome.kind === 'ongoing' && (TIMED_PLIES === 0 || plies < TIMED_PLIES)) {
    const result = kind === 'js'
      ? puctSearch({
        config: CONFIG,
        state,
        evaluate: remote.evaluate,
        simulations: SIMS,
        maxConsidered: CONSIDERED,
        random
      })
      : wasmPuctSearch({
        handle,
        config: CONFIG,
        state,
        evaluateFeatures: remote.evaluateFeatures,
        simulations: SIMS,
        maxConsidered: CONSIDERED,
        seed: random() >>> 0
      });
    state = applyLegalAction(CONFIG, state, decodeAction(CONFIG, result.actionCode));
    plies += 1;
  }
  const seconds = Number(process.hrtime.bigint() - started) / 1e9;
  const calls = remote.stats.calls - callsAtStart;
  return { kind, seconds, plies, calls, outcome: state.outcome.kind };
}

const gameSeed = 0xc0ffee >>> 0;
const jsGame = playGame('js', gameSeed);
say(`js   tree: ${jsGame.seconds.toFixed(2)}s over ${jsGame.plies} plies`
  + ` (${jsGame.calls} inference calls, outcome=${jsGame.outcome})`);
const rustGame = playGame('rust', gameSeed);
say(`rust tree: ${rustGame.seconds.toFixed(2)}s over ${rustGame.plies} plies`
  + ` (${rustGame.calls} inference calls, outcome=${rustGame.outcome})`);
// Per-ply, not per-game: the two lines can end on different plies.
const jsPerPly = jsGame.seconds / jsGame.plies;
const rustPerPly = rustGame.seconds / rustGame.plies;
say(`per-ply: js ${(jsPerPly * 1000).toFixed(1)}ms, rust ${(rustPerPly * 1000).toFixed(1)}ms`
  + ` -> ${(jsPerPly / rustPerPly).toFixed(2)}x`);
say(`inference wait total: ${(Number(remote.stats.waitNs) / 1e9).toFixed(2)}s over ${remote.stats.calls} calls`
  + ` (${(Number(remote.stats.waitNs) / 1e6 / remote.stats.calls).toFixed(2)}ms/call)`);

remote.close();
if (mismatches > 0) {
  say(`FAIL: ${mismatches} ply(s) disagreed with the JS tree`);
  process.exit(1);
}
say('PASS');
