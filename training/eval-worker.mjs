// Paired-opening match worker. Plays a slice of a match between two agents and
// reports agent A's score. Used both for candidate-vs-incumbent gating and for
// best-vs-classical-engine yardstick matches.
//
// Agent spec (JSON): {kind:'net', dir, sims, considered, cPuct} | {kind:'engine', nodes}
// Job spec (argv[2], JSON):
//   { a, b, openings:[idx...], seed, plyCap }
// Every opening is played twice, once with each agent moving first, so the pair
// is colour-balanced. Every played action is checked against legalActionCodes.
import { openingBook, wasmRelease } from './paths.mjs';
import { readFileSync } from 'node:fs';

const BOOK = openingBook;

const { createInitialState, applyAction, decodeAction, legalActionCodes } =
  await import('../js/normal-duel-engine.mjs');
const { createLcg32 } = await import('../js/lcg32.mjs');

const job = JSON.parse(process.argv[2]);
const book = JSON.parse(readFileSync(BOOK, 'utf8'));
const config = book.config;
const plyCap = job.plyCap ?? 200;

// --- agent construction -------------------------------------------------
let wasmReady = null;
const loadWasm = async () => {
  if (wasmReady) return wasmReady;
  const releaseDir = wasmRelease;
  const wasm = await import(`${releaseDir}/normal-duel-wasm.mjs`);
  await wasm.default({ module_or_path: readFileSync(`${releaseDir}/normal-duel-wasm_bg.wasm`) });
  wasmReady = wasm;
  return wasm;
};

const makeAgent = async (spec) => {
  if (spec.kind === 'engine') {
    const wasm = await loadWasm();
    return (state) => {
      const out = JSON.parse(wasm.normalDuelSearchNodes(
        JSON.stringify({ config, state, nodeBudget: spec.nodes })
      ));
      if (!Number.isSafeInteger(out.actionCode)) {
        throw new Error(`engine returned no actionCode: ${JSON.stringify(out)}`);
      }
      return out.actionCode;
    };
  }
  if (spec.kind !== 'net') throw new Error(`unknown agent kind ${spec.kind}`);
  const { loadWeights, createNetworkEvaluator } =
    await import('../js/normal-duel-nn-runtime.mjs');
  const { puctSearch } = await import('../js/normal-duel-puct-search.mjs');
  const weights = loadWeights(
    readFileSync(`${spec.dir}/weights.manifest.json`, 'utf8'),
    readFileSync(`${spec.dir}/weights.bin`)
  );
  const evaluate = createNetworkEvaluator(weights);
  return (state, random) => puctSearch({
    config,
    state,
    evaluate,
    simulations: spec.sims,
    maxConsidered: spec.considered,
    cPuct: spec.cPuct,
    random
  }).actionCode;
};

const agentA = await makeAgent(job.a);
const agentB = await makeAgent(job.b);

// --- match --------------------------------------------------------------
let aPoints = 0;
let games = 0;
let wins = 0;
let draws = 0;
let losses = 0;
let plyTotal = 0;

for (const index of job.openings) {
  const opening = book.openings[index % book.openings.length];
  for (const swap of [0, 1]) {
    // Same seed for both halves of a pair: the only difference between the two
    // games is which agent holds which colour.
    const random = createLcg32(((job.seed + index * 2 + swap) >>> 0) || 1);
    let state = createInitialState(config);
    for (const code of opening.actionCodes) {
      if (!legalActionCodes(config, state).includes(code)) {
        throw new Error(`illegal book code ${code} in ${opening.id}`);
      }
      state = applyAction(config, state, decodeAction(config, code));
    }
    // swap=0: A holds side 'A'. swap=1: A holds the other side.
    const aSide = swap === 0 ? 'A' : 'B';
    while (state.outcome.kind === 'ongoing' && state.ply < plyCap) {
      const mover = state.position.turn === aSide ? agentA : agentB;
      const code = mover(state, random);
      if (!legalActionCodes(config, state).includes(code)) {
        throw new Error(`agent proposed illegal action ${code}`);
      }
      state = applyAction(config, state, decodeAction(config, code));
    }
    const outcome = state.outcome;
    games += 1;
    plyTotal += state.ply;
    if (outcome.kind === 'win') {
      if (outcome.winner === aSide) { aPoints += 1; wins += 1; } else { losses += 1; }
    } else {
      aPoints += 0.5;
      draws += 1;
    }
  }
}

process.stdout.write(JSON.stringify({ games, aPoints, wins, draws, losses, plyTotal }));
