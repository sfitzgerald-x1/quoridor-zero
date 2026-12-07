// Supervised bootstrap shard worker. Distils the classical alpha-beta engine
// (the WASM release) into the same JSONL records selfplay-worker.mjs emits, so
// train.py needs no change.
//
// Motivation: Gumbel self-play from an untrained net drew 94% of games, so z was
// ~90% zeros and carried no value signal. Behaviour-cloning the classical engine gives a competent policy prior and a real value signal.
// Rules and legality come only from the engine; nothing here reimplements them.
import { openingBook, wasmRelease } from './paths.mjs';
import { readFileSync, writeFileSync, renameSync } from 'node:fs';

const BOOK = openingBook;

const { createInitialState, applyAction, decodeAction, legalActionCodes } =
  await import('../js/normal-duel-engine.mjs');
const { encodeState, legalMaskFloat, encodeLegalPolicyTarget } =
  await import('../js/normal-duel-nn-encoding.mjs');
const { createLcg32 } = await import('../js/lcg32.mjs');

const [outPath, seedStart, gamesArg, openingStart, nodeBudgetArg, epsilonArg, plyCapArg] =
  process.argv.slice(2);
const games = Number(gamesArg);
const nodeBudget = Number(nodeBudgetArg);
const epsilon = Number(epsilonArg);
const plyCap = Number(plyCapArg);

const book = JSON.parse(readFileSync(BOOK, 'utf8'));
const openings = book.openings;
const config = book.config;

const releaseDir = wasmRelease;
const wasm = await import(`${releaseDir}/normal-duel-wasm.mjs`);
await wasm.default({ module_or_path: readFileSync(`${releaseDir}/normal-duel-wasm_bg.wasm`) });

const expertMove = (state) => {
  const out = JSON.parse(wasm.normalDuelSearchNodes(JSON.stringify({ config, state, nodeBudget })));
  if (!Number.isSafeInteger(out.actionCode)) throw new Error(`engine returned no actionCode: ${JSON.stringify(out)}`);
  return out.actionCode;
};

const lines = [];
let plyTotal = 0;
let nodeTotal = 0;
let randomPlies = 0;
const outcomes = { win: 0, draw: 0, ongoing: 0 };
const zCounts = { '-1': 0, 0: 0, 1: 0 };
const reasons = {};

for (let g = 0; g < games; g += 1) {
  // Every stochastic choice in this game comes from this stream, so the whole
  // run is reproducible from (seed, games, epsilon, nodeBudget).
  const rng = createLcg32((Number(seedStart) + g) >>> 0);
  const opening = openings[(Number(openingStart) + g) % openings.length];

  let state = createInitialState(config);
  for (const code of opening.actionCodes) {
    if (!legalActionCodes(config, state).includes(code)) throw new Error(`illegal book code ${code} in ${opening.id}`);
    state = applyAction(config, state, decodeAction(config, code));
  }

  const records = [];
  while (state.outcome.kind === 'ongoing' && state.ply < plyCap) {
    const legal = legalActionCodes(config, state);
    if (legal.length === 0) throw new Error('ongoing state with no legal actions');

    const expert = expertMove(state);
    if (!legal.includes(expert)) throw new Error(`engine proposed illegal action ${expert}`);

    // DAgger-style labelling: the policy target is ALWAYS the expert's preferred
    // move for the state actually visited, even on plies where epsilon made us
    // play something else. The expert therefore labels states it would never
    // reach on its own, which is what makes the clone robust off its own
    // trajectory instead of only along the single deterministic engine line.
    records.push({
      features: Array.from(encodeState(config, state)),
      policyTarget: Array.from(encodeLegalPolicyTarget(config, state, { [expert]: 1 })),
      legalMask: Array.from(legalMaskFloat(config, state)),
      turn: state.position.turn
    });

    let played = expert;
    if (epsilon > 0 && rng() / 0x1_0000_0000 < epsilon) {
      played = legal[rng() % legal.length];
      randomPlies += 1;
    }
    if (!legal.includes(played)) throw new Error(`attempted illegal action ${played}`);
    state = applyAction(config, state, decodeAction(config, played));
    nodeTotal += 1;
  }

  const outcome = state.outcome;
  outcomes[outcome.kind] = (outcomes[outcome.kind] ?? 0) + 1;
  if (outcome.reason) reasons[outcome.reason] = (reasons[outcome.reason] ?? 0) + 1;
  plyTotal += state.ply;

  // z is from the side-to-move perspective at that ply, assigned after the game.
  for (const record of records) {
    const z = outcome.kind === 'win' ? (outcome.winner === record.turn ? 1 : -1) : 0;
    zCounts[z] += 1;
    lines.push(JSON.stringify({
      features: record.features,
      policyTarget: record.policyTarget,
      legalMask: record.legalMask,
      z
    }));
  }
}

// Atomic shard write: build the whole file, then rename into place.
const tmpPath = `${outPath}.tmp`;
writeFileSync(tmpPath, `${lines.join('\n')}\n`);
renameSync(tmpPath, outPath);

process.stdout.write(JSON.stringify({
  outPath, games, positions: lines.length, plyTotal, searchedPlies: nodeTotal,
  randomPlies, outcomes, reasons, zCounts, releaseDir
}));
