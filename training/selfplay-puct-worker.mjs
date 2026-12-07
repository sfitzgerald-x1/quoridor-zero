// Self-play shard worker driven by the REAL PUCT tree search (`selfPlayGamePuct`
// from js/normal-duel-puct-search.mjs), not the depth-1 Gumbel root search used
// by selfplay-worker.mjs. Record shape is byte-identical to what
// selfplay-worker.mjs / bootstrap-worker.mjs emit, so train.py needs no change.
//
// Rules, legality and search all come from the repo engine; nothing here
// reimplements them.
import { repoRoot } from './paths.mjs';
import { readFileSync, writeFileSync, renameSync } from 'node:fs';

const RL = repoRoot;
const { selfPlayGamePuct } = await import('../js/normal-duel-puct-search.mjs');
const { loadWeights, createNetworkEvaluator } = await import('../js/normal-duel-nn-runtime.mjs');
const { legalMaskFloat } = await import('../js/normal-duel-nn-encoding.mjs');
const { createInitialState, applyAction, decodeAction } = await import('../js/normal-duel-engine.mjs');

const [weightsDir, outPath, seedStart, gamesArg, simsArg, consideredArg, plyCapArg, cPuctArg] =
  process.argv.slice(2);
const games = Number(gamesArg);
const plyCap = Number(plyCapArg ?? 200);
const cPuct = cPuctArg === undefined || cPuctArg === '' ? undefined : Number(cPuctArg);

const config = JSON.parse(
  readFileSync(`${RL}/tests/fixtures/normal-duel-balanced-openings-v1.json`, 'utf8')
).config;

const weights = loadWeights(
  readFileSync(`${weightsDir}/weights.manifest.json`, 'utf8'),
  readFileSync(`${weightsDir}/weights.bin`)
);
const evaluate = createNetworkEvaluator(weights);

const lines = [];
let plyTotal = 0;
const outcomes = { win: 0, draw: 0, ongoing: 0 };
const zCounts = { '-1': 0, 0: 0, 1: 0 };

for (let g = 0; g < games; g += 1) {
  // One seed per game, derived from the shard's disjoint range: the whole run is
  // reproducible from (seedStart, games, sims, considered).
  const game = selfPlayGamePuct({
    config,
    evaluate,
    simulations: Number(simsArg),
    maxConsidered: Number(consideredArg),
    cPuct,
    seed: (Number(seedStart) + g) >>> 0,
    plyCap
  });
  outcomes[game.outcome.kind] = (outcomes[game.outcome.kind] ?? 0) + 1;
  plyTotal += game.finalPly;

  // Re-walk the game so each record carries the legal mask for its own state.
  let state = createInitialState(config);
  for (const ply of game.plies) {
    zCounts[ply.z] += 1;
    lines.push(JSON.stringify({
      features: Array.from(ply.features),
      policyTarget: Array.from(ply.policyTarget),
      legalMask: Array.from(legalMaskFloat(config, state)),
      z: ply.z
    }));
    state = applyAction(config, state, decodeAction(config, ply.actionCode));
  }
}

// Atomic shard write: build the whole file, then rename into place, so a killed
// worker never leaves a half-written shard for the trainer to read.
const tmpPath = `${outPath}.tmp`;
writeFileSync(tmpPath, `${lines.join('\n')}\n`);
renameSync(tmpPath, outPath);

process.stdout.write(JSON.stringify({
  outPath, games, positions: lines.length, plyTotal, outcomes, zCounts
}));
