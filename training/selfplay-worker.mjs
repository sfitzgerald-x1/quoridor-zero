// Self-play shard worker. Generates games with the real network and writes JSONL
// records the trainer consumes. Rules come from the repo engine; nothing here
// reimplements them.
import { repoRoot } from './paths.mjs';
import { readFileSync, writeFileSync } from 'node:fs';

const RL = repoRoot;
const { selfPlayGame } = await import('../js/normal-duel-gumbel-search.mjs');
const { loadWeights, createNetworkEvaluator } = await import('../js/normal-duel-nn-runtime.mjs');
const { legalMaskFloat } = await import('../js/normal-duel-nn-encoding.mjs');
const { createInitialState, applyAction, decodeAction } = await import('../js/normal-duel-engine.mjs');

const [weightsDir, outPath, seedStart, games, sims, considered] = process.argv.slice(2);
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
for (let g = 0; g < Number(games); g += 1) {
  const game = selfPlayGame({
    config,
    evaluate,
    simulations: Number(sims),
    maxConsidered: Number(considered),
    seed: (Number(seedStart) + g) >>> 0,
    plyCap: 200
  });
  outcomes[game.outcome.kind] = (outcomes[game.outcome.kind] ?? 0) + 1;
  plyTotal += game.finalPly;

  // Re-walk the game so each record carries the legal mask for its own state.
  let state = createInitialState(config);
  for (const ply of game.plies) {
    lines.push(JSON.stringify({
      features: Array.from(ply.features),
      policyTarget: Array.from(ply.policyTarget),
      legalMask: Array.from(legalMaskFloat(config, state)),
      z: ply.z
    }));
    state = applyAction(config, state, decodeAction(config, ply.actionCode));
  }
}

writeFileSync(outPath, `${lines.join('\n')}\n`);
process.stdout.write(JSON.stringify({
  outPath, games: Number(games), positions: lines.length, plyTotal, outcomes
}));
