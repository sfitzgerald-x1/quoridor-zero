// Splits the milestone-eval per-simulation cost into (a) the JS PUCT tree and
// (b) the network evaluation, using the parity mock evaluator so there is no
// GPU term at all. Whatever the tree costs here is the term a Rust tree could
// remove; the GPU round trip is untouched by moving the tree.


const { applyAction, createInitialState, policySize, legalActionCodes } =
  await import('../js/normal-duel-engine.mjs');
const { createLcg32 } = await import('../js/lcg32.mjs');
const { puctSearch } = await import('../js/normal-duel-puct-search.mjs');
const { mockEvaluator } = await import('../js/normal-duel-mock-evaluator.mjs');
const { encodeState } = await import('../js/normal-duel-nn-encoding.mjs');

const CONFIG = Object.freeze({
  ruleset: 'normal-duel-v1', rows: 9, columns: 9,
  start: { A: { r: 8, c: 4 }, B: { r: 0, c: 4 } },
  goalRows: { A: 0, B: 8 }, initialStock: { A: 10, B: 10 },
  jumpRule: 'permissive-adjacent-exit-v1', repetitionThreshold: 3, plyCap: 200, firstPlayer: 'A'
});

const pawn = (r, c) => ({ kind: 'pawn', to: { r, c } });
const wall = (text) => ({ kind: 'wall', wall: text });
const play = (actions) =>
  actions.reduce((s, a) => applyAction(CONFIG, s, a), createInitialState(CONFIG));

const STATES = [
  { name: 'opening', state: createInitialState(CONFIG) },
  { name: 'midgame', state: play([pawn(7, 4), pawn(1, 4), wall('H-3-3'), wall('V-5-2'), pawn(6, 4), pawn(2, 4)]) },
  { name: 'walled', state: play([
    pawn(7, 4), pawn(1, 4), wall('H-3-3'), wall('V-5-2'), pawn(6, 4), pawn(2, 4),
    wall('H-6-1'), wall('V-2-6'), pawn(5, 4), pawn(3, 4), wall('H-4-5'), wall('V-7-3')
  ]) }
];

const SIMS = Number(process.env.SIMS || 128);
const CONSIDERED = Number(process.env.CONSIDERED || 32);

console.log(`config 9x9, policySize=${policySize(CONFIG)}, sims=${SIMS}, maxConsidered=${CONSIDERED}`);
console.log(`encoder planes: ${encodeState(CONFIG, STATES[0].state).length / 81}\n`);

// --- 1. the mock evaluator alone, to subtract it out -------------------------
for (const { name, state } of STATES) {
  const N = 2000;
  const t0 = process.hrtime.bigint();
  for (let i = 0; i < N; i += 1) mockEvaluator(CONFIG, state);
  const us = Number(process.hrtime.bigint() - t0) / 1000 / N;
  console.log(`evaluator-only  ${name.padEnd(8)} ${us.toFixed(1)} us/call  (${legalActionCodes(CONFIG, state).length} legal)`);
}
console.log();

// --- 2. full JS puctSearch, one search-to-move ------------------------------
let totalMs = 0;
let totalSims = 0;
for (const { name, state } of STATES) {
  const REPS = Number(process.env.REPS || 12);
  // warm up so this is steady-state JIT, not first-call cost
  for (let i = 0; i < 3; i += 1) {
    puctSearch({ config: CONFIG, state, evaluate: mockEvaluator, simulations: SIMS, maxConsidered: CONSIDERED, random: createLcg32(12345) });
  }
  const t0 = process.hrtime.bigint();
  let used = 0;
  for (let i = 0; i < REPS; i += 1) {
    const r = puctSearch({
      config: CONFIG, state, evaluate: mockEvaluator,
      simulations: SIMS, maxConsidered: CONSIDERED, random: createLcg32(12345 + i)
    });
    used = r.simulationsUsed;
  }
  const ms = Number(process.hrtime.bigint() - t0) / 1e6 / REPS;
  totalMs += ms;
  totalSims += used;
  console.log(`js puctSearch   ${name.padEnd(8)} ${ms.toFixed(1)} ms/move  ${(ms / Math.max(1, used)).toFixed(3)} ms/sim  (simsUsed=${used})`);
}

const avgMove = totalMs / STATES.length;
console.log(`\nmean JS search-to-move: ${avgMove.toFixed(1)} ms  ->  ${(avgMove * 48 / 1000).toFixed(1)} s over 48 moves/game`);
console.log('(this is the ZERO-GPU tree+evaluator term: the ceiling on what a Rust tree can remove)');
