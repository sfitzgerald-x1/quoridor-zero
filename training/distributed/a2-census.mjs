// A2, part 3: the stock-stratum census. Replays a frozen corpus and reports how much of
// real play each oracle stratum would actually cover. No network, no net, no GPU.
//
//   node distributed/a2-census.mjs --corpus runs/a2/corpus-085.jsonl
//
// This exists to size A1 BEFORE A1 is built. P0 solves total stock 0; A1 proposes to
// extend to total stock <= 1, which costs a stratified retrograde plus a solved child
// table per legal placement. If almost no real plies sit at total stock 1, that work buys
// an instrument with nothing to measure -- so the census runs first and A1 is gated on it.
// The same replay also reports how deep into the WALL phase (both players still holding
// walls) the games actually spend their time, which is the region the 370 Elo lives in.
import fs from 'node:fs';

const eng = await import('../../js/normal-duel-engine.mjs');
const { A2_CONFIG, mean } = await import('./a2-lib.mjs');

const args = {};
for (let i = 2; i < process.argv.length; i += 2) args[process.argv[i].replace(/^--/, '')] = process.argv[i + 1];
const CORPUS = args.corpus;
if (!CORPUS) throw new Error('--corpus is required');

const CONFIG = A2_CONFIG;
const checked = eng.validateConfig(CONFIG);

const rows = fs.readFileSync(CORPUS, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
const byStockSum = new Map();     // total walls in hand -> ply count
const byMinStock = new Map();     // min(stockA, stockB) -> ply count
let games = 0, plies = 0, capped = 0, decisive = 0;
let gamesReachingTotal0 = 0, gamesReachingTotal1 = 0, gamesReachingTotalLe1 = 0;
const firstPlyAtTotalLe1 = [];

for (const row of rows) {
  let state = eng.createInitialState(checked);
  let sawTotal0 = false, sawTotal1 = false, firstLe1 = null;
  for (const code of row.actions) {
    const sum = state.position.stock.A + state.position.stock.B;
    const min = Math.min(state.position.stock.A, state.position.stock.B);
    byStockSum.set(sum, (byStockSum.get(sum) ?? 0) + 1);
    byMinStock.set(min, (byMinStock.get(min) ?? 0) + 1);
    if (sum === 0) sawTotal0 = true;
    if (sum === 1) sawTotal1 = true;
    if (sum <= 1 && firstLe1 === null) firstLe1 = state.ply;
    plies += 1;
    state = eng.applyAction(checked, state, eng.decodeAction(checked, code));
  }
  if (state.outcome.kind !== row.outcome) {
    throw new Error(`corpus replay mismatch on seed ${row.seed}: engine says ${state.outcome.kind}, corpus says ${row.outcome}`);
  }
  games += 1;
  if (state.outcome.kind === 'ongoing') capped += 1; else decisive += 1;
  if (sawTotal0) gamesReachingTotal0 += 1;
  if (sawTotal1) gamesReachingTotal1 += 1;
  if (sawTotal0 || sawTotal1) { gamesReachingTotalLe1 += 1; firstPlyAtTotalLe1.push(firstLe1); }
}

const pct = (n) => (plies ? +(100 * n / plies).toFixed(2) : 0);
const total0 = byStockSum.get(0) ?? 0;
const total1 = byStockSum.get(1) ?? 0;

console.log(JSON.stringify({
  corpus: CORPUS, games, plies, decisive, capped,
  meanPliesPerGame: +(plies / Math.max(games, 1)).toFixed(1),
  strata: {
    // What P0 already covers, what A1 would add, and what neither reaches.
    total0: { plies: total0, pctOfPlies: pct(total0), gamesReaching: gamesReachingTotal0 },
    total1: { plies: total1, pctOfPlies: pct(total1), gamesReaching: gamesReachingTotal1 },
    totalLe1: { plies: total0 + total1, pctOfPlies: pct(total0 + total1), gamesReaching: gamesReachingTotalLe1 },
    wallPhase: { plies: plies - total0 - total1, pctOfPlies: pct(plies - total0 - total1) },
  },
  meanFirstPlyAtTotalLe1: firstPlyAtTotalLe1.length ? +mean(firstPlyAtTotalLe1).toFixed(1) : null,
  byStockSum: Object.fromEntries([...byStockSum].sort((a, b) => b[0] - a[0])),
  byMinStock: Object.fromEntries([...byMinStock].sort((a, b) => b[0] - a[0])),
}, null, 2));
