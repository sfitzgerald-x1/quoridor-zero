#!/usr/bin/env node
// Sweep the classical engine's per-move node budget over reachable states and
// report the completedDepth it yields. Used once, to pick DEPTH1_NODE_BUDGET in
// milestone-eval.mjs empirically rather than by guess. Read-only w.r.t. engine.
import { openingBook, wasmRelease } from './paths.mjs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { readFileSync } from 'node:fs';

const HERE = dirname(fileURLToPath(import.meta.url));
const BOOK_PATH = openingBook;
const WASM_RELEASE = wasmRelease;

const { legalActionCodes, applyAction, decodeAction, createInitialState } =
  await import('../js/normal-duel-engine.mjs');
const { createLcg32 } = await import('../js/lcg32.mjs');
const { createEngineAdapter } = await import(`${WASM_RELEASE}/adapter.mjs`);

const book = JSON.parse(readFileSync(BOOK_PATH, 'utf8'));
const config = book.config;

const BUDGETS = (process.argv[2] ?? '80,130,200,300,600,1200').split(',').map(Number);
const WALKS = Number(process.argv[3] ?? 24);

const adapter = await createEngineAdapter();
const session = await adapter.createSession({ config, side: 'A', gameId: 'probe', seed: 1 });

// Reachable states: seeded random walks from the initial position, sampled every
// few plies so both the wall phase and the pawn-only endgame are represented.
const states = [];
const rnd = createLcg32(20250801);
for (let w = 0; w < WALKS; w += 1) {
  let state = createInitialState(config);
  for (let ply = 0; ply < 60; ply += 1) {
    let codes;
    try { codes = legalActionCodes(config, state); } catch { break; }
    if (codes.length === 0) break;
    if (ply % 5 === 0) states.push({ state, ply, legal: codes.length });
    try {
      state = applyAction(config, state, decodeAction(config, codes[rnd() % codes.length]));
    } catch { break; }  // walked into a terminal position
  }
}

console.log(`probing ${states.length} reachable states, legal actions ${Math.min(...states.map(s => s.legal))}..${Math.max(...states.map(s => s.legal))}`);
for (const nodeBudget of BUDGETS) {
  const hist = new Map();
  const byBranch = new Map([['wide (>=64 legal)', new Map()], ['narrow (<64)', new Map()]]);
  let nodesMax = 0;
  const t0 = Date.now();
  for (const s of states) {
    const bucket = byBranch.get(s.legal >= 64 ? 'wide (>=64 legal)' : 'narrow (<64)');
    const out = await session.selectAction({
      config, state: s.state, mode: 'fixed-node-budget-v1', limits: { nodeBudget }
    });
    const d = out?.stats?.depth ?? out?.report?.completedDepth ?? '?';
    hist.set(d, (hist.get(d) ?? 0) + 1);
    bucket.set(d, (bucket.get(d) ?? 0) + 1);
    nodesMax = Math.max(nodesMax, out?.stats?.nodes ?? 0);
  }
  const parts = [...hist.entries()].sort((a, b) => a[0] - b[0]).map(([d, n]) => `depth${d}:${n}`);
  console.log(`budget ${String(nodeBudget).padStart(5)} -> ${parts.join('  ')}   maxNodes=${nodesMax}  ${((Date.now() - t0) / 1000).toFixed(1)}s`);
  // Split by branching factor: a high-branching wall-phase node and a
  // pawn-only endgame node behave very differently at the same budget.
  for (const [name, keep] of [['wide (>=64 legal)', (n) => n >= 64], ['narrow (<64)', (n) => n < 64]]) {
    const sub = byBranch.get(name) ?? new Map();
    const p = [...sub.entries()].sort((a, b) => a[0] - b[0]).map(([d, n]) => `depth${d}:${n}`);
    const total = states.filter((s) => keep(s.legal)).length;
    if (total) console.log(`        ${name.padEnd(18)} n=${String(total).padStart(3)}  ${p.join('  ')}`);
  }
}
await session.close();
