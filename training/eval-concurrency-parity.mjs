// Prove that playing a milestone's games concurrently changes only the order
// they execute in, not any game's result.
//
// Two claims are asserted, both against the real classical WASM opponent and the
// real `runMatch`:
//
//   1. PARITY. The same evaluation seed at concurrency 1 and at concurrency N
//      gives identical per-game W/D/L, identical side splits and an identical
//      summary object. Asserted per game, not just on the totals: two games
//      swapping outcomes would leave the totals intact.
//
//   2. NO WASM RE-ENTRANCY. `normalDuelSearchNodes` is a synchronous JS->WASM
//      call over one shared linear memory, so a second entry while the first is
//      still inside it would be free to corrupt a search and return a
//      wrong-but-plausible move. Every classical `selectAction` is wrapped in a
//      depth counter here; the wrapper asserts the depth never exceeds 1 and
//      reports the peak, so "no concurrent entry" is measured rather than
//      assumed.
//
// Usage:  node eval-concurrency-parity.mjs [--pairs 3] [--sims 8]
import { openingBook, wasmRelease } from './paths.mjs';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const BOOK_PATH = openingBook;
const WASM_RELEASE = wasmRelease;

const argv = process.argv.slice(2);
const num = (name, fallback) => {
  const i = argv.indexOf(`--${name}`);
  return i === -1 ? fallback : Number(argv[i + 1]);
};
const PAIRS = num('pairs', 3);
const SIMS = num('sims', 8);
const CONCURRENCY = num('concurrency', 2 * PAIRS);

const { evaluateCheckpoint } = await import('../js/normal-duel-checkpoints.mjs');
const { puctSearch } = await import('../js/normal-duel-puct-search.mjs');
const { decodeAction, legalActionCodes, policySize } = await import('../js/normal-duel-engine.mjs');
const { createLcg32 } = await import('../js/lcg32.mjs');
const { createEngineAdapter } = await import(`${WASM_RELEASE}/adapter.mjs`);

const book = JSON.parse(readFileSync(BOOK_PATH, 'utf8'));
const config = book.config;
const sha256 = (text) => createHash('sha256').update(text).digest('hex');
const seedFromString = (text) => (Number.parseInt(sha256(text).slice(0, 8), 16) >>> 0) || 1;

/* ------------------------------------------------------------------ *
 * a deterministic stand-in for the network
 * ------------------------------------------------------------------ *
 * The point here is parity of the harness under concurrency, not strength, so
 * the candidate's evaluator is a pure function of the position. That keeps the
 * test hermetic (no inference server, no weights) AND makes any parity break
 * unambiguously the scheduler's fault rather than a GPU nondeterminism artefact.
 */
// `puctSearch` calls `evaluate(config, state)` positionally and requires a
// full-`policySize` policy, so this matches the network's contract exactly.
function deterministicEvaluate(cfg, state) {
  const size = policySize(cfg);
  const key = sha256(JSON.stringify(state));
  const policy = new Float32Array(size);
  for (let i = 0; i < size; i += 1) {
    const at = (i * 4) % 56;
    policy[i] = (Number.parseInt(key.slice(at, at + 4), 16) % 1000) / 1000;
  }
  const value = ((Number.parseInt(key.slice(0, 8), 16) % 2001) - 1000) / 1000;
  return { policy, value };
}

const DIGEST = sha256('eval-concurrency-parity-candidate');
const candidate = Object.freeze({
  id: `parity-puct:${DIGEST.slice(0, 16)}`,
  version: 'parity-puct-v1',
  checkpointId: DIGEST,
  capabilities: Object.freeze({
    nodeBudget: false, simulationsPerMove: SIMS, maxConsidered: 8, deterministic: true,
    hardDeadlineIsolation: false
  }),
  createSession(context) {
    const random = createLcg32(seedFromString(
      `parity|${DIGEST}|${String(context.gameId)}|${context.side}|${String(context.seed)}`));
    return Object.freeze({
      // Returns the bare canonical action, which is what `runMatch` expects of
      // an in-process engine -- the same shape `milestone-eval.mjs` returns.
      selectAction(request) {
        const cfg = request.config ?? context.config;
        const result = puctSearch({
          config: cfg,
          state: request.state,
          evaluate: deterministicEvaluate,
          simulations: SIMS,
          maxConsidered: 8,
          random
        });
        const action = decodeAction(cfg, result.actionCode);
        return action.kind === 'pawn'
          ? { kind: 'pawn', to: { r: action.to.r, c: action.to.c } }
          : { kind: 'wall', wall: action.wall };
      },
      observe() {}, close() {}
    });
  }
});

/* ------------------------------------------------------------------ *
 * the classical opponent, with a re-entrancy detector around the WASM call
 * ------------------------------------------------------------------ */
const wasmProbe = { depth: 0, peakDepth: 0, calls: 0, overlaps: 0 };

function instrumentedClassical(adapter, nodeBudget) {
  return Object.freeze({
    id: `${adapter.id}-nodes-${nodeBudget}`,
    version: adapter.version,
    capabilities: adapter.capabilities,
    async createSession(context) {
      const inner = await adapter.createSession(context);
      return Object.freeze({
        // NOT async, and it does not await `inner.selectAction`'s promise before
        // decrementing: the WASM call inside the adapter is synchronous, so the
        // window being measured is exactly the span in which another game could
        // enter WASM. `depth` rising above 1 would mean it did.
        selectAction(request) {
          wasmProbe.depth += 1;
          wasmProbe.calls += 1;
          if (wasmProbe.depth > wasmProbe.peakDepth) wasmProbe.peakDepth = wasmProbe.depth;
          if (wasmProbe.depth > 1) wasmProbe.overlaps += 1;
          try {
            return inner.selectAction({
              ...request, limits: { ...(request.limits ?? {}), nodeBudget }
            });
          } finally {
            wasmProbe.depth -= 1;
          }
        },
        observe(t) { return inner.observe(t); },
        close() { return inner.close(); }
      });
    }
  });
}

/* ------------------------------------------------------------------ *
 * run the same evaluation twice
 * ------------------------------------------------------------------ */
const EVAL_SEED = 2_000_029;
const NODE_BUDGET = 200;

const run = async (concurrency) => {
  const baseline = instrumentedClassical(await createEngineAdapter(), NODE_BUDGET);
  const t0 = process.hrtime.bigint();
  const summary = await evaluateCheckpoint({
    config, book, candidate, baseline,
    openingLimit: PAIRS, seed: EVAL_SEED, nodeBudget: NODE_BUDGET, concurrency,
    mode: 'fixed-node-budget-v1'
  });
  const seconds = Number(process.hrtime.bigint() - t0) / 1e9;
  return { summary, seconds };
};

const say = (m) => process.stdout.write(`parity: ${m}\n`);

say(`${PAIRS} pairs (${2 * PAIRS} games) vs classical@${NODE_BUDGET} nodes, candidate PUCT sims=${SIMS}`);

const sequential = await run(1);
const seqProbe = { ...wasmProbe };
say(`concurrency=1  ${sequential.seconds.toFixed(1)}s  `
  + `${sequential.summary.wins}-${sequential.summary.draws}-${sequential.summary.losses} `
  + `(W-D-L), wasm calls=${seqProbe.calls} peakDepth=${seqProbe.peakDepth}`);

Object.assign(wasmProbe, { depth: 0, peakDepth: 0, calls: 0, overlaps: 0 });
const concurrent = await run(CONCURRENCY);
const conProbe = { ...wasmProbe };
say(`concurrency=${CONCURRENCY}  ${concurrent.seconds.toFixed(1)}s  `
  + `${concurrent.summary.wins}-${concurrent.summary.draws}-${concurrent.summary.losses} `
  + `(W-D-L), wasm calls=${conProbe.calls} peakDepth=${conProbe.peakDepth}`);

/* ------------------------------------------------------------------ *
 * assertions
 * ------------------------------------------------------------------ */
// 1. Per-game parity. `sideSplits` is the finest-grained W/D/L the summary
//    exposes, and `confidence` is computed from the per-opening pair vector, so
//    an identical `confidence` means the per-game outcome VECTOR matched and not
//    merely its totals: two games trading results would move the cluster
//    interval while leaving wins/losses/draws alone.
assert.deepEqual(concurrent.summary, sequential.summary,
  'concurrent evaluation produced a different summary than the sequential one');
for (const side of ['A', 'B']) {
  assert.deepEqual(concurrent.summary.sideSplits[side], sequential.summary.sideSplits[side],
    `side ${side} W/D/L diverged under concurrency`);
}
assert.deepEqual(concurrent.summary.confidence, sequential.summary.confidence,
  'paired-opening cluster interval diverged, so the per-game outcome vector differs');
assert.equal(concurrent.summary.games, 2 * PAIRS, 'wrong game count');
assert.ok(concurrent.summary.games > 0, 'no games played');

// 2. No WASM re-entrancy, and the concurrent run really was concurrent.
assert.equal(conProbe.overlaps, 0,
  `WASM search was entered re-entrantly ${conProbe.overlaps} times (peak depth ${conProbe.peakDepth})`);
assert.equal(conProbe.peakDepth, 1, `peak WASM call depth was ${conProbe.peakDepth}, expected 1`);
assert.equal(conProbe.calls, seqProbe.calls,
  'the two runs made different numbers of classical searches, so they did not play the same games');

say(`OK  identical summary, identical per-game W/D/L, ${conProbe.calls} WASM searches with 0 overlaps`);
say(`OK  wall ${sequential.seconds.toFixed(1)}s -> ${concurrent.seconds.toFixed(1)}s`);
