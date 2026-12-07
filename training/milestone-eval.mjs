#!/usr/bin/env node
// Milestone evaluation: score the current network against up to FIVE reference
// opponents and append one line to a timeline a dashboard can tail.
//
// `--opponents a,b,c` selects a subset (default: all). Opponents not selected
// are ABSENT from the timeline line rather than written as zero, so a cheap
// frequent milestone and an expensive rare one can share one timeline without
// the cheap one drawing false floors into the expensive series.
//
// Ordered weakest-first, because the cheap informative ones must land even if a
// later opponent errors or the job is killed mid-evaluation:
//
//   1. Uniform random    picks uniformly from legalActionCodes, seeded from the
//                        repo's createLcg32 (no Math.random)
//   2. Depth 1           the same classical WASM engine and the same
//                        `normalDuelSearchNodes` entry point as (5), held to a
//                        node budget that only completes one ply
//   3. selfprev          the current network against an earlier checkpoint of
//                        ITSELF (default lag 25), both sides PUCT at the same
//                        --sims. The only unsaturated series: 50% means "not
//                        moving", anything else means the run is hill climbing.
//   4. Classical alpha-beta WASM engine at a fixed node budget.
//
// They are not free. Measured at --pairs 2 on iter-025: random 171.0s, depth1
// 95.5s, classical 166.7s. Random is the slowest opponent of the
// group, because game length, not opponent thinking time, sets the wall clock:
// the network's own PUCT search runs at --sims on every ply, and random play
// neither resigns nor wins quickly, so those games go to the ply cap.
//
// Nothing about matchplay is reinvented here. `evaluateCheckpoint` plays paired
// openings through the audited `runMatch` (legality, forfeits, adjudication and
// the ply cap are the gate's), the openings are the 200-opening corpus, and the
// classical opponent is the released adapter, not a re-wrapped search.
//
// The two weak opponents are engine descriptors, not a second match loop: they
// go through the same `evaluateCheckpoint` call as the other two, so paired
// openings, legality, forfeits, adjudication and the ply cap are identical.
//
// The one thing written locally is the network's engine descriptor: the repo's
// `createGumbelAgent` is hard-wired to `gumbelRootSearch`, and a milestone must
// measure the search the trainer actually plays with, so `createPuctAgent`
// below has the same descriptor shape and drives `puctSearch` instead. Nothing
// under engine is modified.
//
// All randomness is seeded from the iteration number. No Math.random.
import { openingBook, repoRoot, wasmRelease } from './paths.mjs';
import { createHash } from 'node:crypto';
import { readFileSync, mkdirSync, writeFileSync, existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const RL = repoRoot;
const BOOK_PATH = openingBook;
const WASM_RELEASE = wasmRelease;

/* ------------------------------------------------------------------ *
 * CLI  (same conventions as orchestrate.mjs)
 * ------------------------------------------------------------------ */
const argv = process.argv.slice(2);
const arg = (name, fallback) => {
  const i = argv.indexOf(`--${name}`);
  return i === -1 ? fallback : argv[i + 1];
};
const num = (name, fallback) => Number(arg(name, fallback));

// The opponent set, in the order they are played. Weakest-and-cheapest first so
// the informative ones land even if a later opponent errors or the job is
// killed. `selfprev` sits third: it is the measurement that matters most, and it
// is not cheap (both sides run the network), so it goes ahead of the two
// saturated opponents rather than behind them.
const OPPONENT_ORDER = Object.freeze(['random', 'depth1', 'selfprev', 'classical']);
// Timeline key per opponent. Absent opponents are absent from the record; the
// dashboard draws a series only where `score` is defined, so a missing opponent
// leaves a gap rather than plotting as a loss.
const OPPONENT_KEY = Object.freeze({
  random: 'vsRandom',
  depth1: 'vsDepth1',
  selfprev: 'vsSelfPrev',
  classical: 'vsClassical'
});

/** Parse and validate `--opponents a,b,c`. Unknown name is a hard error. */
const parseOpponents = (spec) => {
  if (spec == null || spec === '' || spec === 'all') return [...OPPONENT_ORDER];
  const names = String(spec).split(',').map((s) => s.trim()).filter(Boolean);
  if (names.length === 0) throw new Error(`--opponents was empty; valid names: ${OPPONENT_ORDER.join(', ')}`);
  const unknown = names.filter((n) => !OPPONENT_ORDER.includes(n));
  if (unknown.length > 0) {
    throw new Error(`unknown opponent(s): ${unknown.join(', ')}; valid names: ${OPPONENT_ORDER.join(', ')}`);
  }
  // Play in canonical order regardless of how they were listed, and de-duplicate.
  return OPPONENT_ORDER.filter((n) => names.includes(n));
};

const CFG = {
  weights: arg('weights', null),
  iteration: num('iteration', 0),
  pairs: num('pairs', 12),
  sims: num('sims', 32),
  considered: num('considered', 8),
  nodeBudget: num('node-budget', 50000),
  // Games in flight per opponent. Passed explicitly so the timeline records what
  // was used; `evaluateCheckpoint` would otherwise read QZ_EVAL_GAME_CONCURRENCY
  // itself and the line could not say. 0 means "let the engine default decide".
  concurrency: num('concurrency', process.env.QZ_EVAL_GAME_CONCURRENCY ?? 0),
  out: arg('out', join(HERE, 'run', 'timeline.jsonl')),
  // CLI wins over env; the cluster job passes this through as MILESTONE_OPPONENTS.
  opponents: arg('opponents', process.env.MILESTONE_OPPONENTS ?? null),
  // <RUN_DIR>/weights/iter-NNN -> <RUN_DIR>. Only used to find the selfprev
  // baseline checkpoint; overridable for layouts that do not follow it.
  runDir: arg('run-dir', null),
  selfLag: Number(arg('self-lag', process.env.MILESTONE_SELF_LAG ?? 25)),
  // Process sharding. `--shard-count N --shard-index I` plays only the openings
  // with `index % N === I` and writes raw per-game results to `--shard-out`
  // instead of appending a timeline line; eval-multishard.mjs spawns the N
  // children and merges. Absent (count 1) this is the ordinary whole-book run.
  shardIndex: num('shard-index', -1),
  shardCount: num('shard-count', 1),
  shardOut: arg('shard-out', null)
};

const SHARDED = CFG.shardCount > 1 || CFG.shardIndex >= 0;
if (SHARDED) {
  // Every one of these would otherwise produce a shard that silently plays the
  // wrong games or drops its output, which merges into a score over fewer games.
  if (!Number.isSafeInteger(CFG.shardCount) || CFG.shardCount < 1) {
    throw new Error(`--shard-count must be an integer >= 1, got ${CFG.shardCount}`);
  }
  if (!Number.isSafeInteger(CFG.shardIndex) || CFG.shardIndex < 0 || CFG.shardIndex >= CFG.shardCount) {
    throw new Error(`--shard-index must be an integer in [0,${CFG.shardCount}), got ${CFG.shardIndex}`);
  }
  if (!CFG.shardOut) throw new Error('--shard-out FILE is required with --shard-count');
  // A shard with no openings is not a degenerate-but-valid shard: it means the
  // coordinator asked for more processes than there are pairs, and the merge
  // would be short a whole cluster.
  if (CFG.shardCount > CFG.pairs) {
    throw new Error(`--shard-count ${CFG.shardCount} exceeds --pairs ${CFG.pairs}; every shard must own at least one opening`);
  }
}

if (!CFG.weights) {
  process.stderr.write('usage: node milestone-eval.mjs --weights DIR [--iteration N] [--pairs P] [--sims S] [--node-budget B]\n'
    + `                            [--opponents ${OPPONENT_ORDER.join(',')}] [--run-dir DIR] [--self-lag N] [--out TIMELINE.jsonl]\n`);
  process.exit(2);
}
for (const [k, v] of Object.entries({ iteration: CFG.iteration, pairs: CFG.pairs, sims: CFG.sims, nodeBudget: CFG.nodeBudget, selfLag: CFG.selfLag, concurrency: CFG.concurrency })) {
  if (!Number.isSafeInteger(v) || v < 0) throw new Error(`--${k} must be a non-negative integer, got ${v}`);
}

let SELECTED;
try {
  SELECTED = parseOpponents(CFG.opponents);
} catch (error) {
  // A typo'd opponent name must not silently shrink the evaluation into
  // something that looks like a clean milestone with fewer series.
  process.stderr.write(`milestone: ${error.message}\n`);
  process.exit(2);
}
const RUN_DIR = CFG.runDir ? resolve(CFG.runDir) : resolve(CFG.weights, '..', '..');

const stamp = () => new Date().toISOString();
const say = (msg) => process.stdout.write(`[${stamp().slice(11, 19)}] milestone: ${msg}\n`);
const pct = (x) => `${(100 * x).toFixed(2)}%`;

/* ------------------------------------------------------------------ *
 * reused machinery
 * ------------------------------------------------------------------ */
const { evaluateCheckpoint } = await import('../js/normal-duel-checkpoints.mjs');
const { puctSearch } = await import('../js/normal-duel-puct-search.mjs');
const { loadWeights, createNetworkEvaluator, createFeatureEvaluator } =
  await import('../js/normal-duel-nn-runtime.mjs');
const { decodeAction, legalActionCodes } = await import('../js/normal-duel-engine.mjs');
const { createLcg32 } = await import('../js/lcg32.mjs');
const { createEngineAdapter } = await import(`${WASM_RELEASE}/adapter.mjs`);
const { encodeState, legalMaskFloat, NN_INPUT_PLANES } =
  await import('../js/normal-duel-nn-encoding.mjs');
const { createRemoteNetworkEvaluator, probeInference } =
  await import(`${HERE}/milestone-remote-eval.mjs`);

/* ------------------------------------------------------------------ *
 * optional native PUCT tree
 * ------------------------------------------------------------------ *
 * `QZ_EVAL_RUST_TREE=1` swaps the JS `puctSearch` for the Rust tree behind the
 * candidate wasm package. The two are proven to be the same search -- the trees
 * by `rust/normal-duel-core/tests/js_puct_parity.rs`, the wasm passthrough by
 * `tests/normal-duel-wasm-search-wrapper-parity.test.mjs` -- but JS stays the
 * default and stays the reference: a scored milestone should not depend on an
 * env var, so this is opt-in per run and the run line records which it used.
 *
 * The native tree hands out an encoded leaf and its mask, not a state, so it
 * needs the feature-shaped entry into the network. Two exist: the scalar
 * `createFeatureEvaluator`, and -- since the only checkpoints worth scoring are
 * 10-plane conv-head ones the scalar trunk cannot represent -- the GPU server
 * via `createRemoteNetworkEvaluator().evaluateFeatures`. `buildEvaluator`
 * returns whichever matches where the forward pass is running. If neither is
 * available this fails loudly rather than quietly reverting to the JS tree and
 * reporting a speed that was never had.
 */
const RUST_TREE = process.env.QZ_EVAL_RUST_TREE === '1';
let rustTree = null;
if (RUST_TREE) {
  const { loadWasmPuct, wasmPuctSearch } = await import('../js/normal-duel-wasm-puct-search.mjs');
  rustTree = { handle: await loadWasmPuct(WASM_RELEASE), wasmPuctSearch };
}

const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');
const seedFromString = (text) => {
  const digest = sha256(text);
  return (Number.parseInt(digest.slice(0, 8), 16) >>> 0) || 1;
};

/* ------------------------------------------------------------------ *
 * the network as an engine descriptor, driven by puctSearch
 * ------------------------------------------------------------------ */
function createPuctAgent({ digest, evaluate, evaluateFeatures, simulations, maxConsidered, seed }) {
  if (RUST_TREE && typeof evaluateFeatures !== 'function') {
    throw new Error('QZ_EVAL_RUST_TREE=1 needs a feature-shaped evaluator; '
      + 'neither the scalar trunk nor an inference server provided one');
  }
  // The id covers the weights and the search settings, so the harness's
  // per-engine telemetry distinguishes one checkpoint at two budgets.
  const id = `quoridor-zero-training-puct:${digest.slice(0, 16)}:${sha256(`${simulations}|${maxConsidered}|${seed}`).slice(0, 12)}`;
  return Object.freeze({
    id,
    version: 'quoridor-zero-training-puct-v1',
    checkpointId: digest,
    capabilities: Object.freeze({
      nodeBudget: false,
      simulationsPerMove: simulations,
      maxConsidered,
      deterministic: true,
      hardDeadlineIsolation: false
    }),
    createSession(context) {
      const side = context?.side;
      if (side !== 'A' && side !== 'B') throw new Error('invalid_session_side');
      // Per-session stream: weights + settings + game + side + the harness's own
      // session seed. Same match, same stream; the two halves of a paired
      // opening differ because `side` is mixed in.
      const random = createLcg32(seedFromString(
        `puct|${digest}|${seed}|${simulations}|${maxConsidered}|${String(context.gameId)}|${side}|${String(context.seed)}`
      ));
      return Object.freeze({
        selectAction(request) {
          const config = request.config ?? context.config;
          const state = request.state;
          // `puctSearch` consumes the session stream across the whole game; the
          // native tree is seeded once per search, so its per-move seed is drawn
          // from that same stream. Both are a pure function of the session seed,
          // so either path replays identically -- but they are different draws,
          // so the two paths play a game that can diverge. JS is the reference.
          const result = rustTree === null
            ? puctSearch({ config, state, evaluate, simulations, maxConsidered, random })
            : rustTree.wasmPuctSearch({
              handle: rustTree.handle,
              config,
              state,
              evaluateFeatures,
              simulations,
              maxConsidered,
              seed: random() >>> 0
            });
          // Legality is checked against the engine for the exact state played
          // from; the harness checks it again and would score a forfeit.
          if (!legalActionCodes(config, state).includes(result.actionCode)) {
            throw new Error('illegal_agent_action');
          }
          const budget = request.limits?.nodeBudget;
          if (typeof budget === 'number' && simulations > budget) throw new Error('node_budget_exceeded');
          const action = decodeAction(config, result.actionCode);
          return action.kind === 'pawn'
            ? { kind: 'pawn', to: { r: action.to.r, c: action.to.c } }
            : { kind: 'wall', wall: action.wall };
        },
        observe() {},
        close() {}
      });
    }
  });
}

/* ------------------------------------------------------------------ *
 * the two weak reference opponents
 * ------------------------------------------------------------------ */

/**
 * Uniform random over `legalActionCodes`, seeded per session from the repo's
 * `createLcg32`. `capabilities.nodeBudget` is false, so `runMatch` does not
 * police it for node counts it does not report -- the same arrangement the
 * network's own descriptor uses.
 */
function createRandomBaseline({ seed }) {
  return Object.freeze({
    id: `quoridor-zero-training-uniform-random:${sha256(`random|${seed}`).slice(0, 12)}`,
    version: 'quoridor-zero-training-uniform-random-v1',
    capabilities: Object.freeze({
      nodeBudget: false,
      deterministic: true,
      hardDeadlineIsolation: false
    }),
    createSession(context) {
      const side = context?.side;
      if (side !== 'A' && side !== 'B') throw new Error('invalid_session_side');
      // Same per-session stream construction as the network's descriptor, so a
      // milestone is reproducible from (iteration, opening, side) alone.
      const random = createLcg32(seedFromString(
        `random|${seed}|${String(context.gameId)}|${side}|${String(context.seed)}`
      ));
      return Object.freeze({
        selectAction(request) {
          const config = request.config ?? context.config;
          const codes = legalActionCodes(config, request.state);
          if (codes.length === 0) throw new Error('no_legal_actions');
          const action = decodeAction(config, codes[random() % codes.length]);
          return action.kind === 'pawn'
            ? { kind: 'pawn', to: { r: action.to.r, c: action.to.c } }
            : { kind: 'wall', wall: action.wall };
        },
        observe() {},
        close() {}
      });
    }
  });
}

// The node budget that holds the classical engine to a single completed ply.
// Chosen empirically, not guessed: the engine spends its whole allowance and
// reports `completedDepth`, so the budget was swept over reachable states with
// depth1-probe.mjs (190 states from 24 seeded random walks, 1..131 legal
// actions, sampled every 5th ply). Split by branching factor, because a
// wall-phase node and a pawn-only endgame node behave differently:
//
//   budget   wide nodes (>=64 legal, n=99)   narrow nodes (<64 legal, n=91)
//   130      depth0:29  depth1:70            depth0:83 depth1:7 depth2:1
//   160      depth0:1   depth1:98            depth0:83 depth1:5 depth2:3
//   200                 depth1:99            depth0:83 depth1:3 depth2:5
//   260                 depth1:99            depth0:83 depth1:1 depth2:7
//   400                 depth1:93 depth2:6   depth0:83 depth1:1 depth2:7
//
// 200 is the smallest budget that gives completedDepth 1 on every wall-phase
// node with no depth-2 leakage; 400 starts completing a second ply.
//
// The narrow column is a floor this entry point cannot be pushed below: 83 of
// 91 pawn-only nodes report completedDepth 0 at EVERY budget in the sweep,
// including 400. The engine starts a much deeper iteration there and completes
// none of it, so it returns its best partial line rather than a one-ply choice.
// vsDepth1 is therefore "one ply in the wall phase, unspecified-but-shallow in
// the pawn endgame", not a strict depth-1 player. It is still the weakest play
// `normalDuelSearchNodes` can be made to give, and it is the same adapter and
// the same entry point as vsClassical, which is what makes the two comparable.
const DEPTH1_NODE_BUDGET = 200;

/**
 * The classical WASM engine, same adapter and same `normalDuelSearchNodes`
 * entry point as the 50k-node opponent, with the per-move node budget rewritten
 * to `DEPTH1_NODE_BUDGET` on the way in. The harness still polices it against
 * the evaluation's own (much larger) budget, which a 200-node search cannot
 * exceed, so no forfeit semantics change.
 */
function createDepth1Baseline(adapter, nodeBudget) {
  return Object.freeze({
    id: `${adapter.id}-nodes-${nodeBudget}`,
    version: adapter.version,
    capabilities: adapter.capabilities,
    async createSession(context) {
      const inner = await adapter.createSession(context);
      return Object.freeze({
        selectAction(request) {
          return inner.selectAction({
            ...request,
            limits: { ...(request.limits ?? {}), nodeBudget }
          });
        },
        observe(transition) { return inner.observe(transition); },
        close() { return inner.close(); }
      });
    }
  });
}

/* ------------------------------------------------------------------ *
 * selfprev -- the hill-climbing detector
 * ------------------------------------------------------------------ *
 * The current network against an earlier checkpoint of ITSELF, both sides PUCT
 * at the same --sims, over the same paired openings and the same audited
 * `runMatch` path as every other opponent.
 *
 * This is the one series with no ceiling and no floor. vsRandom is pinned near
 * 100% and vsDepth1/vsClassical are pinned at 0%, so neither end can
 * show gradual movement: the ladder is saturated at both ends and a milestone
 * cannot distinguish "improving slowly" from "not improving at all". A network
 * played against its own past sits at exactly 50% when nothing is changing and
 * departs from 50% precisely when the run is hill climbing, at whatever
 * strength the run happens to be.
 *
 * It is NOT cheap. Both sides run a full PUCT search at --sims on every ply, so
 * it costs about what the other opponents cost -- budget it like one of them,
 * not as a free extra.
 */
const selfBaselineIteration = Math.max(0, CFG.iteration - CFG.selfLag);
const selfBaselineDir = join(RUN_DIR, 'weights', `iter-${String(selfBaselineIteration).padStart(3, '0')}`);

/**
 * Resolve the baseline checkpoint, or explain why it cannot be played.
 * Returns `{ skipped: reason }` rather than throwing: a missing earlier
 * checkpoint is a normal state early in a run, not a milestone failure.
 */
const loadSelfBaseline = () => {
  if (CFG.iteration === 0) {
    return { skipped: 'iteration 0 has no earlier checkpoint of itself' };
  }
  if (selfBaselineIteration === CFG.iteration) {
    return { skipped: `self-lag ${CFG.selfLag} resolves to the current iteration` };
  }
  const manifestPath = join(selfBaselineDir, 'weights.manifest.json');
  const binPath = join(selfBaselineDir, 'weights.bin');
  if (!existsSync(manifestPath) || !existsSync(binPath)) {
    return { skipped: `baseline checkpoint iter-${String(selfBaselineIteration).padStart(3, '0')} is missing at ${selfBaselineDir}` };
  }
  const bin = readFileSync(binPath);
  // The weights are materialised lazily: when the baseline side runs on a
  // second inference server the scalar trunk is never built, and building it
  // anyway would re-do the 4.45M-parameter load for nothing.
  return {
    digest: sha256(bin),
    weights: () => loadWeights(readFileSync(manifestPath, 'utf8'), bin)
  };
};

/**
 * The baseline checkpoint as an engine descriptor. Identical construction to
 * the candidate -- same `createPuctAgent`, same simulations, same
 * maxConsidered -- so the only difference across the board is the weights.
 * A distinct seed keeps the two sides from sharing a random stream.
 */
const createSelfPrevBaseline = async (baseline, seed) => createPuctAgent({
  digest: baseline.digest,
  // Both shapes come back together, and the feature-shaped one is only built
  // when the native tree is in play -- on the scalar path that is what keeps
  // `baseline.weights()`'s lazy load from firing for a tree that will not run.
  ...await buildEvaluator(
    'selfprev baseline', INFERENCE_URL_BASELINE, REQUIRE_VERSION_BASELINE, baseline.weights),
  simulations: CFG.sims,
  maxConsidered: CFG.considered,
  seed
});

/* ------------------------------------------------------------------ *
 * evaluation
 * ------------------------------------------------------------------ */
const book = JSON.parse(readFileSync(BOOK_PATH, 'utf8'));
const config = book.config;
if (config.rows !== 9 || config.columns !== 9) throw new Error('canonical 9x9 only');

// The canonical opening list this run scores, in book order. `evaluateCheckpoint`
// takes `openingLimit` and slices the same prefix itself; a shard slices that
// prefix again by stride and hands the result over as its own book.
//
// Stride, not contiguous blocks: opening cost varies with game length, and a
// contiguous block can draw all the long games. Either split is deterministic --
// which openings a shard owns is a pure function of (pairs, shardCount,
// shardIndex) -- so this is a load-balance choice and not a result-affecting one.
//
// The match seed is `f(evaluation seed, opening.id, side)` and never a function of
// queue position, so an opening played by shard 2 of 4 gets the same seed, the
// same opening and the same sessions it would get in the whole-book run. Both
// games of a pair stay together in one shard: the paired-cluster interval
// requires each pairId to hold exactly one game per side, so splitting a pair
// across processes would make the merge unmergeable (loudly, in that function).
const CANONICAL_OPENINGS = book.openings.slice(0, Math.min(CFG.pairs, book.openings.length));
const SHARD_OPENINGS = SHARDED
  ? CANONICAL_OPENINGS.filter((_, i) => i % CFG.shardCount === CFG.shardIndex)
  : CANONICAL_OPENINGS;
if (SHARDED && SHARD_OPENINGS.length === 0) {
  throw new Error(`shard ${CFG.shardIndex}/${CFG.shardCount} owns no openings out of ${CANONICAL_OPENINGS.length}`);
}
// A shard's book is the real book with its own openings: same format, same
// generator, same config, so the harness's own `validateOpeningBook` still
// applies unchanged and each opening is re-validated on the way in.
const EVAL_BOOK = SHARDED ? { ...book, openings: SHARD_OPENINGS } : book;
const EVAL_OPENING_LIMIT = SHARD_OPENINGS.length;

const manifestSource = readFileSync(join(CFG.weights, 'weights.manifest.json'), 'utf8');
const binSource = readFileSync(join(CFG.weights, 'weights.bin'));
// Identity of what was measured: the raw weight bytes.
const weightsSha256 = sha256(binSource);

/* ------------------------------------------------------------------ *
 * plane-count agreement: the staged encoder vs the checkpoint
 * ------------------------------------------------------------------ *
 * The 8-plane encoder and the 10-plane one both produce a Float32Array and
 * both feed a trunk that will happily consume it. On the scalar path
 * `loadWeights` catches the disagreement (`unsupported_input_planes`); on the
 * remote path nothing would, because the server never sees the encoder. Either
 * way the useful error names both numbers, so it is checked here, once, before
 * anything is played.
 */
const checkpointPlanes = JSON.parse(manifestSource)?.input?.planes;
if (checkpointPlanes !== NN_INPUT_PLANES) {
  throw new Error(
    `plane mismatch: checkpoint ${CFG.weights} was trained on ${checkpointPlanes} input planes, `
    + `the encoder resolved from ${RL}/js/normal-duel-nn-encoding.mjs produces ${NN_INPUT_PLANES}. `
    + 'Use a checkpoint compatible with this encoder.');
}
const FEATURE_LEN = NN_INPUT_PLANES * config.rows * config.columns;

/* ------------------------------------------------------------------ *
 * where the forward pass runs
 * ------------------------------------------------------------------ *
 * `QZ_INFERENCE_URL` set  -> the GPU inference server does the trunk.
 * unset                   -> the scalar JS forward, unchanged.
 *
 * The scalar path is not a fallback in the "try it and see" sense: at 4.45M
 * parameters it is ~116 ms/position, so a 6-pair opponent is hours. It stays
 * because small local runs need it and because it is the parity reference for
 * the remote path (same encoder, same mask, same softmax; only the trunk moves).
 *
 * TWO GENERATIONS, ONE SERVER
 * ---------------------------
 * The server holds exactly one generation, the one `current-model.json` names.
 * `vsSelfPrev` needs the current network AND an earlier checkpoint at the same
 * time, so it cannot be served by one pointer. The choice made here is a
 * SECOND server, addressed by `QZ_INFERENCE_URL_BASELINE`, because the two
 * alternatives are worse: putting the baseline side on the scalar path makes
 * selfprev cost more than the other opponents combined, and teaching the
 * live server to hold two generations means editing the process the running
 * self-play fleet depends on.
 *
 * If no baseline URL is given, the baseline side falls back to the scalar path
 * and says so, loudly, in the timeline line and on stdout -- slow, but a real
 * measurement. What must never happen is both sides resolving to the same
 * weights: that scores exactly 50% and reads as "the run is flat".
 */
const INFERENCE_URL = process.env.QZ_INFERENCE_URL || '';
const INFERENCE_URL_BASELINE = process.env.QZ_INFERENCE_URL_BASELINE || '';
// Version pinning: the server 409s a request whose required version it is not
// serving, so a mid-milestone reload to the next generation fails the opponent
// instead of quietly scoring half the games against different weights.
const REQUIRE_VERSION = process.env.QZ_REQUIRE_MODEL_VERSION || '';
const REQUIRE_VERSION_BASELINE = process.env.QZ_REQUIRE_MODEL_VERSION_BASELINE || '';

if (INFERENCE_URL && INFERENCE_URL === INFERENCE_URL_BASELINE) {
  throw new Error(
    'QZ_INFERENCE_URL and QZ_INFERENCE_URL_BASELINE are the same server; both sides of '
    + 'selfprev would play the same generation and score ~50% for no reason');
}

const remotes = [];
/**
 * One side's forward pass, in BOTH shapes the two trees need:
 *
 *   evaluate(config, state)               -> `puctSearch`
 *   evaluateFeatures(features, mask, out) -> the native tree
 *
 * The feature-shaped one is only built when `QZ_EVAL_RUST_TREE=1` asks for it.
 * On the remote path it comes from the same worker/socket as `evaluate`, so the
 * two shapes are the same weights over the same connection; on the scalar path
 * it is `createFeatureEvaluator`, which shares the loaded trunk.
 */
const buildEvaluator = async (label, url, requireVersion, weights) => {
  if (!url) {
    say(`${label}: scalar JS forward (no inference URL)`);
    // One load, both shapes: `loadWeights` is a 4.45M-parameter build.
    const loaded = weights();
    return {
      evaluate: createNetworkEvaluator(loaded),
      evaluateFeatures: RUST_TREE ? createFeatureEvaluator(loaded) : undefined
    };
  }
  const health = await probeInference(url);
  if (requireVersion && health.model_version !== requireVersion) {
    throw new Error(
      `${label}: ${url} is serving model_version=${health.model_version}, expected ${requireVersion}`);
  }
  say(`${label}: GPU inference at ${url} (model_version=${health.model_version})`);
  const remote = await createRemoteNetworkEvaluator({
    url, encodeState, legalMaskFloat, featureLen: FEATURE_LEN, requireVersion
  });
  remotes.push(remote);
  return {
    evaluate: remote.evaluate,
    // The native tree's leaves go to the GPU too. Without this, the only
    // feature-shaped evaluator in the repo is the scalar one, which is bolted
    // to an 8-plane dense-head trunk and cannot serve this network at all.
    evaluateFeatures: RUST_TREE ? remote.evaluateFeatures : undefined
  };
};

const candidateEvaluators = await buildEvaluator(
  'candidate', INFERENCE_URL, REQUIRE_VERSION, () => loadWeights(manifestSource, binSource));

// Every seed is a pure function of the iteration number.
const agentSeed = (1_000_003 + CFG.iteration * 100_003) >>> 0;
const evalSeed = (2_000_029 + CFG.iteration * 100_003) >>> 0;

const candidate = createPuctAgent({
  digest: weightsSha256,
  evaluate: candidateEvaluators.evaluate,
  evaluateFeatures: candidateEvaluators.evaluateFeatures,
  simulations: CFG.sims,
  maxConsidered: CFG.considered,
  seed: agentSeed
});

/** Shape one summary into the timeline's per-opponent record. */
const tally = (summary) => {
  const score = (summary.wins + summary.draws / 2) / Math.max(1, summary.games);
  return {
    games: summary.games,
    wins: summary.wins,
    losses: summary.losses,
    draws: summary.draws,
    score: Number(score.toFixed(4)),
    asA: { w: summary.sideSplits.A.wins, l: summary.sideSplits.A.losses, d: summary.sideSplits.A.draws },
    asB: { w: summary.sideSplits.B.wins, l: summary.sideSplits.B.losses, d: summary.sideSplits.B.draws },
    // A score inflated by opponent forfeits is not a score. Always reported.
    opponentFailures: summary.opponentFailures
  };
};

// One opponent's failure must not cost the milestone the other three, so each is
// scored inside its own try. A failed opponent's block carries `error` and NO
// `score` key: a zero would plot as "lost every game", which is a different
// claim from "did not run". The dashboard already tolerates a missing score.
// Raw per-game results per opponent, populated only in shard mode; the merge in
// eval-multishard.mjs needs the games themselves, not this process's totals.
const shardResults = {};

const against = async (label, buildBaseline, name) => {
  const t0 = Date.now();
  const elapsed = () => `${((Date.now() - t0) / 1000).toFixed(1)}s`;
  try {
    const baseline = await buildBaseline();
    const summary = await evaluateCheckpoint({
      config,
      book: EVAL_BOOK,
      candidate,
      baseline,
      openingLimit: EVAL_OPENING_LIMIT,
      seed: evalSeed,
      nodeBudget: CFG.nodeBudget,
      ...(CFG.concurrency > 0 ? { concurrency: CFG.concurrency } : {}),
      ...(SHARDED
        ? {
          collectResults: (results) => {
            shardResults[name] = {
              // Engine identity travels with the games: `summarizeEvaluation`
              // decides a win by comparing `result.engines[winner]` against the
              // contender id, so the merge must score against the same ids the
              // shard played under, never against ids it reconstructs.
              contender: { id: candidate.id, version: candidate.version },
              baseline: { id: baseline.id, version: baseline.version },
              games: results.map((result) => ({
                openingId: result.openingId,
                pairId: result.pairId,
                contenderSide: result.contenderSide,
                winner: result.winner,
                resultKind: result.resultKind,
                reason: result.reason,
                // Which side forfeited. `opponentFailures` is the count of
                // forfeits that were NOT the candidate's, so the merge cannot
                // compute it without this and a record built out of the
                // opponent's crashes would read as a record built out of play.
                failedPlayer: result.failedPlayer ?? null,
                engines: { A: result.engines.A, B: result.engines.B },
                // Carried so the merged summary's telemetry block is the real
                // aggregate over every game rather than a stub. Plain numbers and
                // strings; the forfeit `error` object is deliberately NOT carried
                // (it does not survive JSON and nothing scores off it).
                telemetry: result.telemetry
              }))
            };
          }
        }
        : {}),
      mode: 'fixed-node-budget-v1'
    });
    const row = { ...tally(summary), seconds: Number(((Date.now() - t0) / 1000).toFixed(1)) };
    say(`vs ${label}: ${pct(row.score)} (${row.wins}-${row.draws}-${row.losses}) over ${row.games} games, `
      + `opponentFailures=${row.opponentFailures}, ${elapsed()}`);
    return row;
  } catch (error) {
    const message = error?.message ? String(error.message) : String(error);
    process.stderr.write(`[${stamp().slice(11, 19)}] milestone: vs ${label} FAILED after ${elapsed()}: ${message}\n`);
    if (error?.stack) process.stderr.write(`${error.stack}\n`);
    return { error: message, seconds: Number(((Date.now() - t0) / 1000).toFixed(1)) };
  }
};

const t0 = Date.now();
say(`iteration ${CFG.iteration}, weights ${weightsSha256.slice(0, 12)}, ${CFG.pairs} pairs x ${SELECTED.length} opponent(s) `
  + `[${SELECTED.join(',')}], sims=${CFG.sims}, nodeBudget=${CFG.nodeBudget}, depth1NodeBudget=${DEPTH1_NODE_BUDGET}`);

// Resolved before any match, so a missing baseline is reported up front rather
// than after two opponents' worth of wall clock.
const selfBaseline = SELECTED.includes('selfprev') ? loadSelfBaseline() : null;

// How to build each opponent. Nothing runs until it is selected.
const BUILD = {
  random: {
    label: 'uniform random',
    build: () => createRandomBaseline({ seed: agentSeed })
  },
  depth1: {
    label: `classical WASM engine at ${DEPTH1_NODE_BUDGET} nodes (depth 1)`,
    build: async () => createDepth1Baseline(await createEngineAdapter(), DEPTH1_NODE_BUDGET)
  },
  selfprev: {
    label: `self at iteration ${selfBaselineIteration} (lag ${CFG.selfLag})`,
    build: () => createSelfPrevBaseline(selfBaseline, evalSeed)
  },
  classical: {
    label: 'classical WASM engine',
    build: () => createEngineAdapter()
  }
};

const results = {};
for (const name of SELECTED) {
  if (name === 'selfprev' && selfBaseline?.skipped) {
    // Not a failure and not a zero: the series simply has no point here.
    say(`vs selfprev: SKIPPED -- ${selfBaseline.skipped}`);
    results.vsSelfPrev = { skipped: selfBaseline.skipped, baselineIteration: selfBaselineIteration };
    continue;
  }
  const row = await against(BUILD[name].label, BUILD[name].build, name);
  if (name === 'selfprev') {
    row.baselineIteration = selfBaselineIteration;
    row.baselineWeightsSha256 = selfBaseline.digest;
  }
  results[OPPONENT_KEY[name]] = row;
}

// Shard mode stops here: a shard has played a SUBSET of the openings, so its
// totals are not a milestone and must never reach the timeline. It writes its raw
// games for the coordinator to merge and exits non-zero if any selected opponent
// failed, so a short merge is impossible rather than merely unlikely.
if (SHARDED) {
  const failed = SELECTED.filter((name) => {
    const row = results[OPPONENT_KEY[name]];
    return !(row && !row.error && (row.skipped || shardResults[name]));
  });
  const partial = {
    format: 'qz-eval-shard-partial-v1',
    shardIndex: CFG.shardIndex,
    shardCount: CFG.shardCount,
    // Everything the coordinator has to agree with before it merges: a partial
    // produced from a different book prefix, seed or budget is not a partial of
    // the same measurement.
    iteration: CFG.iteration,
    pairs: CFG.pairs,
    sims: CFG.sims,
    considered: CFG.considered,
    nodeBudget: CFG.nodeBudget,
    depth1NodeBudget: DEPTH1_NODE_BUDGET,
    evalSeed,
    agentSeed,
    weightsSha256,
    inputPlanes: NN_INPUT_PLANES,
    gameConcurrency: CFG.concurrency,
    opponents: SELECTED,
    // Which openings this shard owned, in canonical order, so the coordinator can
    // check the N shards' opening sets partition the prefix exactly.
    openingIds: SHARD_OPENINGS.map((opening) => opening.id),
    // Per-opponent debug totals over THIS shard's games only. Never merged --
    // the merge re-scores the games through the harness's own summarizer.
    shardTotals: Object.fromEntries(SELECTED.map((name) => [name, results[OPPONENT_KEY[name]] ?? null])),
    opponentResults: shardResults,
    failedOpponents: failed,
    wallSeconds: Number(((Date.now() - t0) / 1000).toFixed(1))
  };
  mkdirSync(dirname(CFG.shardOut), { recursive: true });
  writeFileSync(CFG.shardOut, JSON.stringify(partial));
  say(`shard ${CFG.shardIndex}/${CFG.shardCount}: ${SHARD_OPENINGS.length} openings, wrote ${CFG.shardOut}`);
  for (const remote of remotes) remote.close();
  if (failed.length > 0) {
    process.stderr.write(`milestone: shard ${CFG.shardIndex} FAILED opponents: ${failed.join(',')}\n`);
    process.exit(1);
  }
  process.exit(0);
}

const line = {
  ts: stamp(),
  iteration: CFG.iteration,
  weightsSha256,
  sims: CFG.sims,
  nodeBudget: CFG.nodeBudget,
  depth1NodeBudget: DEPTH1_NODE_BUDGET,
  pairs: CFG.pairs,
  // Scheduling only: games in flight per opponent. Recorded so a fast line and a
  // slow line are distinguishable as scheduling, not as a change in play. 0 means
  // the engine's own default was used.
  gameConcurrency: CFG.concurrency,
  inputPlanes: NN_INPUT_PLANES,
  // Which tree searched. The two are the same search, but they draw their
  // Gumbels from different points in the session stream, so two lines that
  // disagree here played different games and a small score delta between them
  // is sampling noise, not a strength change.
  tree: RUST_TREE ? 'rust-wasm' : 'js',
  // Which trunk produced these numbers. A remote and a scalar milestone are
  // comparable but not bit-identical (bf16 GPU vs f64 JS), so the line says so.
  backend: {
    candidate: INFERENCE_URL ? `gpu:${REQUIRE_VERSION || INFERENCE_URL}` : 'scalar',
    selfprevBaseline: SELECTED.includes('selfprev')
      ? (INFERENCE_URL_BASELINE ? `gpu:${REQUIRE_VERSION_BASELINE || INFERENCE_URL_BASELINE}` : 'scalar')
      : null
  },
  // What was actually played, so a short line is distinguishable from a line
  // whose opponents failed.
  opponents: SELECTED,
  // Unselected opponents are ABSENT, never zero: the dashboard draws a series
  // only where `score` is defined, and a zero would read as "lost every game".
  ...results,
  wallSeconds: Number(((Date.now() - t0) / 1000).toFixed(1))
};

// One complete line, one append: a dashboard tailing the file never reads a
// partial record.
mkdirSync(dirname(CFG.out), { recursive: true });
writeFileSync(CFG.out, `${JSON.stringify(line)}\n`, { flag: 'a' });
say(`appended to ${CFG.out}`);

for (const remote of remotes) {
  const ms = Number(remote.stats.waitNs / 1_000_000n);
  say(`inference: ${remote.stats.calls} positions, ${(ms / Math.max(1, remote.stats.calls)).toFixed(2)} ms/position`);
  remote.close();
}
