// Cluster self-play shard worker.
//
// Each process generates one shard. Set SHARD_INDEX to give it a disjoint seed range.
//
// Bootstrap mode (no weights) distils the deterministic classical engine.
// Network mode drives PUCT with exported weights.
import { openingBook, repoRoot, trainingDir } from '../paths.mjs';
import { readFileSync, mkdirSync, existsSync } from 'node:fs';

import { writeShard, SHARD_EXT } from './shard-format.mjs';

const ROOT = repoRoot;
const OUT_DIR = process.env.OUT_DIR || `${trainingDir}/runs/default/iter-000`;
const INDEX = Number(process.env.SHARD_INDEX ?? 0);
const GAMES = Number(process.env.GAMES_PER_SHARD ?? 20);
const SIMS = Number(process.env.SIMS ?? 32);
const CONSIDERED = Number(process.env.MAX_CONSIDERED ?? 8);
const SEED_BASE = Number(process.env.SEED_BASE ?? 1);
// BOOK ROTATION (QZ_BOOK_ROTATE). Off by default, and off is bit-identical.
//
// The opening index is (INDEX * GAMES + g) -- shard and game only, NO iteration term. So
// every iteration of a run draws the SAME roots in the SAME order: with 200 openings and
// 1216 games that is 200 neighbourhoods explored 6x each, iteration 1 through 30. It also
// caps any book at the 1216 openings the index can reach; a larger book is dead weight.
//
// Rotating by a hash of SEED_BASE fixes both. SEED_BASE is ITER*1000000 + 500001, so it
// varies per iteration and already reaches the worker -- but it must be HASHED, not added:
// 1000000 is divisible by every book size that divides it (2000, 4000, ...), so a bare
// `+ SEED_BASE` contributes exactly zero rotation for those sizes.
//
// Both workers compute this identically. batched-selfplay.mjs and cluster-selfplay.mjs
// document that game g of a shard uses the same opening as game g of the other path, and
// that parity is the reason either can be trusted as a reference for the other.
// WHICH BOOK. Hardcoding the filename made the book unwidenable: book4000.json could be
// generated, staged and sha-verified on the shared volume and still never opened by anything. Off
// (unset) uses the included book4000.json.
const BOOK_FILE = process.env.BOOK_FILE || openingBook;
const BOOK_ROTATE = process.env.BOOK_ROTATE === '1';
function bookRotation(size) {
  if (!BOOK_ROTATE || !(size > 0)) return 0;
  let h = Math.imul((SEED_BASE ^ 0x9e3779b9) >>> 0, 2654435761) >>> 0;
  h ^= h >>> 15; h = Math.imul(h, 2246822519) >>> 0; h ^= h >>> 13; h >>>= 0;
  return h % size;
}

const NODE_BUDGET = Number(process.env.NODE_BUDGET ?? 50000);
const WEIGHTS = process.env.WEIGHTS_DIR || '';        // empty => bootstrap mode
// Kept behaviourally consistent with `batched-selfplay.mjs`, which is the
// production PUCT path. Same env names, same defaults, same draw arithmetic.
const EXPLORATION = process.env.EXPLORATION || 'visitTemperature';
const EPSILON = Number(process.env.EPSILON ?? 0.15);
const TEMPERATURE = Number(process.env.TEMPERATURE ?? 1.0);
const T_MOVES = Number(process.env.T_MOVES ?? 24);
const PLY_CAP = Number(process.env.PLY_CAP ?? 200);
// Mix this much uniform-over-LEGAL mass into the policy target.
//
// The search considers at most MAX_CONSIDERED root actions, and on the 9x9 board
// a mid-game position has ~60 legal moves against a default of 16 considered.
// Every legal move the search never looked at therefore receives a target of
// EXACTLY zero -- measured on iteration 315's real shards: 59.7 legal actions but
// only 11.4 nonzero target entries. So the policy is trained to rule out roughly
// three quarters of its options, and which ones get looked at is decided by the
// prior the same net produced. That is a narrowing with no path back: a move the
// prior underrates is never considered, so it is targeted to zero, so the prior
// underrates it more.
//
// A uniform floor over legal moves breaks the loop and costs nothing -- no extra
// simulations, no extra wall clock. It is a floor, not a redistribution of what
// the search found: the visit distribution keeps (1 - alpha) of the mass and its
// ordering is untouched.
const TARGET_SMOOTH = Number(process.env.TARGET_SMOOTH ?? 0);

const eng = await import('../../js/normal-duel-engine.mjs');
const { encodeState, legalMaskFloat, encodeLegalPolicyTarget } =
  await import('../../js/normal-duel-nn-encoding.mjs');
const { createLcg32 } = await import('../../js/lcg32.mjs');
const { createInitialState, applyAction, decodeAction, legalActionCodes, encodeAction } = eng;

const book = JSON.parse(readFileSync(BOOK_FILE, 'utf8'));
const config = book.config;

/**
 * Sample an action code from `target^(1/T)`, mirroring Rust's
 * `sample_visit_temperature` in `rust/normal-duel-core/src/selfplay.rs`.
 *
 * Three details are load-bearing for agreement with the Rust path, not stylistic:
 *
 *   - `target` is the ALREADY-NORMALISED policy target, not the raw visit map,
 *     so both sides raise the same f32 values to the same power.
 *   - traversal is ascending code order, so the accumulator sees the same
 *     addition sequence.
 *   - `T === 1` skips `Math.pow` entirely. That is the default, and `pow` is not
 *     guaranteed identical across the wasm and native builds.
 *
 * `roll` must come from `word / 2**32` -- a power-of-two divisor, hence exact in
 * both f64 and JS number, which is the whole reason this draw is reproducible.
 *
 * Returns null when the target has no mass, leaving the caller on the argmax.
 */
function sampleVisitTemperature(target, temperature, roll) {
  const exponent = 1 / temperature;
  const weigh = (p) => (temperature === 1 ? p : Math.pow(p, exponent));
  let total = 0;
  for (const p of target) if (p > 0) total += weigh(p);
  if (!(total > 0) || !Number.isFinite(total)) return null;
  const threshold = roll * total;
  let acc = 0;
  let last = null;
  for (let code = 0; code < target.length; code += 1) {
    const p = target[code];
    if (p <= 0) continue;
    acc += weigh(p);
    last = code;
    if (acc > threshold) return code;
  }
  // Float error can leave `acc` a hair under `threshold` on the final code.
  return last;
}

/**
 * target <- (1 - alpha) * target + alpha * uniform(legal)
 *
 * Applied to the visit distribution AND to the one-hot classical-distillation
 * target, deliberately: a one-hot is the most extreme version of the same
 * problem, asserting that every other legal move is worthless.
 *
 * Returns the input untouched when alpha is 0, so the default path is
 * bit-identical to before.
 */
function smoothTarget(target, legalMask) {
  if (!(TARGET_SMOOTH > 0)) return target;
  let legal = 0;
  for (let i = 0; i < legalMask.length; i += 1) if (legalMask[i] > 0) legal += 1;
  if (legal < 2) return target;
  const share = TARGET_SMOOTH / legal;
  const keep = 1 - TARGET_SMOOTH;
  for (let i = 0; i < target.length; i += 1) {
    target[i] = legalMask[i] > 0 ? target[i] * keep + share : target[i] * keep;
  }
  return target;
}

// (state, rng) -> { action, visitCounts }
//
// `visitCounts` is the search's full visit distribution, which is the whole
// point of AlphaZero: the visit counts are a BETTER policy than the prior that
// produced them, so training the prior toward them ratchets strength upward
// each iteration. Returning only the argmax and recording a one-hot -- which is
// what this worker did for its first 114 iterations -- deletes that ratchet:
// the policy is then trained to reproduce its own argmax, a self-consistent
// fixed point that cannot improve. It also degrades, because one-hot targets
// are maximally confident, so fitting them collapses policy entropy, which
// makes the search explore less, which makes the next argmax noisier.
//
// null for the classical teacher, where a one-hot of the expert's move IS the
// correct distillation target.
let chooseMove;
let label;
let closeEvaluator = () => {};
if (WEIGHTS) {
  const { puctSearch, effectiveVisitCounts } =
    await import('../../js/normal-duel-puct-search.mjs');
  let evaluate;
  // Prefer the ONNX kernel when the iteration exported one: measured 0.94 ms
  // per position against 26.9 ms for the scalar JS forward, verified to agree
  // with it to 1.4e-6 on policy logits. Fall back to the scalar path so an
  // iteration without an exported model still runs rather than failing.
  const onnxPath = `${WEIGHTS}/model.onnx`;
  if (existsSync(onnxPath)) {
    const { createOnnxEvaluator } = await import(`./onnx-evaluator.mjs`);
    const ev = createOnnxEvaluator({ modelPath: onnxPath, encodeState, legalMaskFloat, config });
    evaluate = ev.evaluate;
    closeEvaluator = () => ev.close();
    label = `puct(sims=${SIMS}, onnx)`;
  } else {
    const { loadWeights, createNetworkEvaluator } =
      await import('../../js/normal-duel-nn-runtime.mjs');
    evaluate = createNetworkEvaluator(loadWeights(
      readFileSync(`${WEIGHTS}/weights.manifest.json`, 'utf8'),
      readFileSync(`${WEIGHTS}/weights.bin`)
    ));
    label = `puct(sims=${SIMS}, scalar-js)`;
  }
  chooseMove = (state, rng) => {
    const result = puctSearch({
      config, state, evaluate, simulations: SIMS, maxConsidered: CONSIDERED, cPuct: 1.4, random: rng
    });
    // effectiveVisitCounts falls back to a one-hot only when the tree recorded
    // no visits at all, so a degenerate search still yields a usable target.
    return { action: decodeAction(config, result.actionCode), visitCounts: effectiveVisitCounts(result) };
  };
} else {
  const rel = `${ROOT}/rust/target/wasm-candidate/release`;
  const wasm = await import(`${rel}/normal-duel-wasm.mjs`);
  await wasm.default({ module_or_path: readFileSync(`${rel}/normal-duel-wasm_bg.wasm`) });
  chooseMove = (state) => ({
    action: JSON.parse(
      wasm.normalDuelSearchNodes(JSON.stringify({ config, state, nodeBudget: NODE_BUDGET }))).action,
    visitCounts: null
  });
  label = `classical(${NODE_BUDGET} nodes)`;
}

const started = Date.now();
// Finished records, each already float32. Held as typed arrays and packed into
// one flat buffer at the end: the binary shard format is exactly this
// concatenation, so there is no serialisation step to speak of.
const emitted = [];
let plyTotal = 0;
const outcomes = {};
const zCounts = { '-1': 0, 0: 0, 1: 0 };
let entropySum = 0;
let entropyCount = 0;

for (let g = 0; g < GAMES; g += 1) {
  const gameSeed = (SEED_BASE + INDEX * GAMES + g) >>> 0;
  const rng = createLcg32(gameSeed);
  // Walk the 200-opening book so shards cover different lines.
  const opening = book.openings[(bookRotation(book.openings.length) + INDEX * GAMES + g) % book.openings.length];
  let state = createInitialState(config);
  for (const code of opening.actionCodes) state = applyAction(config, state, decodeAction(config, code));

  const pending = [];
  while (state.outcome.kind === 'ongoing' && state.ply < PLY_CAP) {
    const { action: expert, visitCounts } = chooseMove(state, rng);
    const expertCode = encodeAction(config, expert);
    const legal = legalActionCodes(config, state);
    if (!legal.includes(expertCode)) throw new Error(`illegal expert move at ply ${state.ply}`);

    // Float32Array.from, not Array.from: the record goes to disk as float32, so
    // rounding at encode time makes what is written bit-identical to what the
    // encoders produced, and the pack step below is then a plain `set()`.
    pending.push({
      features: Float32Array.from(encodeState(config, state)),
      // Search visit distribution when there is one; a one-hot of the teacher's
      // move only for classical distillation, where that is the right target.
      policyTarget: Float32Array.from(smoothTarget(
        encodeLegalPolicyTarget(config, state, visitCounts ?? new Map([[expertCode, 1]])),
        legalMaskFloat(config, state))),
      legalMask: Float32Array.from(legalMaskFloat(config, state)),
      turn: state.position.turn
    });

    // Mean target entropy, reported per shard. A one-hot target has entropy 0,
    // which is exactly how the discarded-visit-counts bug was finally caught --
    // measured, after 114 iterations of it going unnoticed. Emitting it makes
    // the regression impossible to reintroduce silently: PUCT shards must show
    // entropy > 0, bootstrap shards are one-hot by design and must show 0.
    const target = pending[pending.length - 1].policyTarget;
    let h = 0;
    for (const p of target) if (p > 0) h -= p * Math.log(p);
    entropySum += h;
    entropyCount += 1;

    // Exploration diversifies the states visited; the recorded target above is
    // ALWAYS the search's distribution for the state actually visited, and is
    // written before this block for exactly that reason.
    //
    // RNG stream: both branches draw from the same per-game `rng` at the same
    // point, immediately after the target is encoded. visitTemperature consumes
    // exactly ONE word per ply while the temperature phase is live and ZERO
    // after it -- unconditionally within the phase, so the stream offset is a
    // pure function of the ply index. uniformEpsilon consumes one word for the
    // probe plus one more only when the probe accepts, which is the incumbent
    // arithmetic and must not be "cleaned up": `(word % 10000) / 10000` is not
    // interchangeable with `word / 2**32` at the threshold.
    let played = expert;
    if (EXPLORATION === 'uniformEpsilon') {
      if (EPSILON > 0 && (rng() % 10000) / 10000 < EPSILON) {
        played = decodeAction(config, legal[rng() % legal.length]);
      }
    } else if (visitCounts && state.ply < T_MOVES) {
      // Bootstrap shards have no visit counts -- a classical teacher's one-hot
      // is the target AND the move, so there is nothing to sample from and no
      // draw is taken.
      const code = sampleVisitTemperature(target, TEMPERATURE, rng() / 4294967296);
      if (code !== null) played = decodeAction(config, code);
    }
    state = applyAction(config, state, played);
    plyTotal += 1;
  }

  const o = state.outcome;
  outcomes[o.kind] = (outcomes[o.kind] ?? 0) + 1;
  for (const rec of pending) {
    const z = o.kind === 'win' ? (rec.turn === o.winner ? 1 : -1) : 0;
    zCounts[String(z)] += 1;
    emitted.push({ ...rec, z });
  }
}

// Pack into the flat [features | policyTarget | legalMask | z] array the shard
// format is. Field widths come from the encoders rather than a constant here,
// and every record is checked against the first, so a plane-count change cannot
// write a ragged file that the header would then describe wrongly.
const FEATURE_LEN = emitted.length ? emitted[0].features.length : 0;
const POLICY_SIZE = emitted.length ? emitted[0].policyTarget.length : 0;
const RECORD_FLOATS = FEATURE_LEN + 2 * POLICY_SIZE + 1;
const packed = new Float32Array(emitted.length * RECORD_FLOATS);
for (let i = 0; i < emitted.length; i += 1) {
  const rec = emitted[i];
  if (rec.features.length !== FEATURE_LEN || rec.policyTarget.length !== POLICY_SIZE
      || rec.legalMask.length !== POLICY_SIZE) {
    throw new Error(
      `record ${i} is ragged: features=${rec.features.length}, ` +
      `policy=${rec.policyTarget.length}, mask=${rec.legalMask.length}; ` +
      `expected ${FEATURE_LEN}/${POLICY_SIZE}/${POLICY_SIZE}`);
  }
  const base = i * RECORD_FLOATS;
  packed.set(rec.features, base);
  packed.set(rec.policyTarget, base + FEATURE_LEN);
  packed.set(rec.legalMask, base + FEATURE_LEN + POLICY_SIZE);
  packed[base + FEATURE_LEN + 2 * POLICY_SIZE] = rec.z;
}

mkdirSync(OUT_DIR, { recursive: true });
// writeShard writes .tmp then renames: a reader never sees a partial shard.
const shard = `${OUT_DIR}/shard-${String(INDEX).padStart(4, '0')}${SHARD_EXT}`;
const shardBytes = writeShard(shard, packed, emitted.length, {
  featureLen: FEATURE_LEN, policyLen: POLICY_SIZE, maskLen: POLICY_SIZE, zLen: 1
});

closeEvaluator();   // release the ONNX worker thread so this process can exit

console.log(JSON.stringify({
  shard: INDEX, mode: label, games: GAMES, positions: emitted.length,
  exploration: EXPLORATION === 'uniformEpsilon'
    ? `uniformEpsilon(eps=${EPSILON})`
    : `visitTemperature(T=${TEMPERATURE}, moves=${T_MOVES})`,
  shardFormat: 'bin/v1', shardBytes,
  meanPlies: +(plyTotal / GAMES).toFixed(1), outcomes, zCounts,
  meanTargetEntropy: +(entropyCount ? entropySum / entropyCount : 0).toFixed(4),
  seconds: +((Date.now() - started) / 1000).toFixed(1)
}));
