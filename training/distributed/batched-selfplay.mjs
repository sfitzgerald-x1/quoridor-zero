// Batched self-play shard worker: Rust PUCT over WASM, ONNX in real batches.
//
// The shape of the win
// --------------------
// `cluster-selfplay.mjs` runs the search in JS and evaluates ONE position per
// call, each call a blocking SharedArrayBuffer round trip to an ONNX worker
// thread. At 128 sims x ~60 plies x 20 games that is ~150k round trips per
// shard, and the GPU/CPU kernel sees a batch of 1 every time.
//
// Here the search lives in Rust. `collect()` walks every concurrent game to its
// next leaf, so one ONNX call evaluates N positions:
//
//     const n = batch.collect();   // N leaves, one per live game
//     await session.run(...)       // ONE forward pass, dims [n, 8, 9, 9]
//     batch.submit(n);
//
// Each game still holds at most one outstanding leaf, so no game's search is
// perturbed by batching: no virtual loss, no tree parallelism. The batch is
// across games, never within one. That is what makes the per-game result
// identical to the serial path.
//
// The detached-view hazard
// ------------------------
// Every buffer here is a typed-array view over `WebAssembly.Memory.buffer`.
// Growing the wasm heap replaces that ArrayBuffer and detaches every existing
// view. A detached view does not throw on read in the shape we use it — it
// reads as an empty/zero window — so the failure mode is not a crash, it is a
// shard full of zero features and zero policy targets that trains happily and
// silently poisons the run. Two defences:
//
//   1. Rust pre-allocates features/policy/value/legalMask/records at final size
//      in the constructor (see NormalDuelSelfPlayBatch's docs).
//   2. `views()` below compares `memory.buffer` identity on every access and
//      rebuilds when it changed. The tree arenas still allocate as a search
//      deepens, so (1) narrows the window and (2) closes it.
//
// Never hoist a view across a call into wasm. Always go through `views()`.

import { openingBook, repoRoot, trainingDir } from '../paths.mjs';
import { createHash } from 'node:crypto';
import { readFileSync, mkdirSync, realpathSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

import {
  writeShard, writeRepWindow, repWindowPath, SHARD_EXT, SHARD_STATE_FIELDS,
  writeAuxTargets, auxTargetsPath, auxMarginFor, AUX_WALL_MAP_WORDS
} from './shard-format.mjs';

const ROOT = repoRoot;
const OUT_DIR = process.env.OUT_DIR || `${trainingDir}/runs/default/iter-000`;
const INDEX = Number(process.env.SHARD_INDEX ?? 0);
const GAMES = Number(process.env.GAMES_PER_SHARD ?? 20);
const SIMS = Number(process.env.SIMS ?? 32);
// PLAYOUT-CAP RANDOMISATION (plan section 5c). Unset SIMS_HI = off, and off is
// bit-identical to before: SIMS_THIS is then SIMS and nothing else on this path reads
// the new names.
//
// PER SHARD, not per game. `options.simulations` is fixed for the whole runBatch call
// and the Rust driver plays every game in the shard under it, so per-game variation
// would mean either changing that boundary or calling runBatch twice and stitching
// `records`, `window` and `lens` back together. That is the corpus-writing path, where
// this project's most expensive failures live -- a wrong corpus does not error, it
// trains. Shard granularity buys the same thing statistically (shards are i.i.d. draws
// from the same opening book, 32 games each) for none of that risk.
//
// THE COST IS NOT 1.75x WALL-CLOCK, and the plan's estimate should be read as GPU-time.
// The job waits for its slowest shard, so an iteration with any 2048-sim shard takes
// ~4x a 512-sim iteration in wall-clock while costing ~1.75x in GPU-hours. Games per
// shard are deliberately NOT reduced to rebalance: that would hand the deep arm ~20%
// fewer positions and confound depth with corpus size, which is the one thing this
// experiment cannot afford.
//
// Selection is deterministic in INDEX so a rerun of the same shard is the same depth,
// and the choice is stamped into the shard's own stats line rather than inferred.
// QZ_PCR_BEGIN -- extracted verbatim by distributed/playout-cap.test.mjs
const SIMS_HI = Number(process.env.SIMS_HI ?? 0);
// SOLVER RESCORING. Unset = off, and off is bit-identical: the key is omitted from the
// options entirely, so the wire bytes match every corpus before it.
//
// The engine replaces `z` with the endgame solver's EXACT value on plies where both
// wall stocks are empty and the race is decidable -- roughly a quarter of moves. `z`
// there records who blundered later in a position whose value was already determined.
const RESCORE_SOLVED = process.env.RESCORE_SOLVED === '1';
const SIMS_HI_FRACTION = Number(process.env.SIMS_HI_FRACTION ?? 0.25);
function shardIsDeep(index) {
  if (!(SIMS_HI > 0) || !(SIMS_HI_FRACTION > 0)) return false;
  // A cheap integer hash, so "every 4th shard" does not line up with anything in the
  // opening book: openings are assigned by INDEX * GAMES, and a stride selector would
  // correlate depth with a fixed slice of the book.
  // Math.imul, NOT `*`. JS numbers are doubles: `h * 2246822519` with h near 2^32 needs
  // 63 bits of mantissa, gets 53, and the low bits -- the only ones `% 1000` reads --
  // are rounding noise. The first cut did that and selected 28 of 38 shards at a
  // nominal 25%, which would have run the deep arm at ~4x cost everywhere and made it a
  // different experiment than the one section 5c designed. Caught by the fraction case.
  let h = Math.imul(index + 1, 2654435761) >>> 0;
  h ^= h >>> 15; h = Math.imul(h, 2246822519) >>> 0; h ^= h >>> 13; h >>>= 0;
  return (h % 1000) / 1000 < SIMS_HI_FRACTION;
}
// QZ_PCR_END
const DEEP = shardIsDeep(INDEX);
const SIMS_THIS = DEEP ? SIMS_HI : SIMS;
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

const WEIGHTS = process.env.WEIGHTS_DIR || '';
// Exploration recipe. AlphaZero's is the default: sample the played move from
// the search's own visit counts for the opening, then play argmax. `EXPLORATION=
// uniformEpsilon` restores the legacy uniform-random-move path so the two can be
// compared; EPSILON is read only on that path.
const EXPLORATION = process.env.EXPLORATION || 'visitTemperature';
const EPSILON = Number(process.env.EPSILON ?? (EXPLORATION === 'uniformEpsilon' ? 0.15 : 0));
const TEMPERATURE = Number(process.env.TEMPERATURE ?? 1.0);
// Absolute plies, like PLY_CAP: the count includes the forced book opening,
// whose plies no search produced. 24 covers the opening phase of a ~48-ply game.
const T_MOVES = Number(process.env.T_MOVES ?? (EXPLORATION === 'visitTemperature' ? 24 : 0));
const PLY_CAP = Number(process.env.PLY_CAP ?? 200);

/**
 * Strict parse for a design-delta knob.
 *
 * Deliberately NOT the `Number(process.env.X ?? default)` form used above. That
 * form is safe for a knob whose wrong value is merely wrong; it is NOT safe for
 * the knobs that define which ARM is running, because every way of getting it
 * wrong lands on the default and the default is another arm:
 *
 *   * `??` catches only `undefined`, so `DIRICHLET_EPS=` (empty -- trivially
 *     produced by `-- DIRICHLET_EPS=$EPS` with EPS unset) is `Number('')`,
 *     which is exactly 0.
 *   * `Number('abc')` is NaN, and NaN > 0 is false.
 *   * `Number('1e-400')` UNDERFLOWS to exactly 0 while the text plainly names a
 *     nonzero quantity.
 *
 * All three run b2 as b1 and stamp `"dirichlet":"off"` in the runlog, so the
 * arm reports itself honestly as the thing it was not meant to be and nothing
 * anywhere errors. A knob that is SET must be usable or fatal; only an ABSENT
 * knob may default.
 */
export function knobNumber(name, fallback, { min, max, maxExclusive = false }) {
  const raw = process.env[name];
  if (raw === undefined) return fallback;
  const value = Number(raw);
  const range = `[${min}, ${max}${maxExclusive ? ')' : ']'}`;
  const bad = (why) => new Error(
    `${name}=${JSON.stringify(raw)} is not usable: ${why}. This knob selects the ` +
    'ablation arm, so an unusable value is fatal rather than defaulted — running ' +
    `on ${fallback} here would silently produce a different arm's data.`);
  if (raw.trim() === '') throw bad('empty');
  if (!Number.isFinite(value)) throw bad('not a finite number');
  if (value < min || (maxExclusive ? value >= max : value > max)) {
    throw bad(`outside ${range}`);
  }
  // Underflow: strip the exponent and ask whether the mantissa was zero too.
  // `0`, `0.0`, `+0`, `0e0` are honest zeros; `1e-400` is not.
  if (value === 0 && Number(raw.replace(/[eE].*$/, '')) !== 0) {
    throw bad('underflows to zero');
  }
  return value;
}

export function knobEnum(name, fallback, allowed) {
  const raw = process.env[name];
  if (raw === undefined) return fallback;
  // An omitted option can arrive as an empty environment variable. Use the
  // same default for both forms, and validate any supplied value below.
  if (raw === '') return fallback;
  if (!allowed.includes(raw)) {
    throw new Error(
      `${name}=${JSON.stringify(raw)} is not one of ${allowed.join(', ')}. ` +
      'This knob selects the ablation arm, so an unusable value is fatal rather ' +
      `than defaulted — running on ${fallback} here would silently produce a ` +
      "different arm's data.");
  }
  return raw;
}

// Root search algorithm (D4). `classic` is plain PUCT at the root with
// visit-count targets; `gumbel` is sequential halving with completed-Q targets.
export const ROOT_MODE = knobEnum('ROOT_MODE', 'gumbel', ['gumbel', 'classic']);
// Dirichlet root floor (D3). Off by default: eps = 0 means the engine builds no
// noise vector at all, so the wire options and the games are byte-identical to a
// build without the feature.
//
// The bounds are the ENGINE's, not invented here: `PuctParams` validation
// requires eps in [0, 1] and, when eps > 0, alpha in
// [MIN_DIRICHLET_ALPHA, 1) = [0.01, 1). Copying them rather than picking
// something looser is the whole point of the layer -- a value this file waves
// through only to have `SelfPlayBatch::new` reject it has moved the failure from
// launch to four minutes into the first iteration, which is precisely what the
// rest of this commit is about. If the engine's bounds move, these move with
// them; they are the same numbers by intent, not by coincidence.
export const DIRICHLET_EPS = knobNumber('DIRICHLET_EPS', 0, { min: 0, max: 1 });
export const DIRICHLET_ALPHA =
  knobNumber('DIRICHLET_ALPHA', 0.15, { min: 0.01, max: 1, maxExclusive: true });

// Auxiliary targets (WALL-PHASE-PLAN section 4, B1). Off by default, and off is
// BIT-IDENTICAL: with the knob unset nothing below reads the record meta block,
// nothing replays a game, and the shard and its .repwin sidecar are written from
// exactly the same buffers by exactly the same calls. The only artefact the knob
// adds is a second sidecar; it never touches a byte of the shard.
//
// An enum rather than a truthiness test on purpose. `QZ_AUX_TARGETS=true` and
// `QZ_AUX_TARGETS=yes` are the spellings an operator actually types, and both are
// truthy strings -- so a bare `=== '1'` would run the CONTROL arm under the
// treatment arm's launch line and stamp it honestly as aux-on. Fatal instead.
export const AUX_TARGETS = knobEnum('QZ_AUX_TARGETS', '0', ['0', '1']) === '1';

const C_PUCT = Number(process.env.C_PUCT ?? 1.4);
const INTRA_OP = Number(process.env.ORT_INTRA_OP ?? 1);
const INTER_OP = Number(process.env.ORT_INTER_OP ?? 1);
const WRITE_SHARD = process.env.WRITE_SHARD !== '0';

/**
 * The design-delta half of the wire options — the part that distinguishes b1
 * from b2 from b3.
 *
 * Split out of `main`'s options literal so it can be asserted without a wasm
 * heap, a book, or a GPU: "does this env actually reach the engine" is the
 * question the b2 launch turns on, and it used to be answerable only by
 * running a shard.
 *
 * Keys are sent only when non-default, and the reason is now WORSE than the one
 * this comment used to give.
 *
 * It said the DTO has `deny_unknown_fields`, so an older engine REFUSES an
 * unknown key and the shard fails loudly. That is true of the build the #16
 * postmortem was written against. It is NOT true of the public engine's main,
 * where `SelfPlayOptionsDto` has no `deny_unknown_fields` and no `rootMode` or
 * `dirichletEpsilon` at all -- so against a main-built engine these keys are
 * silently IGNORED, and the arm runs as b1 while the runlog stamps it honestly
 * as the thing it was not. A loud refusal is the good case; the quiet one is
 * what the staged binary actually does.
 *
 * Which makes omitting them non-negotiable rather than merely polite: an arm
 * that needs a design key needs a staged engine that HAS it, and the engine
 * build hash in the runlog is the only thing that says which one ran. Omitting
 * them leaves the wire bytes byte-identical for every existing arm.
 */
export function designOptions() {
  return {
    ...(ROOT_MODE === 'gumbel' ? {} : { rootMode: ROOT_MODE }),
    ...(DIRICHLET_EPS > 0
      ? { dirichletEpsilon: DIRICHLET_EPS, dirichletAlpha: DIRICHLET_ALPHA }
      : {}),
    ...(RESCORE_SOLVED ? { rescoreSolved: true } : {})
  };
}

// Plane count is a property of the network generation, not of this file: the
// 6x64 trunk took 8 planes (648 floats), the 15x128 trunk takes 10 (810).
// `runBatch` cross-checks this against the wasm layout and throws on a
// mismatch, so a stale value cannot quietly reinterpret the feature buffer.
const INPUT_PLANES = Number(process.env.QZ_INPUT_PLANES ?? 10);
const FEATURE_LEN = INPUT_PLANES * 9 * 9;
// Exported because `reanalyse.mjs` must assert the engine's policy width
// against it: `maskedSoftmaxInto` below iterates THIS constant rather than a
// parameter, so a caller whose policy width differs would mask at the wrong
// stride.
export const POLICY_SIZE = 209;
// Uniform-over-legal mass mixed into every policy target. The search considers
// MAX_CONSIDERED root actions against ~60 legal on 9x9, so an unconsidered legal
// move gets a target of exactly zero -- 59.5 legal against 11.2 nonzero, measured
// on iteration 485's shards. The set that gets considered is chosen by the prior
// the same net produced, so a move it underrates is never examined, is trained to
// zero, and is underrated harder next iteration. This floor breaks that loop and
// costs no simulations. 0 leaves the records bit-identical.
const TARGET_SMOOTH = Number(process.env.TARGET_SMOOTH ?? 0);

/**
 * The record version this run REQUIRES the staged engine to emit, or ''.
 *
 * Unset is the loop's setting and means "whatever the engine emits", which is
 * right for a self-play loop: the window is a moving average and a schema
 * cutover mid-run is a thing the readers already handle.
 *
 * It is NOT right for a one-shot corpus. The staged wasm is a file at a path,
 * restaged by hand, and it has already been staged from the wrong branch once in
 * the other direction. A v1 engine under a v2 generation leg does not fail: it
 * writes a perfectly valid v1 corpus, stamps `bin/v1` in a runlog nobody reads
 * until later, and hands the reanalyse pass a window whose state can only be
 * synthesized -- which is the exact corpus this pivot exists to prevent, arrived
 * at with every job green. Verified empirically against an engine built from
 * origin/main: this worker wrote v1, stateLen 0, no sidecar, exit 0.
 *
 * So the generation leg states its requirement and the run stops at startup.
 */
const REQUIRE_RECORD_VERSION = process.env.QZ_REQUIRE_RECORD_VERSION || '';

/**
 * Check the staged engine against that requirement, BEFORE the first game.
 *
 * Before, and not at the write: a shard is ~an hour of a worker's life, and a
 * refusal that lands after it has been played is a refusal that has already
 * spent what it was meant to save. Exported so it can be tested without a wasm
 * heap.
 */
export function assertRecordVersion(layout, required = REQUIRE_RECORD_VERSION) {
  if (!required) return;
  const want = Number(required);
  if (!Number.isInteger(want) || want < 1) {
    throw new Error(
      `QZ_REQUIRE_RECORD_VERSION=${JSON.stringify(required)} is not a record version`);
  }
  // An engine that predates the layout key reports nothing, and "nothing" is v1.
  const got = layout.recordVersion ?? 1;
  if (got !== want) {
    throw new Error(
      `staged engine emits record version ${got}, this run requires ${want}. ` +
      (got < want
        ? 'A v1 engine does not fail under a v2 leg -- it writes a valid v1 corpus '
          + 'with no ply, no repetition window and no sidecar, and the whole point '
          + 'of this run is a corpus that carries them. Restage the engine.'
        : 'The staged engine is NEWER than this run asked for; nothing here knows '
          + 'what its extra columns mean.'));
  }
}

// Remote GPU inference. Unset => the local ONNX path below, unchanged, which
// is what the parity suite and small runs use.
const INFERENCE_URL = process.env.QZ_INFERENCE_URL || '';

const ORT_SEARCH_PATH = [
  process.env.QZ_ORT_PATH,
  trainingDir
].filter(Boolean);

export function loadOrt() {
  const errors = [];
  for (const base of ORT_SEARCH_PATH) {
    try {
      const require = createRequire(join(base, 'qz-batched-selfplay-resolver.cjs'));
      const ort = require('onnxruntime-node');
      return ort.default ?? ort;
    } catch (error) { errors.push(`${base}: ${error.message}`); }
  }
  throw new Error(`onnxruntime-node not resolvable from [${errors.join(' | ')}]`);
}

/**
 * A batched ONNX forward pass.
 *
 * Deliberately NOT routed through `onnx-evaluator.mjs`: that module's whole
 * purpose is a synchronous single-position bridge for a synchronous JS search,
 * and pushing a batch through it would be N round trips — exactly the cost this
 * module exists to delete. Here the caller is already an explicit async loop,
 * so `await session.run()` on the main thread needs no bridge at all.
 *
 * The input tensor is re-cut per call to `[n, 8, 9, 9]` because `n` shrinks as
 * games finish; the model's batch axis is dynamic, so no re-export is needed.
 */
export async function createBatchedOnnx({ modelPath, maxBatch }) {
  const ort = loadOrt();
  const session = await ort.InferenceSession.create(modelPath, {
    intraOpNumThreads: INTRA_OP,
    interOpNumThreads: INTER_OP
  });
  // One host buffer at the maximum batch, sliced down per call. ORT copies out
  // of it before run() resolves, so reuse is safe.
  const feed = new Float32Array(maxBatch * FEATURE_LEN);
  const stats = { calls: 0, positions: 0, runNs: 0n };

  async function run(features, n) {
    feed.set(features.subarray(0, n * FEATURE_LEN));
    const input = n === maxBatch ? feed : feed.subarray(0, n * FEATURE_LEN);
    const started = process.hrtime.bigint();
    const outputs = await session.run({
      planes: new ort.Tensor('float32', input, [n, INPUT_PLANES, 9, 9])
    });
    stats.runNs += process.hrtime.bigint() - started;
    stats.calls += 1;
    stats.positions += n;
    return { logits: outputs.policy.data, values: outputs.value.data };
  }

  return { run, stats, close: () => session.release?.() };
}

/**
 * Masked softmax, reproduced operation for operation from
 * `onnx-evaluator.mjs`: mask BEFORE the softmax and skip illegal codes rather
 * than exponentiating a large negative fill, so illegal entries stay exactly
 * `+0` and not a denormal.
 *
 * This is not cosmetic. Rust's `expand` renormalises the priors over the legal
 * codes in f64, so softmaxing all 209 logits and letting `expand` divide would
 * be algebraically identical and numerically different — and the parity suite
 * that pins this search against JS `puctSearch` is bit-exact. Masking here is
 * what keeps the batched path on the same float path as the serial one.
 */
export function maskedSoftmaxInto(logits, mask, base, out, outBase) {
  let max = -Infinity;
  for (let code = 0; code < POLICY_SIZE; code += 1) {
    const l = logits[base + code];
    if (mask[base + code] > 0 && l > max) max = l;
  }
  let total = 0;
  for (let code = 0; code < POLICY_SIZE; code += 1) {
    if (mask[base + code] <= 0) { out[outBase + code] = 0; continue; }
    const weight = Math.exp(logits[base + code] - max);
    out[outBase + code] = weight;
    total += weight;
  }
  // Terminal leaves have no legal actions; hand back all-zero rather than
  // dividing by zero, exactly as the scalar runtime does.
  if (total > 0) {
    for (let code = 0; code < POLICY_SIZE; code += 1) {
      if (out[outBase + code] !== 0) out[outBase + code] /= total;
    }
  }
}

/**
 * Views over wasm memory, rebuilt whenever the heap moved.
 *
 * `memory.buffer` identity is the only reliable signal that growth happened —
 * `ArrayBuffer.prototype.detached` exists but the buffer we hold a reference to
 * is the OLD one, and checking a stale object tells us nothing about the live
 * heap. Comparing identity against `memory.buffer` on every access is cheap
 * (one property read plus a `!==`) and is the belt to the pre-allocation's
 * braces.
 */
function createViews(memory, batch) {
  let buffer = null;
  let v = null;
  return function views() {
    if (buffer !== memory.buffer) {
      buffer = memory.buffer;
      v = {
        features: new Float32Array(buffer, batch.featuresPtr(), batch.featuresLen()),
        legal: new Float32Array(buffer, batch.legalMaskPtr(), batch.policyLen()),
        policy: new Float32Array(buffer, batch.policyPtr(), batch.policyLen()),
        value: new Float32Array(buffer, batch.valuePtr(), batch.valueLen())
      };
    }
    return v;
  };
}

export async function loadWasm(root = ROOT) {
  // WASM_RELEASE (from the launch knob QZ_WASM_RELEASE) selects the sealed release
  // directory. Unset = the candidate path every arm has always loaded, byte for byte.
  // It exists so a NEW arm can run a different engine build while the arms already in
  // flight keep loading theirs: the candidate path is read at every shard start, so
  // restaging it under live arms would change their engine mid-run.
  const rel = process.env.WASM_RELEASE || `${root}/rust/target/wasm-candidate/release`;
  const wasmPath = `${rel}/normal-duel-wasm_bg.wasm`;
  const wasm = await import(`${rel}/normal-duel-wasm.mjs`);
  const bytes = readFileSync(wasmPath);
  const instance = await wasm.default({ module_or_path: bytes });
  // wasm-bindgen's web target returns the instantiated module; the memory is
  // reachable from its exports.
  const memory = instance.memory ?? wasm.__wasm?.memory ?? wasm.memory;
  if (!memory || !(memory.buffer instanceof ArrayBuffer)) {
    throw new Error('wasm memory not reachable — cannot guard against heap growth');
  }
  // WHICH ENGINE produced these records.
  //
  // The ONLY difference between b1 (v3 search) and b4 (v2 control) is which
  // binary sits at this path, and every arm defaults to the same
  // rust/target/wasm-candidate/release. A b4 launched without
  // selecting the right build, or a restage in the middle of a run, silently turns
  // four arms into one, and no field anywhere says so: rootMode, dirichlet and
  // the exploration recipe are all identical between b1 and b4.
  //
  // The file hash IS the discriminator, and deliberately the only one trusted.
  // Nothing the boundary exports names the search: `normalDuelVersion()` is
  // `env!("CARGO_PKG_VERSION")` -- it reads "0.1.0" from a v2 build and "0.1.0"
  // from a v3 build -- and `PUCT_SEARCH_VERSION` ("puct-az-tree-v3") is a core
  // constant referenced only by that crate's own tests, never crossing into
  // wasm. It is recorded anyway, cheaply, so that a crate bump is visible; it
  // is not what tells b1 from b4. Size and mtime ride along to make a restage
  // legible at a glance -- note that a byte-identical binary staged twice
  // changes mtime and not the hash, which is why the hash is the key.
  const stat = statSync(wasmPath);
  const build = {
    wasmSha256: createHash('sha256').update(bytes).digest('hex').slice(0, 16),
    wasmBytes: stat.size,
    wasmMtime: stat.mtime.toISOString(),
    crateVersion:
      typeof wasm.normalDuelVersion === 'function' ? wasm.normalDuelVersion() : null
  };
  return { wasm, memory, build };
}

/** Run one batch of `games` self-play games. Returns records + timings. */
export async function runBatch({
  wasm, memory, config, options, onnx, onProgress
}) {
  const batch = new wasm.NormalDuelSelfPlayBatch(
    JSON.stringify(config), JSON.stringify(options)
  );
  const views = createViews(memory, batch);
  const layout = JSON.parse(wasm.normalDuelSelfPlayLayout());

  // The wasm side is the authority on how wide a position is. If INPUT_PLANES
  // disagrees with it, every request would be cut at the wrong stride and the
  // server would happily evaluate garbage that still looks like a policy --
  // the exact silent-poisoning failure this worker is written to prevent.
  const featuresPerPosition = batch.featuresLen() / options.games;
  if (featuresPerPosition !== FEATURE_LEN) {
    throw new Error(
      `feature stride mismatch: wasm says ${featuresPerPosition} floats/position, ` +
      `QZ_INPUT_PLANES=${INPUT_PLANES} implies ${FEATURE_LEN}`);
  }

  const scratch = new Float32Array(options.games * POLICY_SIZE);
  const timings = { collectNs: 0n, submitNs: 0n, softmaxNs: 0n, steps: 0, batchSizeSum: 0 };

  for (;;) {
    let t = process.hrtime.bigint();
    const n = batch.collect();
    timings.collectNs += process.hrtime.bigint() - t;
    if (n === 0) break;

    // Re-derive AFTER collect(): that call ran a search and may have grown the
    // heap, which would have detached anything held from before it.
    const { features } = views();
    const { logits, values } = await onnx.run(features, n);

    t = process.hrtime.bigint();
    const { legal } = views();
    for (let slot = 0; slot < n; slot += 1) {
      maskedSoftmaxInto(logits, legal, slot * POLICY_SIZE, scratch, slot * POLICY_SIZE);
    }
    const live = views();
    live.policy.set(scratch.subarray(0, n * POLICY_SIZE));
    for (let slot = 0; slot < n; slot += 1) {
      const raw = values[slot];
      live.value[slot] = raw > 1 ? 1 : (raw < -1 ? -1 : raw);
    }
    timings.softmaxNs += process.hrtime.bigint() - t;

    t = process.hrtime.bigint();
    batch.submit(n);
    timings.submitNs += process.hrtime.bigint() - t;

    timings.steps += 1;
    timings.batchSizeSum += n;
    if (onProgress && timings.steps % 500 === 0) onProgress(timings);
  }

  const count = batch.takeRecords();
  // Capability-checked: an engine predating this accessor throws on the call rather
  // than returning 0, and 0 is a meaningful reading here that must not be faked.
  const RESCORED_PLIES = typeof batch.rescoredPlies === 'function'
    ? batch.rescoredPlies()
    : null;
  const records = new Float32Array(
    memory.buffer, batch.recordsPtr(), batch.recordsLen()
  ).slice();   // copy out: the next wasm call may invalidate this window
  // The repetition windows, when the engine has them. Read AFTER takeRecords and
  // copied out immediately, which is the same rule as everything else here with
  // one difference worth knowing: unlike the record sink this buffer is NOT
  // reserved to its worst case on the Rust side, so takeRecords is precisely the
  // call that may grow the heap under it. That is safe only because there is
  // nothing to read before then -- so never hoist a window view above this line.
  const window = layout.windowFields
    ? new Uint32Array(memory.buffer, batch.recordWindowPtr(), batch.recordWindowLen()).slice()
    : new Uint32Array(0);
  // The per-record meta block: `(gameIndex, ply, turnIsB, actionCode)` int32 per
  // record, `metaFields` wide. Read under the same rule as everything else here --
  // after `takeRecords`, copied out immediately -- and read ONLY when the aux knob
  // is on, so an engine that does not publish one is not touched by a run that does
  // not need it, and the off path makes exactly the boundary calls it always made.
  const meta = AUX_TARGETS && (layout.metaFields ?? 0) > 0
    ? new Int32Array(memory.buffer, batch.recordMetaPtr(), batch.recordMetaLen()).slice()
    : new Int32Array(0);
  const outcomes = Array.from(batch.outcomes());
  const plies = Array.from(batch.pliesPlayed());
  return { count, records, window, meta, layout, outcomes, plies, timings,
           rescoredPlies: RESCORED_PLIES };
}

/**
 * Emit the same shard format `cluster-selfplay.mjs` writes today.
 *
 * Rust already hands us `records` as a flat float32 array in exactly the
 * on-disk order -- features | policyTarget | legalMask | z -- so the write is a
 * header plus one memcpy of that buffer. The JSON path this replaced converted
 * every float to decimal text for the trainer to convert straight back, at 73.4s
 * per training iteration across the replay window.
 */
/**
 * Apply the uniform-over-legal floor in place, per record.
 *
 * Done here rather than in Rust because this is the single choke point every
 * record passes through on its way to disk, and the layout is already known --
 * the alternative is a wasm rebuild to change a training hyperparameter.
 * The legal mask travels in the record, so no re-derivation is needed.
 */
function smoothRecords(records, count, layout) {
  if (!(TARGET_SMOOTH > 0)) return;
  // The engine's own stride, not the four-field sum: a v2 record is three floats
  // wider, and smoothing at the v1 stride would rewrite the wrong 209 floats of
  // every record after the first.
  const stride = layout.recordFloats;
  const keep = 1 - TARGET_SMOOTH;
  for (let r = 0; r < count; r += 1) {
    const base = r * stride;
    const tgt = base + layout.features;
    const mask = tgt + layout.policy;
    let legal = 0;
    for (let i = 0; i < layout.policy; i += 1) if (records[mask + i] > 0) legal += 1;
    if (legal < 2) continue;
    const share = TARGET_SMOOTH / legal;
    for (let i = 0; i < layout.policy; i += 1) {
      records[tgt + i] = records[mask + i] > 0
        ? records[tgt + i] * keep + share
        : records[tgt + i] * keep;
    }
  }
}

// ===== Auxiliary targets (B1) =========================================================
//
// The three targets are `final distance-MARGIN`, `final 128-slot WALL MAP` and
// `PLIES-TO-END`. Two of them are properties of a game's TERMINAL position, and
// the terminal position is the one position a shard does not contain: a record is
// snapshotted BEFORE its move, so a game's last record sits at ply T-1 and the
// move that ended the game is applied after it.
//
// How this gets the terminal position without a new boundary: REPLAY. The engine
// publishes a per-record meta block -- `(gameIndex, ply, turnIsB, actionCode)`,
// four int32 behind `recordMetaPtr()`, advertised as `metaFields` in the layout --
// so the driver already holds every action of every game, and it already holds the
// forced openings because it chose them. Feeding those through the wasm module's
// own JSON boundary (`normalDuelInitialState` / `normalDuelApplyAction`) walks each
// game to its real terminal state, in the SAME BINARY that generated the records.
//
// Deliberately not the engine's JS tree. `reanalyse.mjs` needs `js/` on its staging
// root; a self-play worker is not guaranteed to have one, and a target derivation that
// works on the reanalyse stage and silently cannot run on the generation stage is
// a leg that produces a corpus with no sidecar. The wasm module is already loaded
// by definition -- it is what produced the records.
//
// Measured: 0.56 ms per record, ~0.9 s for a 32-game shard, against a shard whose
// search costs minutes.

/**
 * Refuse at startup if the staged engine cannot support the aux derivation.
 *
 * Separate from `computeAuxTargets`'s own checks, which repeat two of these: this
 * one is about the engine BINARY and runs before a single game is played, and the
 * duplication is deliberate -- the derivation must not depend on having been
 * called from `main`.
 */
export function assertAuxCapable(layout) {
  const metaFields = layout.metaFields ?? 0;
  if (metaFields !== 4) {
    throw new Error(
      `QZ_AUX_TARGETS=1 requires an engine publishing a 4-field record meta block; the ` +
      `staged engine reports metaFields=${metaFields}. The aux targets are derived by ` +
      'replaying each game from the per-record action codes it carries — there is no ' +
      'fallback that does not guess. Restage the engine or run the control arm.');
  }
  const cells = 81;
  if (layout.features !== 10 * cells) {
    throw new Error(
      `QZ_AUX_TARGETS=1 requires the 10-plane encoding (${10 * cells} features); the staged ` +
      `engine emits ${layout.features}. The runtime margin audit reads the two ` +
      'path-distance planes, and an 8-plane record has none.');
  }
}

/**
 * An action code back to the action the JSON boundary takes.
 *
 * Pure index arithmetic over the board shape -- the same action-code layout this
 * file already assumes when `maskedSoftmaxInto` masks by code and `POLICY_SIZE` is
 * 209 -- and it is a WIRE FORMAT here, not a rule: nothing about legality,
 * geometry or adjudication is decided in these six lines, and the engine re-checks
 * the action it is handed. `aux-targets.test.mjs` pins all 209 codes against the
 * engine's own `decodeAction`, which is the check that would catch an H/V swap.
 */
export function decodeActionCode(config, code) {
  const cells = config.rows * config.columns;
  if (code < cells) {
    return { kind: 'pawn', to: { r: Math.floor(code / config.columns), c: code % config.columns } };
  }
  const anchors = (config.rows - 1) * (config.columns - 1);
  const offset = code - cells;
  const orientation = offset < anchors ? 'H' : 'V';
  const anchor = offset % anchors;
  return {
    kind: 'wall',
    wall: `${orientation}-${Math.floor(anchor / (config.columns - 1))}-${anchor % (config.columns - 1)}`
  };
}

/** A wall text back to its slot in the 128-slot map: slot i = policy code cells + i. */
export function wallSlot(config, wallText) {
  const match = /^([HV])-(\d+)-(\d+)$/.exec(wallText);
  if (!match) throw new Error(`aux: cannot place wall ${JSON.stringify(wallText)} in the wall map`);
  const anchors = (config.rows - 1) * (config.columns - 1);
  const slot = (match[1] === 'V' ? anchors : 0)
    + Number(match[2]) * (config.columns - 1) + Number(match[3]);
  if (slot < 0 || slot >= 2 * anchors) throw new Error(`aux: wall ${wallText} is outside the anchor grid`);
  return slot;
}

/**
 * Wall-aware step distance from `from` to `goalRow`, or null when sealed off.
 *
 * This is the one piece of board geometry the file computes for itself -- a wall
 * `H-r-c` cuts the two vertical edges below row r at columns c and c+1, a `V-r-c`
 * cuts the two horizontal edges right of column c at rows r and r+1 -- and it is
 * not left on trust. `computeAuxTargets` AUDITS it against the engine at runtime,
 * on every game whose last move was a pawn move: the record's own path-distance
 * planes are the engine's BFS over the very same walls, so reading them at the
 * terminal pawn cells is a second, independent computation of the number this
 * returns. A disagreement throws. The test pins it a third way, against
 * `edgeBlocked` over engine-generated positions.
 */
export function goalDistance(config, walls, from, goalRow) {
  const { rows, columns } = config;
  const blockedH = new Set();   // edge (r,c)-(r+1,c), keyed r * columns + c
  const blockedV = new Set();   // edge (r,c)-(r,c+1), keyed r * columns + c
  for (const text of walls) {
    const match = /^([HV])-(\d+)-(\d+)$/.exec(text);
    if (!match) throw new Error(`aux: unparseable wall ${JSON.stringify(text)}`);
    const r = Number(match[2]); const c = Number(match[3]);
    if (match[1] === 'H') { blockedH.add(r * columns + c); blockedH.add(r * columns + c + 1); }
    else { blockedV.add(r * columns + c); blockedV.add((r + 1) * columns + c); }
  }
  const seen = new Uint8Array(rows * columns);
  seen[from.r * columns + from.c] = 1;
  let frontier = [from];
  for (let distance = 0; frontier.length > 0; distance += 1) {
    const next = [];
    for (const cur of frontier) {
      if (cur.r === goalRow) return distance;
      const moves = [
        { r: cur.r - 1, c: cur.c, blocked: blockedH.has((cur.r - 1) * columns + cur.c) },
        { r: cur.r + 1, c: cur.c, blocked: blockedH.has(cur.r * columns + cur.c) },
        { r: cur.r, c: cur.c - 1, blocked: blockedV.has(cur.r * columns + cur.c - 1) },
        { r: cur.r, c: cur.c + 1, blocked: blockedV.has(cur.r * columns + cur.c) }
      ];
      for (const to of moves) {
        if (to.r < 0 || to.r >= rows || to.c < 0 || to.c >= columns || to.blocked) continue;
        const key = to.r * columns + to.c;
        if (seen[key]) continue;
        seen[key] = 1; next.push({ r: to.r, c: to.c });
      }
    }
    frontier = next;
  }
  return null;
}

/**
 * THE SIGN GATE: the margin target must live in the frame `z` lives in.
 *
 * `z` is the reference and it is already in the record, so this is a comparison
 * and not an assertion of taste. The value head is MOVER-perspective -- `finish()`
 * stamps +1 when the winner is that ply's mover -- and at the terminal position of
 * a decided game the winner stands on its goal row (distance 0) while the loser
 * does not (distance >= 1). So on every record of every won game, the mover-frame
 * margin and z carry the same sign, necessarily.
 *
 * Getting this backwards is the failure mode this whole function exists for,
 * because it does not look like one: an inverted margin trains the aux head to say
 * the opposite of what the value head says, on the same rows, at full confidence,
 * with no error anywhere and a loss curve that still falls. Drawn and truncated
 * games are silent here on purpose -- z is 0 for both while the margin need not be,
 * and the plan says to keep the real margin.
 *
 * Split out of `computeAuxTargets` so a mutant can be handed a sign-flipped entry
 * and meet the production check rather than a copy of it.
 */
export function assertMarginFrameMatchesZ(entry, records, layout) {
  if (entry.outcome !== 1 && entry.outcome !== -1) return;
  if (entry.finalMarginA === 0) {
    throw new Error(`aux: game ${entry.gameIndex} was decided but its terminal margin is 0`);
  }
  const zColumn = layout.features + 2 * layout.policy;
  for (let i = entry.startRecord; i < entry.startRecord + entry.count; i += 1) {
    const z = records[i * layout.recordFloats + zColumn];
    const margin = auxMarginFor(entry, i);
    if (Math.sign(margin) !== Math.sign(z)) {
      throw new Error(
        `aux: record ${i} of game ${entry.gameIndex} has z=${z} but a mover-frame margin ` +
        `of ${margin} — the margin target is in the opposite frame to the value target`);
    }
  }
}

/**
 * One `.auxtgt` entry per game, or a throw.
 *
 * EVERY consistency check here is fatal. There is no path that repairs a
 * disagreement, drops a game, or writes a partial sidecar: a sidecar that covers
 * 31 of 32 games trains as happily as a correct one and is wrong on every row of
 * the game it lost. `QZ_AUX_TARGETS` off never reaches this function.
 */
export function computeAuxTargets({
  wasm, config, records, count, layout, meta, outcomes, plies, openings
}) {
  const metaFields = layout.metaFields ?? 0;
  if (metaFields !== 4) {
    throw new Error(
      `QZ_AUX_TARGETS is on but the staged engine reports metaFields=${metaFields}. The aux ` +
      'targets are derived by replaying each game from its per-record action codes, which ' +
      'live in the engine\'s record meta block (gameIndex, ply, turnIsB, actionCode). ' +
      'Without it there is no per-game segmentation and no action stream — restage an ' +
      'engine that publishes it rather than writing a sidecar this cannot verify.');
  }
  if (meta.length !== count * 4) {
    throw new Error(`aux: meta holds ${meta.length} ints, expected ${count * 4} for ${count} records`);
  }
  // The engine assigns game g the opening at `g % openings.len()`, so a short list
  // does not fail -- it CYCLES, and every game past the end silently plays an
  // earlier game's opening while this function cross-checks against the wrong one.
  // The worker always passes exactly `games` openings; this is what makes that a
  // requirement rather than a habit.
  if (openings.length !== outcomes.length) {
    throw new Error(
      `aux: ${openings.length} openings for ${outcomes.length} games — the engine cycles a ` +
      'short list, so the opening this checks against would not be the one that was played');
  }
  const cells = config.rows * config.columns;
  const planes = layout.features / cells;
  if (planes !== 10) {
    throw new Error(
      `aux: the engine emits ${planes} feature planes; the runtime margin audit reads the ` +
      'two path-distance planes, which only exist in the 10-plane encoding');
  }
  const stateFields = layout.stateFields ?? 0;
  const plyColumn = layout.features + 2 * layout.policy + 1;   // ply | historyStartPly | windowLen
  const moverDistancePlane = 8 * cells;
  const opponentDistancePlane = 9 * cells;
  const longestPath = cells - 1;
  const configJson = JSON.stringify(config);

  const gameOf = (i) => meta[i * 4];
  const plyOf = (i) => meta[i * 4 + 1];
  const turnIsB = (i) => meta[i * 4 + 2];
  const actionOf = (i) => meta[i * 4 + 3];

  // --- segment from the meta game index, the engine's own statement ---------------
  const starts = new Array(outcomes.length).fill(-1);
  const counts = new Array(outcomes.length).fill(0);
  for (let i = 0; i < count; i += 1) {
    const g = gameOf(i);
    if (!Number.isInteger(g) || g < 0 || g >= outcomes.length) {
      throw new Error(`aux: record ${i} claims game ${g}, outside 0..${outcomes.length - 1}`);
    }
    if (i > 0 && g < gameOf(i - 1)) {
      throw new Error(
        `aux: record ${i} belongs to game ${g} but record ${i - 1} belongs to ${gameOf(i - 1)} — ` +
        'the record buffer is not game-contiguous, which every derivation here assumes');
    }
    if (starts[g] === -1) starts[g] = i;
    counts[g] += 1;
  }

  const entries = [];
  let covered = 0;
  let audited = 0;
  for (let g = 0; g < outcomes.length; g += 1) {
    const start = starts[g];
    const n = counts[g];
    if (start === -1 || n < 1) throw new Error(`aux: game ${g} contributed no records`);
    if (start !== covered) {
      throw new Error(
        `aux: game ${g} starts at record ${start}, games 0..${g - 1} cover ${covered} — ` +
        'the segments do not tile the record buffer');
    }
    covered += n;

    // THE INDEPENDENT SEGMENTATION, from `pliesPlayed()` and the openings this driver
    // chose. It must agree with the meta block record for record. A row-count check
    // alone does NOT establish this: a constant offset equal to the mean opening
    // length reproduces the shard's total exactly while starting every game in the
    // wrong place (measured — see distributed/shard-order-probe.mjs), and the sidecar it
    // produced would hand most records a neighbouring game's terminal position.
    const openingLength = openings[g].length;
    const derived = plies[g] - openingLength;
    if (derived !== n) {
      throw new Error(
        `aux: game ${g} contributed ${n} records but pliesPlayed=${plies[g]} minus its ` +
        `${openingLength}-ply opening implies ${derived} — the two segmentations disagree`);
    }
    const firstPly = plyOf(start);
    if (firstPly !== openingLength) {
      throw new Error(
        `aux: game ${g}'s first record is at ply ${firstPly}, its opening is ${openingLength} plies`);
    }
    const firstMoverIsB = turnIsB(start);
    for (let i = start; i < start + n; i += 1) {
      if (gameOf(i) !== g) throw new Error(`aux: record ${i} is game ${gameOf(i)}, expected ${g}`);
      if (plyOf(i) !== firstPly + (i - start)) {
        throw new Error(
          `aux: record ${i} of game ${g} is at ply ${plyOf(i)}, expected ${firstPly + (i - start)} — ` +
          'a game\'s recorded plies are consecutive with no gaps');
      }
      // Alternation rather than absolute parity: parity is only "A on even plies"
      // because `firstPlayer` is A, and reading the config's word for it here would
      // make this check restate the assumption it exists to test.
      const expectMoverIsB = (firstMoverIsB + (i - start)) % 2;
      if (turnIsB(i) !== expectMoverIsB) {
        throw new Error(`aux: record ${i} of game ${g} has turnIsB=${turnIsB(i)}, expected ${expectMoverIsB}`);
      }
      // The v2 shard states the ply a SECOND time, inside the record. Two independent
      // statements of the segmentation, cross-checked, is the whole reason a v2 engine
      // makes this safe to run unattended.
      if (stateFields > 0 && records[i * layout.recordFloats + plyColumn] !== plyOf(i)) {
        throw new Error(
          `aux: record ${i}'s in-record ply column is ` +
          `${records[i * layout.recordFloats + plyColumn]}, the meta block says ${plyOf(i)}`);
      }
    }

    // --- replay to the terminal position -------------------------------------------
    let stateJson = wasm.normalDuelInitialState(configJson);
    for (const code of openings[g]) {
      stateJson = wasm.normalDuelApplyAction(configJson, stateJson, JSON.stringify(decodeActionCode(config, code)));
    }
    let finalAction = null;
    for (let i = start; i < start + n; i += 1) {
      finalAction = decodeActionCode(config, actionOf(i));
      stateJson = wasm.normalDuelApplyAction(configJson, stateJson, JSON.stringify(finalAction));
    }
    const final = JSON.parse(stateJson);
    const kind = final.outcome.kind === 'win' ? (final.outcome.winner === 'A' ? 1 : -1)
      : final.outcome.kind === 'draw' ? 0 : 2;
    if (final.ply !== plies[g]) {
      throw new Error(`aux: game ${g} replayed to ply ${final.ply}, the engine played ${plies[g]}`);
    }
    if (kind !== outcomes[g]) {
      throw new Error(`aux: game ${g} replayed to outcome ${kind}, the engine reported ${outcomes[g]}`);
    }

    // --- the targets ----------------------------------------------------------------
    const walls = final.position.walls;
    const distanceOf = (player) =>
      goalDistance(config, walls, final.position.pawns[player], config.goalRows[player]);
    const distanceA = distanceOf('A');
    const distanceB = distanceOf('B');
    if (distanceA === null || distanceB === null) {
      throw new Error(`aux: game ${g}'s terminal position seals a pawn off from its goal row`);
    }
    const finalMarginA = distanceB - distanceA;

    // THE RUNTIME AUDIT of `goalDistance`. When the last move was a pawn move the wall
    // set is unchanged from the last record, so that record's path-distance planes --
    // the ENGINE's own BFS over these exact walls, for every cell -- can be read at the
    // terminal pawn squares and must give the same two numbers. A wall placement
    // changes the field and is skipped; it cannot end a game by goal or by repetition,
    // so it only appears on ply-capped tails.
    if (finalAction.kind === 'pawn') {
      const last = start + n - 1;
      const base = last * layout.recordFloats;
      const moverIsB = turnIsB(last) === 1;
      const moverPlayer = moverIsB ? 'B' : 'A';
      const opponentPlayer = moverIsB ? 'A' : 'B';
      const cellOf = (p) => final.position.pawns[p].r * config.columns + final.position.pawns[p].c;
      const engineMover = Math.round(records[base + moverDistancePlane + cellOf(moverPlayer)] * longestPath);
      const engineOpponent = Math.round(records[base + opponentDistancePlane + cellOf(opponentPlayer)] * longestPath);
      const ours = { [moverPlayer]: moverPlayer === 'A' ? distanceA : distanceB,
        [opponentPlayer]: opponentPlayer === 'A' ? distanceA : distanceB };
      if (ours[moverPlayer] !== engineMover || ours[opponentPlayer] !== engineOpponent) {
        throw new Error(
          `aux: game ${g}'s terminal distances (${moverPlayer}=${ours[moverPlayer]}, ` +
          `${opponentPlayer}=${ours[opponentPlayer]}) disagree with the engine's own ` +
          `path-distance planes (${engineMover}, ${engineOpponent}) on the last record`);
      }
      audited += 1;
    }

    const wallMap = new Uint32Array(AUX_WALL_MAP_WORDS);
    for (const text of walls) {
      const slot = wallSlot(config, text);
      wallMap[slot >>> 5] |= (1 << (slot & 31)) >>> 0;
    }

    const entry = {
      gameIndex: g, startRecord: start, count: n, finalPly: plies[g],
      outcome: outcomes[g], finalMarginA, firstMoverIsB, wallMap
    };

    assertMarginFrameMatchesZ(entry, records, layout);
    entries.push(entry);
  }
  if (covered !== count) {
    throw new Error(`aux: game segments cover ${covered} records, the shard has ${count}`);
  }
  return { entries, audited };
}

export function writeShardFile(path, records, count, layout, window = null, aux = null) {
  // THE VERSION DISPATCH, and it lives HERE rather than at the call site because
  // this is the choke point every record passes through on its way to disk.
  //
  // Nothing new is sent INTO the engine to ask for v2 records. Against the build
  // the #16 postmortem describes, an unknown option key is a refusal that kills
  // every shard at construction; against the public engine's main it is silently
  // ignored, which is worse. Either way the answer is the same: the engine emits
  // the widest record it knows and reports it in the layout, and this writes
  // whatever shape it is handed.
  //
  // An engine without `stateFields` is a v1 engine and produces a v1 shard,
  // unchanged in every byte -- which is CORRECT and is also exactly how a
  // generation leg quietly produces the corpus this whole pivot exists to
  // prevent. `assertRecordVersion` is what stops that, and it runs before the
  // first game rather than here, after a shard's worth of work.
  const stateLen = layout.stateFields ?? 0;
  const expected = layout.features + 2 * layout.policy + 1 + stateLen;
  if (layout.recordFloats !== expected) {
    throw new Error(
      `unexpected record layout: recordFloats=${layout.recordFloats}, ` +
      `features=${layout.features}, policy=${layout.policy}, stateFields=${stateLen} ` +
      '— binary shard writer assumes features|policyTarget|legalMask|z' +
      '[|ply|historyStartPly|windowLen]');
  }
  if (stateLen !== 0 && stateLen !== SHARD_STATE_FIELDS) {
    throw new Error(
      `engine reports ${stateLen} state fields, this writer knows ${SHARD_STATE_FIELDS} ` +
      '(ply | historyStartPly | windowLen) — refusing rather than writing a shard ' +
      'whose header describes a shape the reader will not find');
  }
  smoothRecords(records, count, layout);
  let bytes = writeShard(path, records, count, {
    featureLen: layout.features, policyLen: layout.policy, maskLen: layout.policy,
    zLen: 1, stateLen
  });
  if (stateLen > 0) {
    // The window is variable-length, so it cannot ride in a fixed record. The
    // shard carries the LENGTHS (the `windowLen` column) and the sidecar carries
    // the entries; the two are written from the same buffers here, and every
    // reader cross-checks them, so a shard and a sidecar cannot disagree without
    // someone noticing.
    const lens = new Array(count);
    for (let i = 0; i < count; i += 1) {
      lens[i] = records[i * layout.recordFloats + layout.features + 2 * layout.policy + 3];
    }
    bytes += writeRepWindow(repWindowPath(path), lens, window);
  }
  // The aux sidecar is written LAST and is the only thing `QZ_AUX_TARGETS` adds.
  // `aux === null` is the off path and reaches no new code at all -- not a write
  // guarded by a flag inside the writer, but an argument that is not there. The
  // shard and the .repwin above are byte-for-byte what they were before this
  // knob existed, which is the property `aux-targets.test.mjs` pins by writing a
  // shard both ways from the same seed and comparing the files.
  if (aux !== null) {
    bytes += writeAuxTargets(auxTargetsPath(path), count, aux.entries);
  }
  return bytes;
}

async function main() {
  if (!WEIGHTS) throw new Error('WEIGHTS_DIR is required: this path has no bootstrap mode');
  const book = JSON.parse(readFileSync(BOOK_FILE, 'utf8'));
  const config = book.config;

  // Game g of this shard uses the same opening and the same seed as game g of
  // the JS shard worker, so the two paths are comparable run for run.
  const BOOK_ROT = bookRotation(book.openings.length);
  const openings = [];
  for (let g = 0; g < GAMES; g += 1) {
    openings.push(book.openings[(BOOK_ROT + INDEX * GAMES + g) % book.openings.length].actionCodes);
  }
  const options = {
    games: GAMES,
    simulations: SIMS_THIS,
    maxConsidered: CONSIDERED,
    cPuct: C_PUCT,
    exploration: EXPLORATION,
    epsilon: EPSILON,
    temperature: TEMPERATURE,
    temperatureMoves: T_MOVES,
    plyCap: PLY_CAP,
    seedBase: (SEED_BASE + INDEX * GAMES) >>> 0,
    ...designOptions(),
    openings
  };

  const started = Date.now();
  const { wasm, memory, build } = await loadWasm();

  // BEFORE the evaluator is reached and before a single game is played. The
  // layout is a free function on the boundary, so this costs one call.
  assertRecordVersion(JSON.parse(wasm.normalDuelSelfPlayLayout()));

  // The aux knob's own staging gate, and it runs HERE for `assertRecordVersion`'s
  // reason: a shard's worth of search is minutes of GPU, and "the staged engine
  // stopped publishing the meta block" must be a refusal at second zero rather than
  // an exception after the games are played. A future engine that drops
  // `metaFields` would otherwise take this arm's derivation with it silently.
  if (AUX_TARGETS) {
    assertAuxCapable(JSON.parse(wasm.normalDuelSelfPlayLayout()));
  }

  // The switch. Both branches expose the same `{ run(features, n), stats,
  // close() }` surface, so `runBatch` is identical either way -- which is what
  // makes the local path a real parity reference and not a rotting fallback.
  //
  // Remote is not a "try it and fall back" path. If QZ_INFERENCE_URL is set
  // and the server is unreachable, this worker dies here rather than silently
  // reverting to a CPU ONNX session that would take hours, or worse, to zeros.
  let onnx;
  if (INFERENCE_URL) {
    const { createRemoteInference } = await import('./inference-client.mjs');
    onnx = createRemoteInference({ url: INFERENCE_URL, featureLen: FEATURE_LEN });
    const health = await onnx.health();   // throws if the server is not ready
    console.error(`[shard ${INDEX}] remote inference ${INFERENCE_URL} ` +
                  `model=${health.model_version}`);
  } else {
    onnx = await createBatchedOnnx({
      modelPath: `${WEIGHTS}/model.onnx`, maxBatch: GAMES
    });
  }

  const { count, records, window, meta, layout, outcomes, plies, timings,
          rescoredPlies } = await runBatch({ wasm, memory, config, options, onnx });

  // The record shape is checked inside `writeShardFile`, which is the choke point
  // every record passes through. What is left here is the one thing that is
  // about THIS file rather than about the format: `maskedSoftmaxInto` iterates
  // the module constant, so a policy width that disagrees would mask at the
  // wrong stride long before anything reached a shard.
  const stateFields = layout.stateFields ?? 0;
  if (stateFields > 0 && window.length === 0 && count > 0) {
    throw new Error(
      'engine reports carried state but handed over an empty repetition window — ' +
      'every record has at least its own position in its window, so this is a ' +
      'detached view or a boundary mismatch, not an empty corpus');
  }
  if (layout.policy !== POLICY_SIZE) {
    throw new Error(`wasm policy width ${layout.policy}, expected ${POLICY_SIZE}`);
  }
  // Computed BEFORE the shard is written, so a shard and its aux sidecar cannot
  // reach the disk half-agreeing: every cross-check in `computeAuxTargets` throws,
  // and throwing here means no shard either. A run that cannot derive its targets
  // must produce no corpus rather than an unlabelled one.
  const aux = AUX_TARGETS
    ? computeAuxTargets({
      wasm, config, records, count, layout, meta, outcomes, plies, openings
    })
    : null;

  let shardBytes = 0;
  if (WRITE_SHARD) {
    mkdirSync(OUT_DIR, { recursive: true });
    // writeShard renames from .tmp: no reader sees a partial shard.
    shardBytes = writeShardFile(
      `${OUT_DIR}/shard-${String(INDEX).padStart(4, '0')}${SHARD_EXT}`,
      records, count, layout, window, aux);
  }

  // Mean target entropy, the same guard `cluster-selfplay.mjs` emits: a
  // one-hot target has entropy 0, which is how the discarded-visit-counts bug
  // was caught. A PUCT shard must show entropy > 0.
  let entropySum = 0;
  const { features: F, policy: P, recordFloats: R } = layout;
  const zCounts = { '-1': 0, 0: 0, 1: 0 };
  for (let i = 0; i < count; i += 1) {
    const base = i * R;
    for (let c = 0; c < P; c += 1) {
      const p = records[base + F + c];
      if (p > 0) entropySum -= p * Math.log(p);
    }
    zCounts[String(records[base + F + 2 * P])] += 1;
  }

  const seconds = (Date.now() - started) / 1000;
  const sims = count * SIMS_THIS;
  console.log(JSON.stringify({
    shard: INDEX, mode: `rust-puct-batched(sims=${SIMS_THIS}, onnx, games=${GAMES})`,
    // Stamped, not inferred: with playout-cap randomisation on, two shards of the same
    // run carry different search depths, and "which shards were deep" is not
    // recoverable from the records afterwards.
    simsThis: SIMS_THIS, simsDeep: DEEP,
    // PROOF THE LEVER FIRED, not that it was requested. A staged engine WITHOUT
    // rescoreSolved ignores the key in silence -- the public main's DTO has no
    // deny_unknown_fields -- so a shard can ask to rescore, run the old path, and stamp
    // a runlog claiming otherwise. That is the shape of this campaign's two most
    // expensive failures. Zero here on an arm that asked is the whole tell.
    // `null` when the staged engine is too old to answer, which is not the same as 0.
    rescoreSolved: RESCORE_SOLVED, rescoredPlies,
    bookFile: BOOK_FILE, bookSize: book.openings.length, bookRotation: BOOK_ROT,
    // Which root algorithm produced these records. Without it a b3 (AZ-classic)
    // shard is indistinguishable from a b1 (Gumbel) shard in the runlog, and a
    // mixed training window is detectable only by eyeballing target support --
    // 0.39 for classic against 0.995 for Gumbel. The arm comparison hangs on
    // this identity, so it is stamped rather than inferred.
    //
    // Deliberately NOT deferred to PUCT_SEARCH_VERSION: that constant is never
    // emitted anywhere -- not at the wasm boundary, not in the shard file, not
    // here -- so bumping it stamps nothing, and it names record-format
    // semantics, which b1 and b3 share.
    rootMode: ROOT_MODE,
    dirichlet: DIRICHLET_EPS > 0
      ? `dir(eps=${DIRICHLET_EPS}, alpha=${DIRICHLET_ALPHA})` : 'off',
    // Which engine BINARY ran the search. rootMode above names the algorithm,
    // which b1 (v3) and b4 (v2 control) share -- their entire difference is
    // which WASM build is loaded, and every arm defaults to the same path.
    // See loadWasm() for why the hash rather than a version string. Flat, so the
    // orchestrator can grep one key out of the worker log for the runlog rather
    // than walking JSON in awk.
    engineBuild: build.wasmSha256,
    engineWasmBytes: build.wasmBytes,
    engineWasmMtime: build.wasmMtime,
    engineCrateVersion: build.crateVersion,
    // The recipe actually used, so a shard's exploration is readable off the
    // runlog rather than inferred from what the orchestrator meant to set.
    exploration: EXPLORATION === 'uniformEpsilon'
      ? `uniformEpsilon(eps=${EPSILON})`
      : `visitTemperature(T=${TEMPERATURE}, moves=${T_MOVES})`,
    // The record schema this shard was written at, read off the ENGINE rather
    // than hardcoded -- it was hardcoded `bin/v1` while the writer had already
    // been switched, which is the class of stamp that lies. Self-play Jobs are
    // deleted, so the runlog is the only place a later window's schema can be
    // read from.
    games: GAMES, positions: count,
    shardFormat: `bin/v${stateFields > 0 ? 2 : 1}`, shardBytes,
    // Stamped from the ARTEFACT, not from the knob: `auxGames` is how many entries
    // the sidecar actually holds and `auxAudited` how many of them had their
    // terminal distances checked against the engine's own path-distance planes.
    // "The launch line said aux=1" is what the runlog would say if this read the
    // env, and that is the sentence a leg with a silently empty sidecar would also
    // print. Self-play Jobs are deleted, so this is the only surviving record.
    auxTargets: AUX_TARGETS,
    auxGames: aux ? aux.entries.length : 0,
    auxAudited: aux ? aux.audited : 0,
    // Recorded plies per game, the basis `cluster-selfplay.mjs` reports on
    // (its `plyTotal` counts loop iterations, so its meanPlies is exactly
    // positions/games). `pliesPlayed()` is the ABSOLUTE ply and includes the
    // forced opening, so reporting it here made the two workers disagree by
    // the opening's length on runs whose records were identical.
    meanPlies: +(count / GAMES).toFixed(1),
    // `ongoing` is a game the ply cap truncated, which is what the incumbent
    // worker calls it; folding it into `draws` hid ply-cap truncation.
    outcomes: { aWins: outcomes.filter((o) => o === 1).length,
                bWins: outcomes.filter((o) => o === -1).length,
                draws: outcomes.filter((o) => o === 0).length,
                ongoing: outcomes.filter((o) => o === 2).length },
    zCounts,
    meanTargetEntropy: +(count ? entropySum / count : 0).toFixed(4),
    seconds: +seconds.toFixed(1),
    gamesPerSecond: +(GAMES / seconds).toFixed(3),
    simsPerSecond: +(sims / seconds).toFixed(1),
    evaluator: INFERENCE_URL ? `gpu-server(${INFERENCE_URL})` : 'local-onnx',
    // Non-zero retries mean the server wobbled. The shard is still valid --
    // every retry returned real logits or threw -- but it is worth seeing.
    inferenceRetries: onnx.stats.retries ?? 0,
    modelVersions: onnx.stats.modelVersions ? [...onnx.stats.modelVersions] : undefined,
    onnxCalls: onnx.stats.calls,
    meanOnnxBatch: +(timings.batchSizeSum / Math.max(1, timings.steps)).toFixed(1),
    onnxSeconds: +(Number(onnx.stats.runNs) / 1e9).toFixed(2),
    rustSearchSeconds: +(Number(timings.collectNs + timings.submitNs) / 1e9).toFixed(2),
    softmaxSeconds: +(Number(timings.softmaxNs) / 1e9).toFixed(2)
  }));
  onnx.close();
}

// Resolve argv[1] through realpath before comparing: Node reports
// `import.meta.url` for the entry point with symlinks already resolved, so the
// naive `file://${process.argv[1]}` form silently never matches when the worker
// is invoked through a symlinked staging root — the process then exits 0 having
// done nothing at all.
//
// Guarded, because argv[1] is not always a path. This module is imported for its
// knobs and its wasm loader (reanalyse.mjs does), and under `node -e` argv[1] is
// whatever the caller passed — an unguarded realpathSync then throws ENOENT out
// of a file that was only being read for its exports.
function runningAsEntryPoint() {
  try {
    return import.meta.url === pathToFileURL(realpathSync(process.argv[1])).href;
  } catch { return false; }
}

if (runningAsEntryPoint()) await main();
