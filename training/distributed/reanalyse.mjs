#!/usr/bin/env node
/**
 * Reanalyse: re-search the positions already in the training window and write
 * fresh policy targets for them.
 *
 * WHY THIS EXISTS. The distillation students lost to their own parent because
 * the corpus was 0.7% of a production window and the recipe walked it 107
 * times. Reanalyse (MuZero, Schrittwieser 2021) structurally cannot repeat
 * that: the corpus IS the window the recipe was calibrated for, and nothing is
 * generated -- only the labels change. REANALYSE-PLAN.md has the argument;
 * R1-EXECUTION-PLAN.md has the decisions this file implements.
 *
 * WHAT ONE RECORD COSTS, in order:
 *
 *   read       the shard reader validates the header and the file length
 *   invert     `positionFromFeatures` -> a board, from the planes alone
 *   AUDIT      `verifyRecord` re-encodes it and compares bit for bit, features
 *              AND legal mask. ANY failure aborts the whole run (G-AUDIT).
 *              Never skipped, never counted-and-continued: an inversion failure
 *              on production data would be the most valuable thing this pass
 *              could find, and averaging it away would hide it.
 *   search     the production wasm at `--sims`, evaluated by the checkpoint
 *   write      pi' over the source record's own bytes; z and features and mask
 *              are the SOURCE bytes, untouched (D8)
 *
 * WHAT IS COPIED RATHER THAN REBUILT. The output record starts as a byte copy
 * of the input record and only the policy block is overwritten. So "z is
 * byte-identical" is a structural property of the writer rather than a promise
 * the writer makes and a test hopes to catch -- the same for the features and
 * the legal mask, which `verifyRecord` has just proved the engine reproduces.
 *
 * THE REPETITION RULE (D1, and see `repetitionRule` below). The features carry
 * no ply and no repetition window, so `synthesizeState` invents both. E1 probed
 * what the engine will accept and the answer decided the branch; the constant
 * `REPETITION_RULE` records which one shipped, and the manifest carries it.
 *
 * WHAT THIS DOES NOT DO. It does not decide anything. G-REVISIT surfaces a
 * number and prints a warning above the pre-authorised threshold; the pivot is
 * the operator's, per the plan. G-AUDIT and G-LEGAL abort, because both mean
 * the data or the writer is wrong and continuing would produce a corpus that
 * looks fine.
 *
 *   node distributed/reanalyse.mjs --run h2 \
 *     --checkpoint runs/h2/weights/iter-060 \
 *     --sims 512 --out runs/h2-reanalyse-512 --limit-shards 1
 */

import { repoRoot, trainingDir } from '../paths.mjs';
import { createHash } from 'node:crypto';
import {
  closeSync, copyFileSync, existsSync, mkdirSync, openSync, readFileSync, readSync,
  readdirSync, realpathSync, renameSync, statSync, writeFileSync
} from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { pathToFileURL } from 'node:url';

import {
  POLICY_SIZE, knobEnum, knobNumber, loadWasm, maskedSoftmaxInto
} from './batched-selfplay.mjs';
import {
  readShardHeader, readRepWindow, repWindowPath, stateColumns, writeShard,
  SHARD_HEADER_BYTES, SHARD_VERSION, SHARD_VERSION_STATE
} from './shard-format.mjs';

const ROOT = process.env.QZ_DATA_ROOT || trainingDir;
// Bind the relabeling code and dependency digests to this repository.
const ENGINE_ROOT = repoRoot;

/**
 * An alternative source for the engine binary and the evaluator, as a module
 * path exporting `createBackend({ config, engine, slots }) -> { wasm, memory,
 * evaluate, label }`.
 *
 * Absent -- the production case -- means the staged wasm and the ONNX or
 * GPU-server evaluator below. The check suite points it at a fake engine binary
 * so the pipeline can be driven on a laptop with no wasm, no GPU and no
 * cluster. Note what it does NOT replace: `createWasmSearcher` runs either way,
 * so the lock-step loop, the revisit counter, the masked softmax and the
 * dead-net refusal are the shipping code in both cases.
 *
 * It is a KNOB and not a `--test` flag on purpose: whatever it is set to lands
 * in the manifest as `searchBackend`, so a corpus produced against a fake engine
 * says so in its own record instead of looking exactly like a real one.
 */
const SEARCH_BACKEND = process.env.QZ_REANALYSE_SEARCH_MODULE || '';

/**
 * Where pi' comes from.
 *
 * `improved` is the completed-Q Gumbel improved policy -- what production
 * self-play records as `policyTarget` (`PuctResult::improved_policy`, and its
 * doc comment says so). `visit-counts` is the pre-v2 target and is NOT the same
 * distribution: under sequential halving the counts are the schedule, so both
 * finalists take the same visits however the search decided between them, and
 * every legal action outside the considered set takes zero.
 *
 * Default `improved`, and an engine that cannot supply it is fatal rather than
 * quietly downgraded -- see `assertImprovedPolicyAvailable`. The other value
 * exists so the plumbing can be exercised against an engine build predating the
 * accessor; it is recorded in the manifest and warned about at startup, and R1
 * must not run on it.
 */
const POLICY_TARGET = knobEnum('QZ_REANALYSE_POLICY_TARGET', 'improved', ['improved', 'visit-counts']);

const INFERENCE_URL = process.env.QZ_INFERENCE_URL || '';

/** train.py's own tolerances, so G-LEGAL refuses exactly what the trainer would. */
const SUM_TOL = 1e-3;
const PROB_TOL = 1e-6;

/**
 * G-REVISIT's pre-authorised threshold. Above this the runner prints a WARNING
 * and the manifest carries the rate; the pivot decision is not this file's.
 */
const REVISIT_WARN_RATE = 0.02;

class ReanalyseError extends Error {
  constructor(gate, message) {
    super(`${gate}: ${message}`);
    this.name = 'ReanalyseError';
    this.gate = gate;
  }
}

// ----------------------------------------------------------------- the window
/**
 * The training window, by the ORCHESTRATOR'S rule.
 *
 * Reproduced from `build_shard_list` + `list_anchor` in
 * `the historical distributed loop` (inside the quoted `TRAINSH` heredoc, so those are
 * the lines the training Job actually runs). Four things about it are easy to
 * get wrong and all four have been written down rather than inferred:
 *
 *  1. The window is a contiguous RANGE of iteration indices ending at
 *     `iteration`, not "the last N iterations that have data". A missing,
 *     empty or EXCLUDE-marked iteration CONSUMES a slot; the window does not
 *     slide further back to make up for it.
 *  2. Exclusion is the file `<iterDir>/EXCLUDE` existing. It is NOT `ok:false`
 *     and NOT `games:0` in the runlog. The driver writes the marker without a
 *     runlog line when finalize itself failed, and finalize DELETES the marker
 *     on a healthy re-run without rewriting history, so a runlog-derived rule
 *     disagrees with the trainer in both directions.
 *  3. Within an iteration the order is boot/*.bin, boot/*.jsonl, play/*.bin,
 *     play/*.jsonl; iterations run newest-first; the anchor corpus is appended
 *     last. A `.jsonl` whose `.bin` twin exists in the same directory is
 *     skipped -- an iteration retried across the format cutover leaves both,
 *     and listing both trains on the same positions twice.
 *  4. Anchor shards come from `anchor-data/play` only, `.bin` only, and are
 *     part of what training sees -- so they are part of what reanalyse must
 *     relabel -- but they never count toward the iteration tally. They are
 *     reported separately for that reason.
 *
 * NOT REPRODUCED: the shell's fallback to an unfiltered window when the whole
 * window is excluded. That exists so a live loop keeps moving; here it would
 * silently relabel and train on data the loop already judged bad, which is the
 * exact failure REANALYSE-PLAN.md calls out. An empty window is an error.
 */
export function buildShardList({ root, run, iteration, window }) {
  const runDir = path.join(root, 'runs', run);
  const listing = (dir, suffix) => {
    let names;
    try { names = readdirSync(dir); } catch { return []; }
    return names.filter((n) => n.startsWith('shard-') && n.endsWith(suffix)).sort();
  };
  const shards = [];
  const excluded = [];
  const iterationsUsed = [];
  let i = iteration;
  let n = 0;
  while (n < window && i >= 0) {
    const dir = path.join(runDir, `iter-${String(i).padStart(3, '0')}`);
    const isDir = existsSync(dir) && statSync(dir).isDirectory();
    const marker = path.join(dir, 'EXCLUDE');
    const isExcluded = existsSync(marker) && statSync(marker).isFile();
    if (isDir && isExcluded) {
      let note = '';
      try { note = readFileSync(marker, 'utf8').split('\n')[0].trim(); } catch { note = ''; }
      excluded.push({ iteration: i, dir, note });
    } else if (isDir) {
      const before = shards.length;
      for (const sub of ['boot', 'play']) {
        const subDir = path.join(dir, sub);
        const bins = listing(subDir, '.bin');
        for (const f of bins) shards.push(path.join(subDir, f));
        const binStems = new Set(bins.map((f) => f.slice(0, -'.bin'.length)));
        for (const f of listing(subDir, '.jsonl')) {
          if (binStems.has(f.slice(0, -'.jsonl'.length))) continue;
          shards.push(path.join(subDir, f));
        }
      }
      if (shards.length > before) iterationsUsed.push(i);
    }
    i -= 1;
    n += 1;
  }
  const anchorDir = path.join(runDir, 'anchor-data', 'play');
  const anchorShards = listing(anchorDir, '.bin').map((f) => path.join(anchorDir, f));
  return {
    runDir,
    shards: [...shards, ...anchorShards],
    windowShards: shards.length,
    anchorShards: anchorShards.length,
    anchorDir,
    iterationsUsed,
    excluded,
    range: { from: Math.max(0, iteration - window + 1), to: iteration }
  };
}

// ------------------------------------------------------------- repetition (D1)
/**
 * E1's measured answer, and the rule that shipped.
 *
 * THE PROBE, run against `h2/iter-200/play/shard-0000.bin` (1941 records)
 * before any of this was written. `validateState` ties the repetition window to
 * the ply arithmetic in three places, so a root-only window is not a free
 * choice:
 *
 *   sum(counts) === ply - historyStartPly + 1   a 1-entry window forces
 *                                               historyStartPly === ply
 *   (walls.length === 0) !== (historyStartPly === 0)   a wall-free board can
 *                                               NEVER have a fresh window
 *   historyStartPly > 0 requires the rival of the side to move to have spent a
 *                                               wall
 *
 * So root-fresh is reachable exactly when `walls > 0 && spent[rival] > 0` --
 * which is the condition `synthesizeState` itself branches on when it picks a
 * one-ply window. Measured: 1883 of 1941 records (97.0%) come back ALREADY
 * root-fresh, and for the other 58 the engine refused a root-only window at
 * every ply in range (10 wall-free boards, 48 where the rival had spent
 * nothing) -- not at the synthesized ply, at every ply.
 *
 * SO: ROOT-FRESH ships. For the reachable 97% the state handed to the search
 * carries `{root: 1}` and nothing else, so threefold can fire only on a genuine
 * triple repetition inside the search's own continuation -- it can under-fire
 * against the real game, never invent. The assertion below is what keeps that
 * true: if a record is reachable-fresh and `synthesizeState` hands back
 * something else, the run stops rather than searching a fabricated window.
 *
 * THE 3% ARE NOT MADE BLIND, and this is the one place the plan's binary does
 * not survive contact. Driver-blind adjudication was the stated fallback, and
 * it is not implementable from here: the search runs entirely inside the wasm
 * from a JSON state, and no boundary export lets a caller see or veto an
 * in-tree threefold verdict. So the residue keeps its synthesized window and is
 * COUNTED -- `fabricatedWindowRoots` in the manifest, and contact with a
 * fabricated entry is counted too, which is the number that actually matters.
 */
export const REPETITION_RULE = 'root-fresh';

const other = (player) => (player === 'A' ? 'B' : 'A');

/**
 * Would the OLD path have got this record's state wrong?
 *
 * The counterfactual the pivot is judged by. `synthesizeState` is still here,
 * still reachable, and now has a truth to be compared against for the first
 * time: rebuild the state the way a v1 pass would have, and ask whether it is
 * the state the game was in. Three ways it can differ, and all three matter to a
 * search:
 *
 *   - the ply is wrong, so the distance to the cap is wrong;
 *   - the ROOT's own repetition count is wrong, so the search starts from a
 *     position it believes has occurred a different number of times -- this is
 *     the 7.9% measured before the pivot, and it is wrong before the search
 *     takes a step;
 *   - the window holds a position the game never reached, so a search that walks
 *     into one finds it already counted.
 *
 * A refusal counts too. `synthesizeState` can fail outright
 * (`state_synthesis_failed`), and a record the old path could not have processed
 * at all is not a record it would have got right.
 *
 * Cost is one synthesis per record -- the same order as the audit, and under 1%
 * of a 512-simulation search -- so it runs on every record rather than a sample.
 * A sampled counterfactual would be a rate with a confidence interval where an
 * exact count is available for nothing.
 */
export function synthesisDisagreement(engine, config, features, truth) {
  if (typeof engine.stateFromFeatures !== 'function') {
    // NOT `return false`. This function's answer is the number the whole leg is
    // justified by, and a missing synthesizer would have made every record
    // "agree" -- printing 0.000%, which reads as "the schema change bought
    // nothing" rather than as "nothing was measured". A justifying number must
    // fail loudly when it cannot be computed. `assertSchemaSupported` checks the
    // same export at startup so this is unreachable in practice.
    throw new ReanalyseError('G-SCHEMA',
      'the staged engine JS does not export stateFromFeatures, so the synthesis ' +
      'counterfactual cannot be computed. That number is what this pass reports ' +
      'the pivot on; refusing rather than reporting a zero nobody measured.');
  }
  let guess;
  try {
    guess = engine.stateFromFeatures(config, features);
  } catch {
    return true;
  }
  if (guess.ply !== truth.ply || guess.historyStartPly !== truth.historyStartPly) return true;
  const trueCounts = new Map(truth.repetitionCounts.map((e) => [e.positionKey, e.count]));
  if ((guess.repetitionCounts.find((e) => e.positionKey === guess.positionKey)?.count ?? 0)
      !== (trueCounts.get(truth.positionKey) ?? 0)) {
    return true;
  }
  for (const entry of guess.repetitionCounts) {
    if (trueCounts.get(entry.positionKey) !== entry.count) return true;
  }
  return guess.repetitionCounts.length !== truth.repetitionCounts.length;
}

/** Is a root-only window reachable for this board, and did we get one? */
export function rootFreshness(config, state) {
  const walls = state.position.walls.length;
  const rival = other(state.position.turn);
  const spentByRival = config.initialStock[rival] - state.position.stock[rival];
  return {
    reachable: walls > 0 && spentByRival > 0,
    fresh: state.repetitionCounts.length === 1 && state.historyStartPly === state.ply
  };
}

// -------------------------------------------------------------- shard plumbing
/**
 * Read a shard as one flat Float32Array.
 *
 * The Buffer is COPIED rather than viewed. `readFileSync` hands back a Buffer
 * that may be a window into Node's shared pool, so its `byteOffset` is
 * arbitrary and often not a multiple of 4 -- `new Float32Array(buf.buffer)`
 * (the shape at `distill-shards.mjs:67`) therefore reads the whole pool from
 * offset zero, which is neither this file nor an error. `distill-verify.mjs`
 * gets it right and this is its handling.
 */
export function readShard(file) {
  const buf = readFileSync(file);
  const header = readShardHeader(buf, buf.length, path.basename(file));
  const floats = new Float32Array(header.recordCount * header.recordFloats);
  Buffer.from(buf.buffer, buf.byteOffset + SHARD_HEADER_BYTES,
    header.recordCount * header.recordFloats * 4)
    .copy(Buffer.from(floats.buffer));
  return { header, floats };
}

/** The same copy-not-view rule, for the root-value sidecar. */
export function readSidecar(file, expectedCount) {
  const buf = readFileSync(file);
  if (buf.length !== expectedCount * 4) {
    throw new ReanalyseError('G-SIDECAR',
      `${file} is ${buf.length} bytes, expected ${expectedCount * 4} ` +
      `(${expectedCount} float32 root values, one per record)`);
  }
  const out = new Float32Array(expectedCount);
  Buffer.from(buf.buffer, buf.byteOffset, expectedCount * 4).copy(Buffer.from(out.buffer));
  return out;
}

/** Atomic like the shard writer: write `${path}.tmp`, then rename over. */
export function writeSidecar(file, values) {
  const tmp = `${file}.tmp`;
  writeFileSync(tmp, Buffer.from(values.buffer, values.byteOffset, values.length * 4));
  renameSync(tmp, file);
}

const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex').slice(0, 16);
const fileHash = (file) => sha256(readFileSync(file));

/**
 * The label-defining parameter set for one output shard, as a hash.
 *
 * EVERY input that changes the bytes written. Resume used to compare existence,
 * record count and sidecar length -- all of which a shard relabelled under
 * completely different parameters also satisfies. Demonstrated in review: a
 * `visit-counts --sims 8` pass followed by a default `--sims 512` rerun into
 * the same `--out` relabelled nothing, left the visit-count bytes in place, and
 * rewrote the manifest to claim `improved` at 512 sims. The corpus then carries
 * one set of targets and advertises another, which is worse than either.
 *
 * The source shard's own hash is in here too, so a re-collected or repaired
 * source is not silently skipped on the strength of a stale output.
 */
export function paramsRecord(params, sourceSha) {
  const canonical = {
    policyTarget: params.policyTarget,
    schema: params.schema ?? 'v1',
    repetitionRule: params.repetitionRule,
    sims: params.sims,
    considered: params.considered,
    cPuct: params.cPuct,
    checkpointManifestSha256: params.checkpointManifestSha256,
    engineBuild: params.engineBuild,
    // Every staged engine-JS file, by content. See `runParams` for why the JS
    // is label-defining and not merely incidental to the run.
    engineJs: params.engineJs ?? null,
    // The weights the network actually ran, however they were reached.
    evaluator: params.evaluator ?? null,
    searchBackend: params.searchBackend,
    sourceSha256: sourceSha
  };
  return { canonical, hash: sha256(Buffer.from(JSON.stringify(canonical))) };
}

/**
 * Is this output shard already complete, AND was it made the way this run makes
 * them?
 *
 * Returns the shard's own record (counters included) when it is, `null` when it
 * is not. The record is the completion marker and is written LAST, so a run
 * killed part way through leaves an output this refuses. A record that is
 * absent, unparseable, or carries a different parameter hash is NOT complete --
 * it is a shard from a different run wearing the right filename.
 *
 * The counters come back with it because the manifest has to describe the whole
 * corpus, not the part this process happened to redo: a tripped G-REVISIT that
 * an idempotent rerun erases is a gate that reports nothing on the second run.
 */
export function outputComplete(outFile, expectedCount, paramsHash) {
  const sidecarFile = `${outFile}.rootvalue.f32`;
  const recordFile = `${outFile}.reanalysed.json`;
  if (!existsSync(outFile) || !existsSync(sidecarFile) || !existsSync(recordFile)) return null;
  try {
    const record = JSON.parse(readFileSync(recordFile, 'utf8'));
    if (record.paramsHash !== paramsHash) return null;
    // The counters are the only surviving record of this shard's G-REVISIT
    // reading, so their arithmetic is checked before they are carried forward.
    // Shared with the merge, which applies the same rules to what a manifest
    // claims about the same shard.
    if (counterProblem(record.counters, expectedCount)) return null;
    const buf = readFileSync(outFile);
    const header = readShardHeader(buf, buf.length, path.basename(outFile));
    if (header.recordCount !== expectedCount) return null;
    if (statSync(sidecarFile).size !== expectedCount * 4) return null;
    return record;
  } catch { return null; }
}

// -------------------------------------------------------------------- the pass
/**
 * Relabel one shard. Returns the counters; throws on any gate.
 *
 * `search(specs)` takes an array of per-record specs and resolves to an array
 * indexed by `spec.index` -- searches finish out of order under lock-step
 * batching, so the searcher keys results by that field rather than by
 * completion order. Everything about how the search is evaluated lives behind
 * that one call, which is what lets the check suite drive this whole function
 * with a fake engine binary and no wasm.
 */
export async function reanalyseShard({
  inFile, outFile, engine, config, sims, considered, cPuct, search, seedFor, record,
  checkEvaluator = null, schema = 'v2'
}) {
  const { header, floats } = readShard(inFile);
  const { featureLen, policyLen, recordFloats, recordCount } = header;
  if (featureLen !== engine.featureLength(config) || policyLen !== engine.policySize(config)) {
    throw new ReanalyseError('G-SHAPE',
      `${inFile}: shard says features=${featureLen} policy=${policyLen}, ` +
      `engine says ${engine.featureLength(config)}/${engine.policySize(config)}`);
  }
  // G-SCHEMA. The whole pivot is that a v2 corpus is searched from the state the
  // game was ACTUALLY in, so quietly falling back to synthesis on one -- or
  // quietly trying to read carried state off a corpus that has none -- is the
  // exact mistake this refusal exists to make impossible. Per shard, not once
  // per run: a window that is half one and half the other is a real thing the
  // cutover can produce, and it must stop here rather than relabel half of
  // itself one way.
  const wantVersion = schema === 'v2' ? SHARD_VERSION_STATE : SHARD_VERSION;
  if (header.version !== wantVersion) {
    throw new ReanalyseError('G-SCHEMA',
      `${inFile} is a v${header.version} shard and this pass is --schema ${schema}. ` +
      (schema === 'v2'
        ? 'A v1 shard carries no ply and no repetition window, so its state can only be '
          + 'SYNTHESIZED -- which the smoke measured re-entering its own root in-horizon on '
          + '7.573% of records against a 2% ceiling. Run --schema v1 --allow-synthesis if '
          + 'that is genuinely what you want.'
        : 'A v2 shard carries the true state, and synthesising one instead would throw it '
          + 'away. Drop --schema v1.'));
  }

  const counters = {
    // Which schema produced these numbers, so the invariants below are checked
    // against the right ones and a merged corpus cannot silently mix the two.
    schema,
    records: recordCount,
    rootFreshRoots: 0,
    fabricatedWindowRoots: 0,
    rootRevisitRoots: 0,
    // v2 only, and the number that validates the pivot: how many of these
    // records the OLD path would have got wrong. See `synthesisDisagreement`.
    synthesisWouldHaveBeenWrong: 0,
    simsUsed: 0
  };

  // The repetition windows, when the schema has them. Read once for the shard
  // rather than per record: the sidecar's own header cross-checks the record
  // count, and reading it here means a mismatched pair fails before a single
  // search is spent.
  let windows = null;
  if (schema === 'v2') {
    const sidecar = repWindowPath(inFile);
    if (!existsSync(sidecar)) {
      throw new ReanalyseError('G-SCHEMA',
        `${inFile} is a v2 shard but ${path.basename(sidecar)} is missing. The record ` +
        'carries the window LENGTHS and the sidecar carries the entries; neither is ' +
        'usable alone, and a v2 shard without its sidecar is an incomplete write.');
    }
    windows = readRepWindow(sidecar, recordCount, path.basename(sidecar));
  }
  const stateCols = schema === 'v2' ? stateColumns(header, path.basename(inFile)) : null;

  // Audit and invert EVERY record before searching any of them. G-AUDIT is
  // meant to stop the run, and a run that stops halfway through a shard has
  // already spent the search budget it was supposed to save.
  const specs = [];
  for (let i = 0; i < recordCount; i += 1) {
    const base = i * recordFloats;
    const features = floats.subarray(base, base + featureLen);
    const mask = floats.subarray(base + featureLen + policyLen, base + featureLen + 2 * policyLen);
    let state;
    let carried = null;
    if (schema === 'v2') {
      carried = {
        ply: floats[base + stateCols.ply],
        historyStartPly: floats[base + stateCols.historyStartPly],
        window: windows[i]
      };
      const claimed = floats[base + stateCols.windowLen];
      if (claimed !== windows[i].length) {
        throw new ReanalyseError('G-SCHEMA',
          `${inFile} record ${i}: the record claims a ${claimed}-entry repetition window ` +
          `and the sidecar holds ${windows[i].length}. The shard and its sidecar were not ` +
          'written together.');
      }
    }
    try {
      // Same audit either way -- the features are re-encoded from the state and
      // compared bit for bit, and so is the legal mask. What changes is WHOSE
      // claim it checks. Against a synthesized state it says the reconstruction
      // found the right position; against a carried one it says the writer's
      // state and the writer's features describe the same position, which is the
      // half that can now be wrong. It costs nothing either way: the search
      // needs the state regardless.
      state = schema === 'v2'
        ? engine.verifyCarriedRecord(config, features, mask, carried)
        : engine.verifyRecord(config, features, mask);
    } catch (error) {
      // The record's identity, not just the reason: "some record failed" sends
      // the next reader back to re-derive which one.
      throw new ReanalyseError('G-AUDIT',
        `${inFile} record ${i}: ${error.reason ?? error.name}: ${error.message}. ` +
        (schema === 'v2'
          ? 'The state this record carries does not describe the position its features '
            + 'encode. That is a WRITER fault, not a reconstruction one. '
          : 'This is the first inversion failure on production data -- diagnose it '
            + 'before anything trains. ') +
        'Records are never skipped.');
    }

    if (schema === 'v2') {
      // THE NUMBER THAT VALIDATES THE PIVOT, and it is free to collect relative
      // to a 512-sim search. For every record, rebuild the state the way the old
      // path would have and ask whether it would have been the same state. The
      // gate that stopped the fleet measured what the search DID under
      // synthesis; this measures what synthesis GOT WRONG before the search took
      // a step, on the same corpus, with the truth available to compare against.
      if (synthesisDisagreement(engine, config, features, state)) {
        counters.synthesisWouldHaveBeenWrong += 1;
      }
    } else {
      const { reachable, fresh } = rootFreshness(config, state);
      if (reachable && !fresh) {
        throw new ReanalyseError('G-REPETITION',
          `${inFile} record ${i}: a root-only repetition window is reachable for this ` +
          `board (walls=${state.position.walls.length}) but synthesizeState returned ` +
          `${state.repetitionCounts.length} entries at ply ${state.ply} ` +
          `(historyStartPly ${state.historyStartPly}). The ${REPETITION_RULE} rule rests ` +
          'on those being the same thing; refusing rather than searching a fabricated window.');
      }

    // What a repetition-relevant contact looks like from outside the tree. The
    // search hands out a leaf per evaluated node, and the features ARE the
    // position (R1a: distinct positions encode to distinct vectors, bit-exact
    // over a whole shard), so a leaf whose features equal the root's features is
    // the root position occurring again below itself. Leaf 0 IS the root and is
    // not a contact.
    //
    // Under root-fresh the root carries count 1, so contacting it takes the
    // count to 2 -- the precursor to every in-tree threefold involving it, and
    // still non-terminal at threshold 3, which is why it is observable as a leaf
    // at all. A count-3 node is terminal, never evaluated and never handed out,
    // so watching for the count-2 step is what makes this counter able to fire.
    //
    // WHAT IT DOES NOT WATCH, stated because the rate is read as if it did. For
    // the roots where a root-only window was unreachable, the window carries
    // entries for positions that never occurred, and contact with one of THOSE
    // is not counted here. It cannot be: the entries are position KEYS, and the
    // engine does not export `positionFromKey` (it is module-private in
    // `normal-duel-engine.mjs`), so turning one back into features would mean
    // reimplementing the key layout -- the one thing the inversion module refuses
    // to do anywhere. Those roots are counted whole instead, as
    // `fabricatedWindowRoots`, which is a CEILING on that hazard rather than a
    // measurement of it.
    //
    // Under v2 neither counter has anything to count: there is no synthesized
    // window, so nothing is fabricated and "fresh" is not a property of the
    // reconstruction. They stay in the manifest at zero rather than disappearing,
    // so a v1 manifest and a v2 manifest can be read side by side.
      if (fresh) counters.rootFreshRoots += 1;
      else counters.fabricatedWindowRoots += 1;
    }

    specs.push({
      index: i, state, label: `${inFile} record ${i}`,
      watch: features, watchMask: mask, sims, considered, cPuct, seed: seedFor(i)
    });
  }

  const results = await search(specs);
  // WHICH NET just answered, checked before anything is written.
  //
  // The end-of-run check catches a server that ignores the pin, but only after
  // a whole pass has been labelled by it: review produced shards labelled
  // `h2-iter-061-HOTRELOAD` whose own records claimed `versionPinned: true`
  // against iter-060, and a later rerun resumed them wholesale because the
  // parameter hash agreed. Checking here bounds the damage to the shard in
  // hand, and because it runs BEFORE the write, that shard is never on disk to
  // be resumed -- no record can claim a version the run had already stopped
  // believing.
  if (checkEvaluator) {
    const problem = checkEvaluator();
    if (problem) {
      throw new ReanalyseError('G-MODEL',
        `${inFile}: ${problem}. Nothing was written for this shard; the corpus stops ` +
        'here rather than growing labels from a net it cannot name.');
    }
  }
  if (results.length !== specs.length) {
    throw new ReanalyseError('G-SEARCH',
      `${inFile}: search returned ${results.length} results for ${specs.length} roots`);
  }

  const out = floats.slice();
  const rootValues = new Float32Array(recordCount);
  for (let i = 0; i < recordCount; i += 1) {
    const result = results[i];
    const base = i * recordFloats;
    const mask = out.subarray(base + featureLen + policyLen, base + featureLen + 2 * policyLen);
    const target = out.subarray(base + featureLen, base + featureLen + policyLen);

    let sum = 0;
    for (let code = 0; code < policyLen; code += 1) {
      const p = result.policy[code];
      if (!Number.isFinite(p) || p < 0) {
        throw new ReanalyseError('G-LEGAL',
          `${inFile} record ${i}: pi' has ${p} at code ${code}`);
      }
      if (mask[code] === 0 && p > PROB_TOL) {
        throw new ReanalyseError('G-LEGAL',
          `${inFile} record ${i}: pi' puts ${p} on illegal action code ${code}`);
      }
      target[code] = p;
      sum += p;
    }
    if (Math.abs(sum - 1) > SUM_TOL) {
      throw new ReanalyseError('G-LEGAL',
        `${inFile} record ${i}: pi' sums to ${sum}, expected 1 within ${SUM_TOL}`);
    }
    // Range-checked HERE rather than left for the trainer. The sidecar is R2's
    // value target, and `softValue` accepts [-1, 1] -- so an out-of-range root
    // value written now surfaces as a training refusal three steps later,
    // against a corpus whose producer has exited.
    if (!Number.isFinite(result.rootValue) || result.rootValue < -1 || result.rootValue > 1) {
      throw new ReanalyseError('G-LEGAL',
        `${inFile} record ${i}: root value ${result.rootValue} is not a finite value in [-1, 1]`);
    }
    rootValues[i] = result.rootValue;

    if (result.rootRevisit) counters.rootRevisitRoots += 1;
    counters.simsUsed += result.simsUsed ?? 0;
  }

  mkdirSync(path.dirname(outFile), { recursive: true });
  // Sidecar, then shard, then the record LAST: the record is the completion
  // marker, so a run killed anywhere in this sequence leaves an output that
  // `outputComplete` refuses rather than one it mistakes for finished.
  writeSidecar(`${outFile}.rootvalue.f32`, rootValues);
  // The state columns ride along untouched -- `out` is a byte copy of the source
  // and only the policy block was overwritten -- and the window sidecar is
  // copied beside them. A relabelled corpus that dropped the carried state would
  // be a v1 corpus again, and the next pass over it (R2's value arms run on
  // exactly these shards) would be back to synthesising.
  writeShard(outFile, out, recordCount, {
    featureLen, policyLen, maskLen: header.maskLen, zLen: header.zLen,
    stateLen: header.stateLen
  });
  if (schema === 'v2') {
    copyFileSync(repWindowPath(inFile), `${repWindowPath(outFile)}.tmp`);
    renameSync(`${repWindowPath(outFile)}.tmp`, repWindowPath(outFile));
  }
  const shardRecord = {
    source: inFile,
    out: outFile,
    paramsHash: record.hash,
    // DISPLAY ONLY. `paramsHash` is what resume compares; this is the same
    // object spelled out so a human reading the file can see WHICH parameter
    // differs when a shard is redone, without re-running the hash. Nothing
    // reads it back, so editing it changes nothing and proves nothing.
    params: record.canonical,
    writtenAt: new Date().toISOString(),
    counters
  };
  const tmp = `${outFile}.reanalysed.json.tmp`;
  writeFileSync(tmp, `${JSON.stringify(shardRecord, null, 2)}\n`);
  renameSync(tmp, `${outFile}.reanalysed.json`);
  return shardRecord;
}

// ----------------------------------------------------------------- the searcher
/**
 * The production search, lock-stepped through one batched evaluator.
 *
 * Modelled on `runLockStep` in the engine's `scripts/distill-lib.mjs`, whose
 * header explains why the batching is the whole design: `NormalDuelSearch`
 * holds ONE outstanding evaluation, so a search is a serial chain of batch-1
 * forwards and a 512-simulation search is 512 round trips. Every live search is
 * advanced to its next leaf and all their feature vectors go out as one
 * request, so the batch size is the number of concurrent searches.
 *
 * Written here rather than imported for two reasons. The revisit counter needs
 * every leaf's features as they are handed out, which `runLockStep` does not
 * expose; and the masking and value clamping are taken from
 * `batched-selfplay.mjs` -- the PRODUCTION worker -- rather than from the
 * experimental relabel script, because a reanalysed target has to sit on the
 * same float path as the target it replaces. `maskedSoftmaxInto` masks before
 * the softmax so illegal entries stay exactly +0, which is what keeps this
 * bit-comparable with the serial path.
 */
export function createWasmSearcher({ wasm, memory, evaluate, slots, config, featureLen, policyLen }) {
  // Batch-shaped, exactly as `batched-selfplay.mjs` holds them:
  // `maskedSoftmaxInto` indexes the logits AND the mask from the same base, so a
  // per-slot mask indexed from zero silently masks everything out for every slot
  // but the first -- an all-zero prior the search runs on happily.
  const batch = new Float32Array(slots * featureLen);
  const maskBatch = new Float32Array(slots * policyLen);
  const probsBatch = new Float32Array(slots * policyLen);
  const configJson = JSON.stringify(config);
  const stats = { searches: 0, leaves: 0, steps: 0, maxBatch: 0 };

  const search = async function search(specs) {
    const results = new Array(specs.length).fill(null);
    let next = 0;
    const live = Array.from({ length: Math.min(slots, specs.length) }, () => ({
      spec: null, search: null, leafIndex: 0, rootRevisit: false
    }));

    const fill = (slot) => {
      if (next >= specs.length) { slot.spec = null; slot.search = null; return false; }
      const spec = specs[next];
      next += 1;
      slot.spec = spec;
      slot.search = new wasm.NormalDuelSearch(
        configJson,
        JSON.stringify(spec.state),
        JSON.stringify({
          simulations: spec.sims, maxConsidered: spec.considered,
          cPuct: spec.cPuct, seed: spec.seed
        }));
      slot.leafIndex = 0;
      slot.rootRevisit = false;
      return true;
    };

    const finish = (slot) => {
      const search = slot.search;
      const spec = slot.spec;
      try {
        // A search ALWAYS hands out its root before it descends. Verified in
        // `PuctTreeSearch`, not assumed: the constructor sets `Phase::RootPending`
        // and `next_leaf` on that phase encodes node 0 and returns, so
        // `isDone()` cannot be true before leaf 0 exists.
        //
        // An earlier revision carried a one-hot fallback here for the
        // "nothing to decide, no leaf handed out" case that `distill-lib.mjs`
        // documents. Against this engine that branch is DEAD, and a dead
        // fallback next to a live target is worse than none -- so it is a
        // refusal instead. A root with one legal action still gets a leaf, and
        // its improved policy over a single edge is exactly 1.0 anyway.
        if (slot.leafIndex === 0) {
          throw new ReanalyseError('G-SEARCH',
            `${spec.label}: the search finished without handing out its root leaf ` +
            `(simsUsed=${search.simulationsUsed()}). The phase machine says that ` +
            'cannot happen, so the staged engine is not the one this was written ' +
            'against; refusing rather than inventing a target.');
        }
        const policy = new Float32Array(policyLen);
        readPolicyTarget(search, policy);
        results[spec.index] = {
          policy, rootValue: search.rootValue(), simsUsed: search.simulationsUsed(),
          rootRevisit: slot.rootRevisit
        };
      } finally {
        search.free();
        slot.search = null;
      }
      stats.searches += 1;
    };

    for (const slot of live) fill(slot);
    for (;;) {
      const pending = [];
      for (const slot of live) {
        if (!slot.search) continue;
        for (;;) {
          slot.search.nextLeaf();
          if (!slot.search.isDone()) break;
          finish(slot);
          if (!fill(slot)) break;
        }
        if (!slot.search) continue;

        // Every wasm view is rebuilt here and copied out BEFORE the await: another
        // slot's nextLeaf() in this same loop can grow the heap and detach an
        // older view, and a stale view reads freed memory rather than throwing.
        const features = new Float32Array(
          memory.buffer, slot.search.featuresPtr(), slot.search.featuresLen());
        // The wasm's stride, against the one this batch was cut to. The engine
        // JS and the engine binary are staged from separate trees, so they can
        // disagree; if the wasm's vector is shorter, every slot's tail keeps the
        // PREVIOUS batch's floats and the network is evaluated on a position
        // that is half one board and half another -- which produces a perfectly
        // legal pi' that passes G-LEGAL and G-AUDIT and is silently wrong.
        if (features.length !== featureLen) {
          throw new ReanalyseError('G-LAYOUT',
            `${slot.spec.label}: the staged wasm hands out ${features.length} floats ` +
            `per position, the staged JS encoder says ${featureLen}. The two trees ` +
            'are not the same engine.');
        }
        const index = pending.length;
        batch.set(features, index * featureLen);
        // pendingLeafMask() FILLS the buffer; maskPtr() only says where it is.
        // Skipping it submits an all-zero policy, which submit() accepts, and
        // the search then runs with no priors while every timing looks right.
        slot.search.pendingLeafMask();
        maskBatch.set(new Float32Array(memory.buffer, slot.search.maskPtr(), policyLen),
          index * policyLen);

        if (slot.leafIndex === 0) {
          // LEAF 0 IS THE ROOT, guaranteed by the phase machine, and
          // `encodeState` reads only `state.position` -- so this leaf must be
          // the record's own bytes, which `verifyRecord` has just re-derived
          // from the engine. Four things fail here rather than silently:
          // a stride disagreement the length check above cannot see, encoder
          // drift between the wasm that WROTE the shard and the one searching
          // it, a `pendingLeafMask` that was not called (the mask would be
          // stale or zero), and a revisit comparison that can never match --
          // which would otherwise report a clean 0% forever.
          if (!sameVector(batch.subarray(index * featureLen, (index + 1) * featureLen),
            slot.spec.watch)) {
            throw new ReanalyseError('G-ROOT',
              `${slot.spec.label}: the search's root leaf is not the record's own ` +
              'feature vector. The staged engine disagrees with the encoder that ' +
              'wrote this shard; every target from here would be for a different board.');
          }
          if (!sameVector(maskBatch.subarray(index * policyLen, (index + 1) * policyLen),
            slot.spec.watchMask)) {
            throw new ReanalyseError('G-ROOT',
              `${slot.spec.label}: the search's root legal mask is not the record's ` +
              'own mask, which verifyRecord just confirmed against the engine.');
          }
        } else if (!slot.rootRevisit
            && sameVector(batch.subarray(index * featureLen, (index + 1) * featureLen),
              slot.spec.watch)) {
          slot.rootRevisit = true;
        }
        slot.leafIndex += 1;
        pending.push(slot);
      }
      if (pending.length === 0) break;

      const { logits, values } = await evaluate(batch, pending.length);
      stats.steps += 1;
      stats.leaves += pending.length;
      stats.maxBatch = Math.max(stats.maxBatch, pending.length);
      for (let i = 0; i < pending.length; i += 1) {
        const slot = pending[i];
        const at = i * policyLen;
        maskedSoftmaxInto(logits, maskBatch, at, probsBatch, at);
        // A live network that answered. No prior mass at all against a non-empty
        // mask is the canonical dead-net response, and the search would run with
        // no priors while every timing looked right.
        let mass = 0;
        let legal = 0;
        for (let code = 0; code < policyLen; code += 1) {
          mass += probsBatch[at + code];
          if (maskBatch[at + code] > 0) legal += 1;
        }
        if (legal > 0 && !(mass > 0)) {
          throw new ReanalyseError('G-NET',
            `record ${slot.spec.index}: the evaluator returned no prior mass over ` +
            `${legal} legal actions; refusing to record targets from a dead network`);
        }
        const raw = values[i];
        if (!Number.isFinite(raw)) {
          throw new ReanalyseError('G-NET',
            `record ${slot.spec.index}: the evaluator returned value ${raw}`);
        }
        // Pointers re-read after the await: the heap may have grown since.
        new Float32Array(memory.buffer, slot.search.policyPtr(), policyLen)
          .set(probsBatch.subarray(at, at + policyLen));
        slot.search.submit(raw > 1 ? 1 : (raw < -1 ? -1 : raw));
      }
    }
    for (let i = 0; i < results.length; i += 1) {
      if (!results[i]) throw new ReanalyseError('G-SEARCH', `record ${i} produced no result`);
    }
    return results;
  };
  search.stats = stats;
  return search;
}

/** Bit equality over two feature vectors; early exit on the first difference. */
function sameVector(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) if (a[i] !== b[i]) return false;
  return true;
}

/**
 * pi' out of a finished search, per `POLICY_TARGET`.
 *
 * `improvedPolicy()` is the accessor this pass needs and the reason
 * `assertImprovedPolicyAvailable` runs at startup: see its comment for what is
 * missing from the engine today.
 */
function readPolicyTarget(search, out) {
  if (POLICY_TARGET === 'improved') {
    const flat = search.improvedPolicy();
    for (let i = 0; i < flat.length; i += 2) out[flat[i]] = flat[i + 1];
    return;
  }
  const flat = search.visitCounts();
  let total = 0;
  for (let i = 1; i < flat.length; i += 2) total += flat[i];
  if (total <= 0) { out[search.actionCode()] = 1; return; }
  for (let i = 0; i < flat.length; i += 2) out[flat[i]] = flat[i + 1] / total;
}

/**
 * The engine must be able to hand back the target production records.
 *
 * MEASURED, 2026-08-18, against engine origin/main (5e95ac8) and every branch
 * in the checkout: `NormalDuelSearch` exposes `visitCounts()` and NOT the
 * improved policy. `PuctResult` carries `improved_policy` and its own doc
 * comment calls it "the Gumbel improved policy, and what self-play records as
 * policyTarget" -- but no `#[wasm_bindgen]` accessor returns it, so it does not
 * cross into JS. The wasm's other two search entry points
 * (`normalDuelSearchNodes`, `normalDuelSearchFor`) are the alpha-beta search
 * and return a score and a PV, not a distribution.
 *
 * It cannot be reconstructed on this side either: the improved policy reads
 * each root action's COMPLETED Q, and the boundary exposes visits and a single
 * root value, not per-edge Q.
 *
 * So this refuses instead of quietly writing the visit-count target, which is a
 * different distribution -- under sequential halving both finalists take the
 * same visits however the search decided between them. Landing R1 needs a
 * one-accessor engine change; until it exists, this is the launch blocker and
 * it says so here rather than in a corpus nobody can tell apart.
 */
/**
 * Ask WHICH net is serving, then PIN it for every request this run makes.
 *
 * The server hot-reloads. Sampling the version once at startup and recording it
 * in the manifest describes the first request and nothing after it, so a reload
 * three hours into a six-hour pass labels the tail of the corpus with a
 * different net while the manifest still names the one that was serving at
 * boot. Nothing downstream can separate them again; the corpus just becomes two
 * nets averaged together, and the R1 readout is about neither.
 *
 * The machinery for this already existed and was unused. `requireVersion` sends
 * `x-require-model-version`, the server answers 409 on a mismatch, and the
 * client never retries a 409 -- so a reload fails the shard loudly instead of
 * quietly relabelling against new weights.
 */
export async function createPinnedRemote({ url, featureLen, client = null }) {
  const { createRemoteInference } = client
    ? { createRemoteInference: client }
    : await import('./inference-client.mjs');
  const probe = createRemoteInference({ url, featureLen });
  let health;
  try { health = await probe.health(); } finally { probe.close?.(); }
  if (!health?.model_version) {
    throw new ReanalyseError('G-CHECKPOINT',
      `${url} reports no model_version; the corpus could not record which weights ` +
      'labelled it, and a resume could not tell one from another.');
  }
  const remote = createRemoteInference({
    url, featureLen, requireVersion: health.model_version
  });
  return {
    evaluate: remote.run,
    stats: remote.stats,
    modelVersion: health.model_version,
    close: () => remote.close?.(),
    identity: {
      kind: 'gpu-server', url, modelVersion: health.model_version, versionPinned: true
    }
  };
}

/**
 * One net labelled this corpus, or the run is refused.
 *
 * The 409 pin makes a reload fail a request rather than relabel against new
 * weights, but it cannot speak for a server that IGNORES the header -- an older
 * image, or a proxy stripping unknown `x-` headers -- and a run that somehow saw
 * two nets is not a corpus anyone should train on. Separate from the pin so both
 * halves are testable without a server.
 *
 * `calls` is required, and it is the difference between "the server told us
 * nothing" and "we never asked". A fully-resumed run makes ZERO inference calls,
 * so its served set is empty for the most routine reason there is -- re-running
 * the smoke, or re-submitting a finished fleet -- and refusing that failed every
 * index of a fleet whose corpus was already complete and correct on disk.
 */
export function modelVersionProblem(served, pinned, calls) {
  const seen = [...served];
  if (calls === 0) {
    // Nothing was asked, so nothing can disagree. An empty set here is the
    // signature of a run that resumed everything.
    return seen.length === 0 ? null
      : `no inference calls were made but the client recorded [${seen.join(', ')}]`;
  }
  if (seen.length === 1 && seen[0] === pinned) return null;
  return `this run pinned model ${pinned} but the server answered with `
    + `${seen.length === 0
      ? `no version at all across ${calls} request(s) -- it is ignoring the pin`
      : `[${seen.join(', ')}]`}`;
}

/**
 * The staged wasm and the staged JS encoder must describe the same board.
 *
 * They come from the compiled release for the binary,
 * the repository root for the inversion module and its encoder -- and nothing
 * downstream compares them. `batched-selfplay.mjs` guards exactly this against
 * its own layout and calls it "the exact silent-poisoning failure this worker is
 * written to prevent"; importing that module without importing the check was an
 * omission, not a decision.
 *
 * `normalDuelSelfPlayLayout()` is the wasm's own description of the record and
 * costs nothing to call. `POLICY_SIZE` is checked too because
 * `maskedSoftmaxInto` iterates that module constant rather than a parameter, so
 * a policy width it does not share would be masked with the wrong stride.
 */
function assertLayoutAgrees(wasm, engine, config) {
  if (typeof wasm.normalDuelSelfPlayLayout !== 'function') {
    throw new ReanalyseError('G-LAYOUT',
      'the staged engine exports no normalDuelSelfPlayLayout(); its record layout '
      + 'cannot be compared against the staged JS encoder.');
  }
  const layout = JSON.parse(wasm.normalDuelSelfPlayLayout());
  const wantFeatures = engine.featureLength(config);
  const wantPolicy = engine.policySize(config);
  if (layout.features !== wantFeatures || layout.policy !== wantPolicy) {
    throw new ReanalyseError('G-LAYOUT',
      `the staged wasm says features=${layout.features} policy=${layout.policy}, `
      + `the staged JS encoder at ${engine.root} says ${wantFeatures}/${wantPolicy}. `
      + 'Stage both from the same engine tree.');
  }
  if (wantPolicy !== POLICY_SIZE) {
    throw new ReanalyseError('G-LAYOUT',
      `the engine's policy width is ${wantPolicy} but maskedSoftmaxInto iterates `
      + `${POLICY_SIZE}; the masked softmax would run at the wrong stride.`);
  }
}

function assertImprovedPolicyAvailable(wasm) {
  if (POLICY_TARGET !== 'improved') {
    console.error('WARNING: QZ_REANALYSE_POLICY_TARGET=visit-counts. This is NOT the '
      + 'target production self-play records (the improved policy is), and R1 must not '
      + 'run on it. Recorded in the manifest as policyTarget.');
    return;
  }
  if (typeof wasm.NormalDuelSearch?.prototype?.improvedPolicy === 'function') return;
  throw new ReanalyseError('G-TARGET',
    'the staged engine build exposes no NormalDuelSearch.improvedPolicy(): pi\' would '
    + 'have to come from visitCounts(), which under sequential halving is the search '
    + 'SCHEDULE and not the completed-Q improved policy production records. Add the '
    + 'accessor to rust/normal-duel-wasm/src/lib.rs (flattened (code, probability) '
    + 'pairs, the shape visitCounts() already uses) and restage, or set '
    + 'QZ_REANALYSE_POLICY_TARGET=visit-counts deliberately for a plumbing run.');
}

// ------------------------------------------------------------------------ CLI
function parseArgs(argv, defaults) {
  const out = { ...defaults };
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i];
    if (!token.startsWith('--')) throw new Error(`unexpected argument '${token}'`);
    const name = token.slice(2);
    if (!(name in defaults)) {
      throw new Error(`unknown flag --${name}; known: ${Object.keys(defaults).map((k) => `--${k}`).join(' ')}`);
    }
    if (typeof defaults[name] === 'boolean') { out[name] = true; continue; }
    const value = argv[i + 1];
    if (value === undefined) throw new Error(`--${name} needs a value`);
    i += 1;
    out[name] = typeof defaults[name] === 'number' ? Number(value) : value;
    if (typeof defaults[name] === 'number' && !Number.isFinite(out[name])) {
      throw new Error(`--${name}=${value} is not a number`);
    }
  }
  return out;
}

/**
 * Load the engine JS the pass needs, from the staging root.
 *
 * Hashed as it is loaded. The whole audit rests on this being the same
 * inversion module the check suite proved bit-exact, and "which copy of the
 * encoder was on the shared volume" is exactly the question the plane-count mismatch in
 * `the historical milestone runner` was written after.
 */
/**
 * The transitive closure of relative static imports, from one entry file.
 *
 * WHY IT IS WALKED RATHER THAN LISTED. The parameter hash covers the staged
 * engine JS by NAME, from a list written by hand, and a list is a claim about
 * an import graph that nobody re-checks. Add a fifth file to the closure and
 * the hash silently stops covering it: two staged trees differing only in that
 * file hash identically, and the second run resumes the first's labels. That is
 * the exact failure the hash was added for, one level up.
 *
 * WHAT IT FOLLOWS: every form that names a relative file as a string literal.
 * `import x from './a'`, bare `import './a'`, `export * from './a'`,
 * `export { x } from './a'` and `import('./a')` all pull a file into the
 * closure, and an earlier version saw only the first two -- so a re-export or a
 * dynamic import moved a file OUT of the hashed set while both diffs stayed
 * green, which is the opposite of what this exists for.
 *
 * WHAT IT DOES NOT: a computed specifier, or a bare package name. Neither can
 * be resolved by reading text, and because the caller requires the walk to
 * equal the hashed set EXACTLY, a file reached only that way becomes a startup
 * refusal rather than a silent omission.
 */
export function importClosure(root, entry) {
  const seen = new Set();
  const queue = [entry];
  // `import`/`export ... from '<rel>'`, including the bare side-effect form.
  const statik = /(?:^|\n)\s*(?:import|export)\s+(?:[^'"]*?\sfrom\s+)?['"](\.[^'"]*)['"]/g;
  // `import('<rel>')`, with or without `await`, anywhere in the line.
  const dynamic = /\bimport\s*\(\s*['"](\.[^'"]*)['"]\s*\)/g;
  while (queue.length > 0) {
    const rel = queue.pop();
    if (seen.has(rel)) continue;
    seen.add(rel);
    let source;
    try { source = readFileSync(path.join(root, rel), 'utf8'); } catch { continue; }
    for (const pattern of [statik, dynamic]) {
      for (const match of source.matchAll(pattern)) {
        const next = path.normalize(path.join(path.dirname(rel), match[1]));
        if (!seen.has(next)) queue.push(next);
      }
    }
  }
  return seen;
}

async function loadEngine(root) {
  const files = {
    'scripts/feature-inversion.mjs': null,
    'js/normal-duel-engine.mjs': null,
    'js/normal-duel-nn-encoding.mjs': null,
    'tests/support/nn-runtime-fixture.mjs': null
  };
  for (const rel of Object.keys(files)) {
    const full = path.join(root, rel);
    if (!existsSync(full)) {
      throw new ReanalyseError('G-STAGING',
        `${full} is missing. Reanalyse needs the engine's inversion module and its ` +
        'imports on the staging root; stage them beside the js/ tree self-play already ' +
        'uses from this repository.');
    }
    files[rel] = fileHash(full);
  }
  // The hashed list must BE the import closure, not merely overlap it.
  const walked = importClosure(root, 'scripts/feature-inversion.mjs');
  const hashed = new Set(Object.keys(files));
  const unhashed = [...walked].filter((f) => !hashed.has(f));
  const unreached = [...hashed].filter((f) => !walked.has(f));
  if (unhashed.length > 0 || unreached.length > 0) {
    throw new ReanalyseError('G-STAGING',
      'the staged engine JS is not the set this pass hashes. '
      + (unhashed.length ? `Reached but unhashed: ${unhashed.join(', ')}. ` : '')
      + (unreached.length ? `Hashed but unreachable: ${unreached.join(', ')}. ` : '')
      + 'The parameter record covers the hashed list, so a file outside it changes the '
      + 'labels without changing the hash. Update the list in loadEngine and restage.');
  }
  const inversion = await import(pathToFileURL(path.join(root, 'scripts/feature-inversion.mjs')).href);
  const engineMod = await import(pathToFileURL(path.join(root, 'js/normal-duel-engine.mjs')).href);
  // `verifyCarriedRecord` and `stateFromFeatures` arrive with schema v2. An
  // engine staged from before it has neither, and the schema gate below turns
  // that into a named refusal at startup rather than a `TypeError` per record.
  return {
    root,
    files,
    config: inversion.SELFPLAY_CONFIG,
    verifyRecord: inversion.verifyRecord,
    verifyCarriedRecord: inversion.verifyCarriedRecord ?? null,
    stateFromFeatures: inversion.stateFromFeatures ?? null,
    featureLength: inversion.featureLength,
    policySize: engineMod.policySize
  };
}

/**
 * The staged engine must be able to do what this corpus's schema asks of it.
 *
 * Checked ONCE at startup, not per record: a v2 pass against an engine that
 * predates `stateFromCarried` would otherwise throw `verifyCarriedRecord is not
 * a function` on the first record, after the window has been listed, the
 * evaluator probed and the manifest opened -- and it would read as a code bug
 * rather than as a staging one.
 */
export function assertSchemaSupported(engine, schema) {
  if (schema !== 'v2') return;
  if (typeof engine.verifyCarriedRecord !== 'function') {
    throw new ReanalyseError('G-SCHEMA',
      `the staged engine JS at ${engine.root} does not export verifyCarriedRecord, so it ` +
      'cannot rebuild a state from a v2 record. Stage an engine at record version 2 or ' +
      'later, or run --schema v1 --allow-synthesis against a v1 corpus.');
  }
  // The counterfactual is not optional and is not a nice-to-have: it is the
  // number this leg is reported on. An engine that cannot synthesize cannot
  // produce it, and a pass that ran without it would print a rate of zero that
  // nobody measured.
  if (typeof engine.stateFromFeatures !== 'function') {
    throw new ReanalyseError('G-SCHEMA',
      `the staged engine JS at ${engine.root} does not export stateFromFeatures. A v2 ` +
      'pass reports how far the synthesis path WOULD have been from the truth, and ' +
      'that comparison needs the synthesizer this run is replacing.');
  }
}

/**
 * Fold a fleet's manifests into one corpus record, and prove the coverage.
 *
 * A fan-out has no other moment where anyone looks at the whole thing. Each
 * worker knows only its own slice, so "did the corpus get built" is a question
 * only this step can answer: the union of the per-worker manifests must cover
 * the window EXACTLY ONCE. A gap silently drops positions from what the student
 * trains on; an overlap means two workers wrote the same output path and one
 * of them lost. Neither announces itself, and both leave every individual
 * worker exiting 0.
 *
 * The output carries the shard list because that list is the ONLY safe input to
 * the student's training window. Globbing `--out` is not: `--fresh` does not
 * remove shards left by a previously wider window, so a glob can pick up
 * outputs from a different corpus that happen to share the directory.
 */
/**
 * What is wrong with one counter block, or null.
 *
 * The same invariants `outputComplete` enforces on a shard's own record: every
 * root is classified exactly once, revisits are a subset of roots, and the
 * record count is a positive integer that matches the source when the source is
 * readable. Shared so the two places cannot drift apart -- the merge reads what
 * a manifest CLAIMS, and a claim nothing re-derives is the easiest number in the
 * pipeline to be wrong.
 */
export function counterProblem(c, expectedCount = null) {
  const n = c?.records;
  if (!Number.isInteger(n) || n <= 0) return `records is ${JSON.stringify(n)}`;
  // `schema` is absent from every counter block written before v2 existed, and
  // those are all v1 -- so defaulting is reading the record rather than guessing.
  const schema = c.schema ?? 'v1';
  if (schema !== 'v1' && schema !== 'v2') return `schema is ${JSON.stringify(c.schema)}`;
  const fresh = c.rootFreshRoots;
  const fabricated = c.fabricatedWindowRoots;
  const revisits = c.rootRevisitRoots;
  for (const [name, v] of [['rootFreshRoots', fresh], ['fabricatedWindowRoots', fabricated],
    ['rootRevisitRoots', revisits]]) {
    if (!Number.isInteger(v) || v < 0) return `${name} is ${JSON.stringify(v)}`;
  }
  if (schema === 'v1') {
    if (fresh + fabricated !== n) {
      return `${fresh} fresh + ${fabricated} fabricated != ${n} records`;
    }
  } else {
    // Under v2 no window is synthesized, so there is nothing to classify as
    // fresh or fabricated and a nonzero count would mean the v1 branch ran.
    if (fresh !== 0 || fabricated !== 0) {
      return `v2 counters claim ${fresh} fresh and ${fabricated} fabricated roots, ` +
        'but a v2 pass synthesizes no window';
    }
    const wrong = c.synthesisWouldHaveBeenWrong;
    if (!Number.isInteger(wrong) || wrong < 0 || wrong > n) {
      return `synthesisWouldHaveBeenWrong is ${JSON.stringify(wrong)} over ${n} records`;
    }
  }
  if (revisits > n) return `${revisits} revisits over ${n} records`;
  if (expectedCount !== null && n !== expectedCount) {
    return `claims ${n} records, the source holds ${expectedCount}`;
  }
  return null;
}

export function mergeManifests(outDir, window) {
  // The source's own record count, where the source is still readable. A
  // manifest that inflates it dilutes the fleet's G-REVISIT rate by exactly
  // that factor, and nothing else in the corpus disagrees.
  const expectedRecords = (source) => {
    try { return peekHeader(source).recordCount; } catch { return null; }
  };
  const names = readdirSync(outDir)
    .filter((f) => /^reanalyse-manifest(-\d+)?\.json$/.test(f)).sort();
  if (names.length === 0) {
    throw new ReanalyseError('G-MERGE', `${outDir} holds no reanalyse-manifest*.json`);
  }
  const totals = {
    records: 0, rootFreshRoots: 0, fabricatedWindowRoots: 0, rootRevisitRoots: 0,
    synthesisWouldHaveBeenWrong: 0, simsUsed: 0
  };
  const byOut = new Map();
  const incomplete = [];
  const paramsSeen = new Set();
  const unstamped = [];
  const counterless = [];
  const malformed = [];
  const badCounters = [];
  const mispinned = [];
  const shards = [];
  for (const name of names) {
    // A manifest is a file on disk written by another process. Unparseable JSON,
    // or one with no `shards` key, used to reach the loop below and die as a raw
    // TypeError from the merge itself -- which reads as a bug in the merge
    // rather than as the corpus being unusable.
    let m;
    try {
      m = JSON.parse(readFileSync(path.join(outDir, name), 'utf8'));
      if (!Array.isArray(m.shards)) throw new Error('no `shards` array');
    } catch (error) {
      malformed.push(`${name} (${error.message})`);
      continue;
    }
    if (!m.complete) incomplete.push(name);
    // A manifest with no `paramsHash` predates the parameter record and cannot
    // say what produced its shards. Silence is not consent: skipping it left the
    // mixed-parameter check below unable to see the one manifest most likely to
    // differ.
    if (m.paramsHash) paramsSeen.add(m.paramsHash);
    else unstamped.push(name);
    // STICKY backstop for a server that ignored the pin.
    //
    // The run's own end-of-run check refuses at the time, but a manifest
    // written by a pre-fix build -- or by a foreign one -- carries the evidence
    // and no refusal. The same rule is applied here so the corpus cannot be
    // published on the strength of a manifest that already disagrees with
    // itself. Only when the manifest names a pin; the search-module and ONNX
    // backends have neither field.
    if (m.pinnedModelVersion) {
      const served = m.modelVersionsServed ?? [];
      // A manifest from a build predating `evaluatorStats` still carries the
      // served set, and that set is what this backstop reads. Defaulting the
      // call count to zero made the rule's "recorded a version without making a
      // request" clause fire on every healthy pre-fix manifest -- so the check
      // would have been loudest against exactly the population it exists for.
      // Inferred from the set instead; the rule itself stays strict for a live
      // run, which always has the real count.
      const calls = m.evaluatorStats?.calls ?? (served.length > 0 ? 1 : 0);
      const problem = modelVersionProblem(served, m.pinnedModelVersion, calls);
      if (problem) mispinned.push(`${name}: ${problem}`);
    }
    for (const s of m.shards) {
      byOut.set(s.source, (byOut.get(s.source) ?? 0) + 1);
      // An entry with no counters counted toward COVERAGE and toward nothing
      // else -- so a stale manifest from an older build made the corpus read
      // COMPLETE while contributing no shard to `trainingShardList` and no
      // records to the G-REVISIT denominator. Half a corpus, marked whole.
      if (!s.counters) { counterless.push(s.source); continue; }
      // The same arithmetic `outputComplete` applies to a shard's own record,
      // applied again to what a manifest CLAIMS about it. The merge is the only
      // place the fleet-wide G-REVISIT rate exists, and `counters: {}` or a
      // `records: 9999` both left it reading COMPLETE while the rate was wrong
      // by any factor you like -- the training list stayed correct, so nothing
      // else in the corpus disagreed.
      const bad = counterProblem(s.counters, expectedRecords(s.source));
      if (bad) { badCounters.push(`${s.source} (${bad})`); continue; }
      shards.push({ source: s.source, out: s.out, records: s.counters.records });
      for (const key of Object.keys(totals)) totals[key] += s.counters[key] ?? 0;
    }
  }
  const expected = new Set(window.shards);
  const missing = [...expected].filter((s) => !byOut.has(s));
  const duplicated = [...byOut.entries()].filter(([, n]) => n > 1).map(([s]) => s);
  const foreign = [...byOut.keys()].filter((s) => !expected.has(s));
  const problems = [];
  if (incomplete.length) problems.push(`${incomplete.length} incomplete manifest(s): ${incomplete.join(', ')}`);
  if (missing.length) problems.push(`${missing.length} window shard(s) never relabelled, first: ${missing[0]}`);
  if (duplicated.length) problems.push(`${duplicated.length} shard(s) relabelled twice, first: ${duplicated[0]}`);
  if (foreign.length) problems.push(`${foreign.length} shard(s) not in this window, first: ${foreign[0]}`);
  if (counterless.length) {
    problems.push(`${counterless.length} shard entr(ies) carry no counters and contribute `
      + `nothing but coverage, first: ${counterless[0]}`);
  }
  if (badCounters.length) {
    problems.push(`${badCounters.length} shard entr(ies) carry counters that do not add up, `
      + `first: ${badCounters[0]}`);
  }
  if (malformed.length) {
    problems.push(`${malformed.length} manifest(s) could not be read: ${malformed.join(', ')}`);
  }
  if (mispinned.length) {
    problems.push(`${mispinned.length} manifest(s) were labelled by a net they did not pin: `
      + `${mispinned.join('; ')}`);
  }
  if (unstamped.length) {
    problems.push(`${unstamped.length} manifest(s) carry no paramsHash, so what produced `
      + `their shards is unknown: ${unstamped.join(', ')}`);
  }
  // Belt to that brace: coverage and accounted-for shards must be the same set,
  // whatever route an entry took through the loop above.
  if (shards.length !== byOut.size) {
    problems.push(`${byOut.size} shard(s) covered but only ${shards.length} accounted for`);
  }
  // One corpus, one parameter set. Slices relabelled under different budgets or
  // targets are not a corpus, they are two half-corpora in one directory.
  if (paramsSeen.size > 1) problems.push(`${paramsSeen.size} different parameter sets across workers`);

  const merged = {
    tool: 'distributed/reanalyse.mjs --merge',
    mergedAt: new Date().toISOString(),
    out: outDir,
    manifests: names,
    complete: problems.length === 0,
    problems,
    windowShards: window.shards.length,
    coveredShards: byOut.size,
    paramsHash: [...paramsSeen][0] ?? null,
    counters: {
      ...totals,
      revisitRate: Number((totals.rootRevisitRoots / Math.max(1, totals.records)).toFixed(6)),
      fabricatedWindowCeiling:
        Number((totals.fabricatedWindowRoots / Math.max(1, totals.records)).toFixed(6))
    },
    trainingShardList: shards.map((s) => s.out),
    note: 'Train from trainingShardList, never from a glob of this directory: --fresh '
      + 'does not delete outputs left by a previously wider window, so a glob can pick '
      + 'up shards belonging to a different corpus.'
  };
  const tmp = path.join(outDir, 'reanalyse-corpus.json.tmp');
  writeFileSync(tmp, `${JSON.stringify(merged, null, 2)}\n`);
  renameSync(tmp, path.join(outDir, 'reanalyse-corpus.json'));

  console.log(`[merge] ${names.length} manifest(s), ${byOut.size} of ${window.shards.length} `
    + `window shards, ${totals.records} records`);
  for (const p of problems) console.log(`[merge] PROBLEM ${p}`);
  console.log(`[merge] ${merged.complete ? 'COMPLETE' : 'INCOMPLETE'} -> `
    + `${path.join(outDir, 'reanalyse-corpus.json')}`);
  if (!merged.complete) {
    throw new ReanalyseError('G-MERGE',
      `the corpus at ${outDir} is not complete: ${problems.join('; ')}`);
  }
  return merged;
}

/** Just the header, without pulling a 9 MB shard through memory to resume past it. */
export function peekHeader(file) {
  const size = statSync(file).size;
  const head = Buffer.alloc(SHARD_HEADER_BYTES);
  const fd = openSync(file, 'r');
  try { readSync(fd, head, 0, SHARD_HEADER_BYTES, 0); } finally { closeSync(fd); }
  return readShardHeader(head, size, path.basename(file));
}

async function main() {
  const args = parseArgs(process.argv.slice(2), {
    run: '',
    iteration: 200,
    window: 19,
    checkpoint: '',
    out: '',
    sims: 512,
    considered: 8,
    cpuct: 1.4,
    slots: 64,
    'limit-shards': 0,
    workers: 1,
    worker: 0,
    merge: false,
    fresh: false,
    // Which record schema this corpus is, and therefore which state the search
    // starts from. Defaults to v2 because that is the program: the state the
    // game was actually in, carried in the record.
    schema: 'v2',
    // Required to run --schema v1. The synthesis path is not deprecated, it is
    // MEASURED WRONG -- the smoke put the search back inside its own root
    // in-horizon on 7.573% of records against a 2% ceiling -- so reaching for it
    // has to be deliberate rather than a default anyone lands on.
    'allow-synthesis': false
  });
  if (!args.run) throw new Error('--run is required');
  if (!args.out) throw new Error('--out is required');
  if (!args.merge && !args.checkpoint) throw new Error('--checkpoint is required');
  if (args.schema !== 'v1' && args.schema !== 'v2') {
    throw new Error(`--schema ${JSON.stringify(args.schema)} is not v1 or v2`);
  }
  if (args.schema === 'v1' && !args['allow-synthesis']) {
    throw new ReanalyseError('G-SCHEMA',
      '--schema v1 rebuilds each root by SYNTHESIZING a ply and a repetition window, '
      + 'and that was measured re-entering its own root in-horizon on 7.573% of records '
      + 'against a pre-registered 2% ceiling -- which is why the fleet was halted and the '
      + 'record now carries the state. Pass --allow-synthesis to run it anyway, and say in '
      + 'the ledger what it is for.');
  }
  // Whether the fleet index was SUPPLIED, not merely defaulted -- see the
  // refusal below.
  const workerWasGiven = process.argv.includes('--worker');
  const sims = knobNumber('QZ_REANALYSE_SIMS', args.sims, { min: 1, max: 1 << 20 });
  const started = new Date().toISOString();
  const t0 = performance.now();

  const engine = await loadEngine(ENGINE_ROOT);
  const config = engine.config;
  // Before the window is listed, before the evaluator is probed: a staged engine
  // that cannot do what this schema asks should stop the run at the first thing
  // it touches, not on the first record.
  assertSchemaSupported(engine, args.schema);

  const window = buildShardList({
    root: ROOT, run: args.run, iteration: args.iteration, window: args.window
  });
  // The count and the exclusions BY NAME, before anything is read. A window
  // built by `ls` would have relabelled iteration 199's 40 shards -- data the
  // loop already judged bad -- and said nothing.
  console.log(`[reanalyse] run ${args.run} window iter-${String(window.range.from).padStart(3, '0')}`
    + `..iter-${String(window.range.to).padStart(3, '0')} (${args.window} indices)`);
  console.log(`[reanalyse] ${window.shards.length} shards: ${window.windowShards} from `
    + `${window.iterationsUsed.length} iterations, ${window.anchorShards} anchor`);
  for (const e of window.excluded) {
    console.log(`[reanalyse] EXCLUDED iter-${String(e.iteration).padStart(3, '0')}: ${e.note || '(no note)'}`);
  }
  if (window.shards.length === 0) {
    throw new ReanalyseError('G-WINDOW',
      `no shards in iterations ${window.range.from}..${window.range.to} of ${window.runDir} ` +
      `after honouring ${window.excluded.length} EXCLUDE marker(s). The shell falls back to ` +
      'an unfiltered window here so a live loop keeps moving; relabelling data the loop ' +
      'judged bad is not a thing to do quietly.');
  }

  // `--out` MUST NOT be inside the run directory.
  //
  // The output path is the source path rebased onto `--out`, so an `--out` that
  // is the run directory makes them the same file and the pass overwrites the
  // corpus it is reading -- destroying the window's original policyTarget
  // column, in place, with no copy anywhere. Verified in review against
  // `--out runs/h2`: the source shard's hash changed.
  const outAbs = path.resolve(args.out);
  const runAbs = path.resolve(window.runDir);
  const inside = path.relative(runAbs, outAbs);
  if (inside === '' || (!inside.startsWith('..') && !path.isAbsolute(inside))) {
    throw new ReanalyseError('G-OUT',
      `--out ${outAbs} is inside the run directory ${runAbs}. Output paths are source ` +
      'paths rebased onto --out, so this would rewrite the source shards in place and ' +
      'destroy the window this pass is reading. Write to a sibling directory.');
  }

  if (args.merge) { mergeManifests(args.out, window); return; }

  // One slice of the window per worker.
  //
  // Stride by index to distribute variable-size shards across processes.
  // Each worker writes its OWN manifest: one path shared by 48 writers is 48
  // racing renames, and the last one to finish would be the only one recorded.
  if (!(Number.isInteger(args.workers) && args.workers >= 1)) {
    throw new Error(`--workers must be a positive integer, got ${args.workers}`);
  }
  if (!(Number.isInteger(args.worker) && args.worker >= 0 && args.worker < args.workers)) {
    throw new Error(`--worker must be in [0, ${args.workers}), got ${args.worker}`);
  }
  if (args.workers > 1 && !workerWasGiven) {
    throw new Error('--workers requires an explicit --worker N in each process');
  }
  const partition = args.workers > 1
    ? window.shards.filter((_, i) => i % args.workers === args.worker)
    : window.shards;
  const selected = args['limit-shards'] > 0
    ? partition.slice(0, args['limit-shards'])
    : partition;
  if (args.workers > 1) {
    console.log(`[reanalyse] worker ${args.worker} of ${args.workers}: `
      + `${selected.length} of ${window.shards.length} shards`);
  }
  const manifestName = args.workers > 1
    ? `reanalyse-manifest-${String(args.worker).padStart(3, '0')}.json`
    : 'reanalyse-manifest.json';

  // The window rule lists `.jsonl` shards too -- they are still legitimate
  // training input from before the binary cutover, and a `.jsonl` whose `.bin`
  // twin exists has already been dropped by the dedup rule above. What is left
  // is a shard this pass cannot read. Named here rather than discovered as a
  // bad magic number 40 minutes in.
  const legacy = selected.filter((f) => f.endsWith('.jsonl'));
  if (legacy.length > 0) {
    throw new ReanalyseError('G-FORMAT',
      `${legacy.length} shard(s) in the window are legacy .jsonl and cannot be relabelled ` +
      `by the binary reader: ${legacy.slice(0, 3).join(', ')}${legacy.length > 3 ? ' ...' : ''}. ` +
      'The h2 window is post-cutover and has none; a window that does needs those ' +
      'iterations converted or excluded deliberately, not skipped quietly.');
  }

  // The checkpoint's own identity, so a corpus can be traced to the net that
  // labelled it.
  const manifestPath = path.join(args.checkpoint, 'weights.manifest.json');
  if (!existsSync(manifestPath)) {
    throw new ReanalyseError('G-CHECKPOINT', `${manifestPath} is missing`);
  }
  const checkpointManifest = JSON.parse(readFileSync(manifestPath, 'utf8'));

  let wasm;
  let memory;
  let evaluate;
  let searchBackend;
  let engineBuild = null;
  let evaluator = null;
  // The evaluator's IDENTITY, structured, because it goes into the parameter
  // hash. It used to be formatted into a display string and then thrown away,
  // so a rerun against a different checkpoint's ONNX -- or a server that had
  // hot-reloaded a new model -- resumed the first run's labels wholesale.
  let evaluatorIdentity = null;
  let closeEvaluator = () => {};
  // Set only on the gpu-server branch: the client's own record of every model
  // version that answered, and the version this run pinned.
  let remoteStats = null;
  let pinnedModelVersion = null;
  if (SEARCH_BACKEND) {
    const mod = await import(pathToFileURL(path.resolve(SEARCH_BACKEND)).href);
    const backend = await mod.createBackend({ config, engine, slots: args.slots });
    ({ wasm, memory, evaluate } = backend);
    assertLayoutAgrees(wasm, engine, config);
    assertImprovedPolicyAvailable(wasm);
    searchBackend = SEARCH_BACKEND;
    evaluator = backend.label ?? 'search-module';
    evaluatorIdentity = { kind: 'search-module', module: SEARCH_BACKEND, label: evaluator };
    // A backend that names the net it serves gets the same treatment the GPU
    // server does. Written as a capability rather than a branch on `kind` so
    // the model-version guards are exercised by whatever supplies the pieces,
    // instead of being reachable only down a path that needs a live server.
    if (backend.stats && backend.modelVersion) {
      remoteStats = backend.stats;
      pinnedModelVersion = backend.modelVersion;
      evaluatorIdentity = { ...evaluatorIdentity, modelVersion: backend.modelVersion, versionPinned: true };
    }
  } else {
    const loaded = await loadWasm(repoRoot);
    wasm = loaded.wasm;
    memory = loaded.memory;
    assertLayoutAgrees(wasm, engine, config);
    assertImprovedPolicyAvailable(wasm);
    engineBuild = loaded.build;
    searchBackend = 'wasm';
    if (INFERENCE_URL) {
      const pinned = await createPinnedRemote({
        url: INFERENCE_URL, featureLen: engine.featureLength(config)
      });
      remoteStats = pinned.stats;
      pinnedModelVersion = pinned.modelVersion;
      evaluate = pinned.evaluate;
      closeEvaluator = pinned.close;
      evaluator = `gpu-server(${INFERENCE_URL}) model=${pinned.modelVersion}`;
      evaluatorIdentity = pinned.identity;
    } else {
      const { createBatchedOnnx } = await import('./batched-selfplay.mjs');
      const modelPath = path.join(args.checkpoint, 'model.onnx');
      if (!existsSync(modelPath)) {
        throw new ReanalyseError('G-CHECKPOINT',
          `${modelPath} is missing: the in-worker path evaluates ONNX, the same arrangement ` +
          'batched-selfplay uses. Export it with distributed/export-onnx.py, or set ' +
          'QZ_INFERENCE_URL to evaluate on the GPU server instead.');
      }
      const onnx = await createBatchedOnnx({ modelPath, maxBatch: args.slots });
      evaluate = onnx.run;
      closeEvaluator = () => onnx.close();
      // The MODEL, hashed -- not `weights.manifest.json`, which is a sibling
      // description of the checkpoint and not the bytes the network runs.
      const modelSha256 = fileHash(modelPath);
      evaluator = `local-onnx(${modelPath}@${modelSha256})`;
      evaluatorIdentity = { kind: 'local-onnx', model: modelPath, modelSha256 };
    }
  }
  const search = createWasmSearcher({
    wasm, memory, evaluate, slots: args.slots, config,
    featureLen: engine.featureLength(config), policyLen: engine.policySize(config)
  });

  console.log(`[reanalyse] engine ${engineBuild ? engineBuild.wasmSha256 : searchBackend}`
    + `  target ${POLICY_TARGET}  schema ${args.schema}`
    + `  repetition ${args.schema === 'v2' ? 'carried' : REPETITION_RULE}  sims ${sims}`);
  console.log(`[reanalyse] evaluator ${evaluator}`);

  const totals = {
    shards: 0, records: 0, rootFreshRoots: 0, fabricatedWindowRoots: 0,
    rootRevisitRoots: 0, synthesisWouldHaveBeenWrong: 0, simsUsed: 0, skipped: 0
  };
  const perShard = [];
  const runParams = {
    policyTarget: POLICY_TARGET,
    // WHICH STATE the search started from, and therefore as label-defining as
    // the budget or the net. A v1 pass and a v2 pass over the same positions
    // produce different targets wherever a repetition is in reach, so resume
    // must not carry one across into the other.
    schema: args.schema,
    repetitionRule: args.schema === 'v2' ? 'carried' : REPETITION_RULE,
    sims,
    considered: args.considered,
    cPuct: args.cpuct,
    checkpointManifestSha256: fileHash(manifestPath),
    engineBuild: engineBuild ? engineBuild.wasmSha256 : null,
    // The staged JS is as label-defining as the binary, and was missing.
    // `synthesizeState` builds the state the search starts FROM -- its ply scan
    // and its window choice go straight into `RootContext::from_state` and
    // therefore into every adjudication in the tree -- and `SELFPLAY_CONFIG`
    // becomes the configJson the search is constructed with. Two staged trees
    // differing only in the ply scan hashed identically before this, so the
    // second run resumed the first's labels while its manifest advertised the
    // new engine JS.
    engineJs: engine.files,
    evaluator: evaluatorIdentity,
    searchBackend
  };

  for (const inFile of selected) {
    const rel = path.relative(window.runDir, inFile);
    const outFile = path.join(args.out, rel);
    const header = peekHeader(inFile);
    const record = paramsRecord(runParams, fileHash(inFile));

    // Resume only past a shard made THIS way. The parameter hash covers every
    // input that changes the bytes, so a shard relabelled under a different
    // target, budget or checkpoint is redone rather than inherited.
    const done = args.fresh ? null : outputComplete(outFile, header.recordCount, record.hash);
    if (done) {
      totals.skipped += 1;
      // Counters carried FORWARD from the shard's own record. The manifest has
      // to describe the corpus, not this process's share of it: without this a
      // rerun that skips everything reports zero revisits over zero records and
      // erases a G-REVISIT that tripped the first time.
      for (const key of Object.keys(done.counters)) {
        if (key in totals) totals[key] += done.counters[key];
      }
      perShard.push({ ...done, resumed: true });
      continue;
    }
    // Deterministic from the record's identity, so a resumed or repeated run
    // reproduces the same Gumbel draw and therefore the same targets.
    const seedBase = Number.parseInt(sha256(Buffer.from(rel)).slice(0, 8), 16) >>> 0;
    const shardRecord = await reanalyseShard({
      inFile, outFile, engine, config, sims, considered: args.considered, cPuct: args.cpuct,
      search, seedFor: (i) => (seedBase + i) >>> 0, record, schema: args.schema,
      checkEvaluator: remoteStats
        ? () => modelVersionProblem(
          remoteStats.modelVersions, pinnedModelVersion, remoteStats.calls)
        : null
    });
    totals.shards += 1;
    for (const key of Object.keys(shardRecord.counters)) {
      if (key in totals) totals[key] += shardRecord.counters[key];
    }
    perShard.push(shardRecord);
    const counters = shardRecord.counters;
    console.log(`[reanalyse] ${perShard.length}/${selected.length} ${rel} ${counters.records} records `
      + `fresh=${counters.rootFreshRoots} fabricated=${counters.fabricatedWindowRoots} `
      + `revisit=${counters.rootRevisitRoots}`);
    writeManifest();
  }

  function writeManifest() {
    const roots = Math.max(1, totals.records);
    // G-REVISIT's rate is the MEASURED one: roots where the search actually came
    // back to the root position in-horizon. `fabricatedWindowCeiling` is the
    // other half of the picture and is deliberately not folded in -- it counts
    // roots that CARRY an unobservable fabricated entry, not roots that reached
    // one, so adding it would report a hazard ceiling as if it were a
    // measurement and the gate would trip on the corpus's shape rather than on
    // anything the search did.
    const revisitRate = totals.rootRevisitRoots / roots;
    const ceilingRate = totals.fabricatedWindowRoots / roots;
    const manifest = {
      tool: 'distributed/reanalyse.mjs',
      startedAt: started,
      endedAt: new Date().toISOString(),
      run: args.run,
      window: {
        iteration: args.iteration, indices: args.window,
        from: window.range.from, to: window.range.to,
        shards: window.shards.length, windowShards: window.windowShards,
        anchorShards: window.anchorShards,
        iterationsUsed: window.iterationsUsed,
        excluded: window.excluded.map((e) => ({ iteration: e.iteration, note: e.note })),
        limitShards: args['limit-shards'] || null,
        selected: selected.length
      },
      checkpoint: {
        path: args.checkpoint,
        manifestSha256: fileHash(manifestPath),
        identity: {
          version: checkpointManifest.version ?? null,
          channels: checkpointManifest.channels ?? null,
          blocks: checkpointManifest.blocks ?? null,
          planes: checkpointManifest.input?.planes ?? null
        }
      },
      sims,
      considered: args.considered,
      cPuct: args.cpuct,
      slots: args.slots,
      schema: args.schema,
      repetitionRule: args.schema === 'v2' ? 'carried' : REPETITION_RULE,
      policyTarget: POLICY_TARGET,
      searchBackend,
      engineBuild,
      engineJs: { root: engine.root, files: engine.files },
      evaluator,
      searchStats: { ...search.stats },
      // Every model version that actually answered, not the one that answered
      // first. A set with more than one entry means the corpus was labelled by
      // more than one net.
      modelVersionsServed: remoteStats ? [...remoteStats.modelVersions].sort() : null,
      pinnedModelVersion,
      // `calls` is what tells an empty served set from a run that resumed
      // everything, so the merge can apply exactly the rule this run applied.
      evaluatorStats: remoteStats ? {
        calls: remoteStats.calls,
        positions: remoteStats.positions,
        retries: remoteStats.retries,
        msPerCall: Number((Number(remoteStats.runNs) / 1e6
          / Math.max(1, remoteStats.calls)).toFixed(2)),
        maxLatencyMs: Number((Number(remoteStats.maxLatencyNs) / 1e6).toFixed(2))
      } : null,
      // Did this worker finish its slice?
      //
      // The manifest is rewritten after every shard so a killed run keeps its
      // counters, which means an ABORTED run leaves a manifest with `endedAt`
      // set and every field populated -- shaped exactly like a finished one.
      // Nothing downstream could tell them apart. This is the field that can.
      complete: totals.shards + totals.skipped === selected.length,
      selectedShards: selected.length,
      paramsHash: paramsRecord(runParams, '').hash,
      params: runParams,
      counters: {
        ...totals,
        revisitRate: Number(revisitRate.toFixed(6)),
        fabricatedWindowCeiling: Number(ceilingRate.toFixed(6)),
        revisitWarnThreshold: REVISIT_WARN_RATE,
        // THE PIVOT'S OWN VALIDATION, and the reason the counterfactual is run
        // at all: over this corpus, the fraction of roots the synthesis path
        // would have handed the search as a different state than the game was
        // actually in. Under v2 it costs a synthesis per record against a
        // 512-simulation search, so it is exact rather than sampled. Null under
        // v1, where there is nothing to compare a synthesis against.
        synthesisWrongRate: args.schema === 'v2'
          ? Number((totals.synthesisWouldHaveBeenWrong / Math.max(1, totals.records)).toFixed(6))
          : null
      },
      shards: perShard
    };
    const tmp = path.join(args.out, `${manifestName}.tmp`);
    mkdirSync(args.out, { recursive: true });
    writeFileSync(tmp, `${JSON.stringify(manifest, null, 2)}\n`);
    renameSync(tmp, path.join(args.out, manifestName));
    return manifest;
  }

  // ONE net labelled this corpus.
  //
  // The 409 pin makes a reload fail the request rather than relabel against new
  // weights, but it cannot speak for a server that stops echoing a version, and
  // a run that somehow saw two is not a corpus anyone should train on. Checked
  // before the manifest is finalised so the failure lands with the evidence in
  // it: the set is published either way.
  if (remoteStats) {
    const problem = modelVersionProblem(
      remoteStats.modelVersions, pinnedModelVersion, remoteStats.calls);
    if (problem) {
      // Manifest first, so the refusal lands with the evidence beside it.
      writeManifest();
      throw new ReanalyseError('G-MODEL',
        `${problem}. The corpus would carry labels from more than one net, and the ` +
        'manifest names only one; refusing rather than publishing an average of two.');
    }
  }
  const manifest = writeManifest();
  closeEvaluator();

  const seconds = (performance.now() - t0) / 1000;
  console.log('');
  console.log(`[reanalyse] ${totals.shards} shards relabelled (${totals.skipped} resumed), `
    + `${totals.records} records in ${seconds.toFixed(1)}s`);
  // THROUGHPUT, printed rather than left in the manifest, because sizing the
  // fleet's SLOTS and CPU is decided from the smoke's numbers before the fleet
  // is submitted -- and whoever reads that off a worker log should not have to
  // fetch a file to get it. `maxBatch` against `--slots` says whether the batch
  // ever filled; ms/call against leaves/s says whether the evaluator or the
  // tree is the bound.
  const st = search.stats;
  console.log(`[reanalyse] search: ${st.searches} searches, ${st.leaves} leaves, `
    + `${st.steps} batched steps, maxBatch ${st.maxBatch}/${args.slots}, `
    + `${(st.leaves / Math.max(0.001, seconds)).toFixed(0)} leaves/s, `
    + `${(seconds / Math.max(1, totals.records)).toFixed(3)} s/record`);
  if (remoteStats) {
    console.log(`[reanalyse] evaluator: ${remoteStats.calls} calls, `
      + `${remoteStats.positions} positions, `
      + `${(Number(remoteStats.runNs) / 1e6 / Math.max(1, remoteStats.calls)).toFixed(2)} ms/call, `
      + `max ${(Number(remoteStats.maxLatencyNs) / 1e6).toFixed(1)} ms, `
      + `${remoteStats.retries} retries, model ${[...remoteStats.modelVersions].join(',') || '(none)'}`);
  }
  const rate = manifest.counters.revisitRate;
  if (args.schema === 'v2') {
    // G-REVISIT is not a gate here and the readout says so. Under v1 it measured
    // the search walking back into a root whose count the pipeline had INVENTED,
    // and 7.573% of that was what stopped the fleet. Under v2 the count is the
    // one the game had, so a revisit is the search discovering a repetition that
    // is really there -- which is the search working. The number is still
    // reported, because a large change in it between passes is worth seeing.
    console.log(`[reanalyse] repetition carried: every root started from the state the game `
      + `was in; ${totals.rootRevisitRoots} roots (${(rate * 100).toFixed(3)}%) were re-entered `
      + 'in-horizon and were handled EXACTLY, where a synthesized window would have guessed');
    // The counterfactual, which is the pivot's own validation.
    const wrong = totals.synthesisWouldHaveBeenWrong;
    const wrongRate = manifest.counters.synthesisWrongRate;
    console.log(`[reanalyse] SYNTHESIS COUNTERFACTUAL: ${wrong} of ${totals.records} records `
      + `(${(wrongRate * 100).toFixed(3)}%) would have been handed to the search as a `
      + 'DIFFERENT state by the v1 path -- wrong ply, wrong root repetition count, a window '
      + 'entry for a position that never occurred, or no state at all. That is the number '
      + 'this schema change bought.');
  } else {
    console.log(`[reanalyse] repetition ${REPETITION_RULE}: ${totals.rootFreshRoots} roots got a `
      + `root-only window, ${totals.fabricatedWindowRoots} could not (the engine refuses one for `
      + 'a wall-free board, or when the rival has spent no wall)');
    console.log(`[reanalyse] G-REVISIT: ${totals.rootRevisitRoots} roots the search came back to `
      + `in-horizon = ${(rate * 100).toFixed(3)}% (ceiling on the unobservable half: `
      + `${(manifest.counters.fabricatedWindowCeiling * 100).toFixed(3)}%)`);
    if (rate > REVISIT_WARN_RATE) {
      console.log(`WARNING: G-REVISIT rate ${(rate * 100).toFixed(3)}% is above the `
        + `pre-authorised ${(REVISIT_WARN_RATE * 100).toFixed(0)}% threshold. The plan's pivot to `
        + 'the schema path (REANALYSE-PLAN option b) is pre-authorised; this pass does not '
        + 'take it, it reports the number.');
    }
  }
  console.log(`[reanalyse] manifest ${path.join(args.out, manifestName)}`);
}

/**
 * Was this file run, or imported?
 *
 * argv[1] is resolved through realpath before comparing: Node reports
 * `import.meta.url` for the entry point with symlinks already resolved, so the
 * naive form silently never matches through a symlinked staging root and the
 * worker exits 0 having done nothing.
 *
 * And it is guarded, because argv[1] is not always a path. Imported from
 * `node -e` -- which is how the check suite reaches `readSidecar` and
 * `peekHeader` -- it is whatever the caller passed, and an unguarded
 * `realpathSync` throws ENOENT out of a module that was only ever being read
 * for its exports.
 */
function runningAsEntryPoint() {
  try {
    return import.meta.url === pathToFileURL(realpathSync(process.argv[1])).href;
  } catch { return false; }
}

if (runningAsEntryPoint()) await main();
