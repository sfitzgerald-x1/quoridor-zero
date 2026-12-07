// B1 probe (i): are the records in the wasm buffer game-contiguous and in ply order,
// and is the per-game segmentation derivable from what the boundary already returns?
//
//   node distributed/shard-order-probe.mjs [--games 6] [--sims 8]
//
// Unlike the JS-only plane-decode test, this needs a BUILT engine: the engine build must
// carry rust/target/wasm-candidate/release, the same artefact `batched-selfplay.mjs`
// loads. Point it at a staging root and it re-measures whatever engine actually generates
// the corpus -- which is the point, because the local answer below is only about the
// build it ran on.
//
// WALL-PHASE-PLAN.md section 4 pre-registers this as one of the two probes B1's JS
// derivation is contingent on. The aux targets are per-GAME facts (final wall map, final
// margin, plies to end) stamped onto per-RECORD rows, so a writer that cannot say which
// records belong to which game cannot write them at all -- and a writer that gets it
// SILENTLY wrong ships a sidecar in which every record wears its neighbour's label,
// which trains fine and is worthless.
//
// Runs with a stub evaluator: uniform over the legal mask, value 0. No ONNX, no GPU, no
// weights. The record ORDER is a property of the engine's record sink and does not
// depend on what the network said, so the cheapest evaluator that keeps the games legal
// is the right one here.
//
// The falsifiability trap this probe is built around: if every game got the same opening
// length, "records = pliesPlayed - openingLength" and "records = pliesPlayed - k" would
// both pass, and only the first is the rule. So the openings below are deliberately of
// DIFFERENT lengths -- and, the sharper version of the same trap, the rival rule is
// falsified per RECORD rather than on the total, because a constant offset equal to the
// mean opening length reproduces the total exactly while cutting every boundary wrong.
// That case is not hypothetical: it is what six games hid and thirty games showed.
import { repoRoot } from '../paths.mjs';
import { readFileSync } from 'node:fs';

const ENGINE_ROOT = repoRoot;

const args = {};
for (let i = 2; i < process.argv.length; i += 2) args[process.argv[i].replace(/^--/, '')] = process.argv[i + 1];
const GAMES = Number(args.games ?? 6);
const SIMS = Number(args.sims ?? 8);
const SEED_BASE = Number(args['seed-base'] ?? 4242);

const eng = await import('../../js/normal-duel-engine.mjs');
const enc = await import('../../js/normal-duel-nn-encoding.mjs');
const { createLcg32 } = await import('../../js/lcg32.mjs');

const CONFIG = {
  ruleset: 'normal-duel-v1', rows: 9, columns: 9,
  start: { A: { r: 8, c: 4 }, B: { r: 0, c: 4 } },
  goalRows: { A: 0, B: 8 }, initialStock: { A: 10, B: 10 },
  jumpRule: 'permissive-adjacent-exit-v1', repetitionThreshold: 3, plyCap: 200,
  firstPlayer: 'A',
};
const checked = eng.validateConfig(CONFIG);

let failures = 0;
const check = (label, got, want) => {
  if (JSON.stringify(got) !== JSON.stringify(want)) {
    console.log(`FAIL ${label}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`);
    failures += 1;
  } else console.log(`ok   ${label}`);
};

// --- the wasm, loaded the way the shard worker loads it --------------------------------
// Deliberately a local copy of `batched-selfplay.mjs`'s loader rather than an import of
// it: importing that module reads a dozen env knobs at load time, and this probe must not
// be able to change what the shard worker does or fail because of how it is configured.
async function loadWasm(root) {
  const rel = `${root}/rust/target/wasm-candidate/release`;
  const bytes = readFileSync(`${rel}/normal-duel-wasm_bg.wasm`);
  const wasm = await import(`${rel}/normal-duel-wasm.mjs`);
  const instance = await wasm.default({ module_or_path: bytes });
  const memory = instance.memory ?? wasm.__wasm?.memory ?? wasm.memory;
  if (!(memory instanceof WebAssembly.Memory)) {
    throw new Error('wasm memory not reachable — cannot guard against heap growth');
  }
  return { wasm, memory };
}
const { wasm, memory } = await loadWasm(ENGINE_ROOT);
const layout = JSON.parse(wasm.normalDuelSelfPlayLayout());
console.log(`     engine layout: ${JSON.stringify(layout)}`);
const POLICY = layout.policy;
const FEATURES = layout.features;
const STRIDE = layout.recordFloats;
const META_FIELDS = layout.metaFields ?? 0;
const STATE_FIELDS = layout.stateFields ?? 0;

// --- engine-generated openings, of DIFFERENT lengths -----------------------------------
// Not hand-written action codes: an opening is a prefix of a real game, so it has to be
// produced by applying legal actions to the engine's own initial state. The lengths vary
// so that a rule keyed on the opening can be told apart from a constant offset.
function makeOpenings(n, seed) {
  const random = createLcg32(seed);
  const openings = [];
  for (let g = 0; g < n; g += 1) {
    const want = 1 + (g % 5);        // 1..5 plies, cycling
    let state = eng.createInitialState(checked);
    const codes = [];
    for (let i = 0; i < want; i += 1) {
      const legal = eng.legalActionCodes(checked, state);
      const code = legal[random() % legal.length];
      codes.push(code);
      state = eng.applyAction(checked, state, eng.decodeAction(checked, code));
      if (state.outcome.kind !== 'ongoing') break;   // never happens this early; not assumed
    }
    openings.push(codes);
  }
  return openings;
}

/**
 * Play one batch to completion against the stub and hand back everything the boundary
 * exposes about it.
 *
 * Every typed array is rebuilt from `memory.buffer` after every call into wasm. A grown
 * heap detaches an old view and it reads as zeros rather than throwing, so a hoisted view
 * here would not crash the probe -- it would make the probe report a clean segmentation
 * of a buffer full of nothing.
 */
async function runBatch(openings, plyCap) {
  const options = {
    games: openings.length, simulations: SIMS, maxConsidered: 8, cPuct: 1.4,
    exploration: 'visitTemperature', temperature: 1.0, temperatureMoves: 8,
    plyCap, seedBase: SEED_BASE >>> 0, openings
  };
  const batch = new wasm.NormalDuelSelfPlayBatch(JSON.stringify(checked), JSON.stringify(options));
  const views = () => ({
    features: new Float32Array(memory.buffer, batch.featuresPtr(), batch.featuresLen()),
    legal: new Float32Array(memory.buffer, batch.legalMaskPtr(), batch.policyLen()),
    policy: new Float32Array(memory.buffer, batch.policyPtr(), batch.policyLen()),
    value: new Float32Array(memory.buffer, batch.valuePtr(), batch.valueLen())
  });
  for (;;) {
    const n = batch.collect();
    if (n === 0) break;
    const { legal, policy, value } = views();
    for (let slot = 0; slot < n; slot += 1) {
      const base = slot * POLICY;
      let legalCount = 0;
      for (let i = 0; i < POLICY; i += 1) if (legal[base + i] > 0) legalCount += 1;
      for (let i = 0; i < POLICY; i += 1) {
        policy[base + i] = legal[base + i] > 0 ? 1 / legalCount : 0;
      }
      value[slot] = 0;
    }
    batch.submit(n);
  }
  const count = batch.takeRecords();
  const records = new Float32Array(memory.buffer, batch.recordsPtr(), batch.recordsLen()).slice();
  const meta = META_FIELDS > 0
    ? new Int32Array(memory.buffer, batch.recordMetaPtr(), batch.recordMetaLen()).slice()
    : new Int32Array(0);
  return { count, records, meta, outcomes: Array.from(batch.outcomes()), plies: Array.from(batch.pliesPlayed()) };
}

// ======================================================================================
// Batch 1: normal games, mixed opening lengths.
// ======================================================================================
const openings = makeOpenings(GAMES, 90210);
const openingLens = openings.map((o) => o.length);
console.log(`     openings (plies): ${openingLens.join(', ')}`);
check('the openings have DIFFERENT lengths (or a constant-offset rule is untestable)',
  new Set(openingLens).size > 1, true);

const run = await runBatch(openings, checked.plyCap);
console.log(`     records=${run.count} outcomes=${JSON.stringify(run.outcomes)} pliesPlayed=${JSON.stringify(run.plies)}`);

// --- 1. THE CANDIDATE RULE, from pliesPlayed() and the openings alone -------------------
// This is the derivation B1 would actually ship, using only what section 4 says the
// boundary exposes: absolute plies per game, minus the forced opening the DRIVER chose
// and therefore already knows the length of.
const derived = run.plies.map((p, g) => p - openingLens[g]);
const offsets = derived.reduce((acc, n) => (acc.push(acc[acc.length - 1] + n), acc), [0]);
check('sum of (pliesPlayed - openingLength) equals the record count',
  offsets[offsets.length - 1], run.count);
check('every derived segment length is a positive integer',
  derived.every((n) => Number.isInteger(n) && n > 0), true);

// --- 2. ground truth from the record META buffer ----------------------------------------
// The plan's mechanism note says the boundary exposes "only takeRecords/outcomes()/
// pliesPlayed()". It does not: `normalDuelSelfPlayLayout()` advertises `metaFields`, and
// `recordMetaPtr()/recordMetaLen()` hand over that many int32 per record. Fields are
// (gameIndex, ply, turnIsB, actionCode) -- i.e. the segmentation is not merely derivable,
// it is PUBLISHED. This section is what turns that from a code reading into a measurement.
check('the layout advertises a per-record meta block', META_FIELDS, 4);
if (META_FIELDS === 4) {
  check('the meta buffer is parallel to the records', run.meta.length, run.count * 4);
  const gameOf = (i) => run.meta[i * 4];
  const plyOf = (i) => run.meta[i * 4 + 1];
  const turnIsB = (i) => run.meta[i * 4 + 2];
  const actionOf = (i) => run.meta[i * 4 + 3];

  // Contiguity: the game index must be non-decreasing across the whole buffer, and each
  // game's block must be exactly where the derived offsets say it is.
  let nonDecreasing = true;
  for (let i = 1; i < run.count; i += 1) if (gameOf(i) < gameOf(i - 1)) nonDecreasing = false;
  check('record game indices are non-decreasing (the buffer is game-contiguous)', nonDecreasing, true);

  let boundaryMismatch = 0, plyMismatch = 0, turnMismatch = 0;
  for (let g = 0; g < GAMES; g += 1) {
    for (let i = offsets[g]; i < offsets[g + 1]; i += 1) {
      if (gameOf(i) !== g) boundaryMismatch += 1;
      // Ply within a game runs openingLength, +1, +1, ... with no gaps: the opening's
      // plies are played before any record exists, so the first record's ply is the
      // opening's length and not zero.
      if (plyOf(i) !== openingLens[g] + (i - offsets[g])) plyMismatch += 1;
      // Turn alternates with absolute ply parity (A moves on even plies).
      if (turnIsB(i) !== (plyOf(i) % 2 === 1 ? 1 : 0)) turnMismatch += 1;
    }
  }
  check('the derived segmentation matches the meta game index on every record', boundaryMismatch, 0);
  check('ply within a segment is openingLength + i, strictly consecutive', plyMismatch, 0);
  check('the recorded mover alternates with absolute ply parity', turnMismatch, 0);
  check('the last record of the last game is at ply pliesPlayed-1',
    plyOf(run.count - 1), run.plies[GAMES - 1] - 1);

  // THE FALSIFIER, and the reason it is here rather than beside the sum above.
  //
  // A first draft asserted only that no constant offset reproduces the record COUNT. That
  // passed at six games and failed at thirty -- because openings cycling 1..5 average
  // exactly 3, so subtracting 3 from every game gives the identical total while cutting
  // every boundary in the wrong place. The aggregate sum is therefore NOT a validation of
  // the segmentation: a writer that checked only the total would ship a sidecar in which
  // most records wear a neighbouring game's aux targets, and the file would still add up.
  // What separates the rules is per-record agreement with the meta game index.
  {
    const misassign = (lens) => {
      const off = lens.reduce((acc, n) => (acc.push(acc[acc.length - 1] + n), acc), [0]);
      if (off[off.length - 1] !== run.count) return null;   // does not even span the buffer
      let wrong = 0;
      for (let g = 0; g < GAMES; g += 1) {
        for (let i = off[g]; i < off[g + 1]; i += 1) if (gameOf(i) !== g) wrong += 1;
      }
      return wrong;
    };
    const rivals = [];
    for (let k = 0; k <= Math.min(...run.plies); k += 1) {
      if (openingLens.every((n) => n === k)) continue;      // that IS the rule, not a rival
      const wrong = misassign(run.plies.map((p) => p - k));
      if (wrong !== null) rivals.push({ k, wrong });
    }
    check('the true rule misassigns no record', misassign(derived), 0);
    check('every constant-offset rival that matches the total still misassigns records',
      rivals.filter((r) => r.wrong === 0).length, 0);
    console.log(`     (constant-offset rivals matching the total: ` +
      `${rivals.map((r) => `k=${r.k} misassigns ${r.wrong}`).join(', ') || 'none'})`);
  }

  // --- 3. the full JS replay: does the record stream reconstruct the whole game? --------
  // This is the check B1 actually needs. If the driver can replay every game in JS from
  // the initial state -- opening codes it already has, then the meta action codes -- it
  // owns every position INCLUDING the terminal one, which is the only place the final
  // wall map and the final margin live. The replay is verified against the records rather
  // than trusted: each replayed state's encoding must equal the record's feature block
  // float for float, so a replay that drifted one action would be caught at that ply, not
  // at the end.
  let featureMismatches = 0, illegalReplays = 0, worstDelta = 0;
  const finals = [];
  for (let g = 0; g < GAMES; g += 1) {
    let state = eng.createInitialState(checked);
    for (const code of openings[g]) state = eng.applyAction(checked, state, eng.decodeAction(checked, code));
    for (let i = offsets[g]; i < offsets[g + 1]; i += 1) {
      const want = enc.encodeState(checked, state);
      // STRIDE is the ENGINE's recordFloats, never the four-field sum. A v2 engine's
      // record is three floats wider, and walking at the v1 stride would compare each
      // record against a window sliding three floats further into the buffer per row --
      // which starts out matching and drifts, so it would look like a late-game bug.
      const base = i * STRIDE;
      for (let j = 0; j < FEATURES; j += 1) {
        const delta = Math.abs(run.records[base + j] - want[j]);
        if (delta !== 0) { featureMismatches += 1; worstDelta = Math.max(worstDelta, delta); }
      }
      const code = actionOf(i);
      if (!eng.legalActionCodes(checked, state).includes(code)) { illegalReplays += 1; break; }
      state = eng.applyAction(checked, state, eng.decodeAction(checked, code));
    }
    finals.push(state);
  }
  check('every record feature block equals the JS re-encoding of the replayed state', featureMismatches, 0);
  if (worstDelta > 0) console.log(`     worst feature delta: ${worstDelta}`);
  check('every replayed action was legal at the state it was played from', illegalReplays, 0);

  // The replay's endpoint must be the game the engine actually played.
  const replayPlies = finals.map((s) => s.ply);
  check('the replayed final ply equals pliesPlayed() for every game', replayPlies, run.plies);
  const replayOutcome = finals.map((s) => (s.outcome.kind === 'win'
    ? (s.outcome.winner === 'A' ? 1 : -1)
    : s.outcome.kind === 'draw' ? 0 : 2));
  check('the replayed final outcome equals outcomes() for every game', replayOutcome, run.outcomes);

  // --- 4. the three aux targets, computed off the replayed terminal states --------------
  // Reported, not just asserted: this is the deliverable the probe exists to size.
  for (let g = 0; g < Math.min(GAMES, 3); g += 1) {
    const final = finals[g];
    const walls = final.position.walls.length;
    const first = offsets[g];
    console.log(`     game ${g}: outcome=${run.outcomes[g]} finalPly=${final.ply} ` +
      `wallsOnBoard=${walls} pliesToEnd(record0)=${final.ply - plyOf(first)}`);
  }

  // --- 4b. the same replay WITHOUT the meta block -----------------------------------------
  // The fallback path, in case a staged engine's layout ever reports no `metaFields`: the
  // action played at record i is the unique legal action whose successor encodes to record
  // i+1's feature block. Recovered here and checked against the meta action code, so the
  // fallback is measured rather than assumed.
  //
  // It stops one action short by construction. There is no record i+1 for a game's LAST
  // ply, so the action that ENDED the game is the one thing this cannot see -- which is
  // exactly the action the final wall map and the final margin depend on. Section 4c is
  // about whether that matters.
  {
    // Bounded to a few games on purpose. Recovery is O(legal actions) re-encodings per
    // ply -- ~60 BFS-bearing encodings for every one of ~55 plies -- so running it over a
    // whole batch turns a 15-second probe into a multi-minute one and measures nothing the
    // first few games did not already settle. The main segmentation result above runs over
    // every game.
    const RECOVERY_GAMES = Math.min(GAMES, Number(args['recovery-games'] ?? 4));
    let recovered = 0, ambiguous = 0, wrong = 0, unrecoverable = 0;
    for (let g = 0; g < RECOVERY_GAMES; g += 1) {
      let state = eng.createInitialState(checked);
      for (const code of openings[g]) state = eng.applyAction(checked, state, eng.decodeAction(checked, code));
      for (let i = offsets[g]; i < offsets[g + 1]; i += 1) {
        if (i === offsets[g + 1] - 1) { unrecoverable += 1; break; }
        const nextBase = (i + 1) * STRIDE;
        const matches = [];
        for (const code of eng.legalActionCodes(checked, state)) {
          const child = eng.applyAction(checked, state, eng.decodeAction(checked, code));
          if (child.outcome.kind !== 'ongoing') continue;   // a terminal child writes no record
          const encoded = enc.encodeState(checked, child);
          let same = true;
          for (let j = 0; j < FEATURES && same; j += 1) if (encoded[j] !== run.records[nextBase + j]) same = false;
          if (same) matches.push(code);
        }
        if (matches.length !== 1) { ambiguous += 1; break; }
        if (matches[0] !== actionOf(i)) { wrong += 1; break; }
        recovered += 1;
        state = eng.applyAction(checked, state, eng.decodeAction(checked, matches[0]));
      }
    }
    check('every non-final action is recoverable from the next record alone', ambiguous, 0);
    check('the recovered action always equals the meta action code', wrong, 0);
    check('exactly one action per game is NOT recoverable this way (the final one)',
      unrecoverable, RECOVERY_GAMES);
    console.log(`     (${recovered} actions recovered from features alone over ${RECOVERY_GAMES} games, ` +
      `${unrecoverable} final actions unseen)`);
  }

  // --- 4c. is the FINAL position pinned without the final action? -------------------------
  // The question 4b leaves open. Enumerate every legal action at a game's last recorded
  // state that would produce the outcome `outcomes()` reports at the ply `pliesPlayed()`
  // reports, and ask whether they all agree on the two targets that are functions of the
  // terminal position. If they do, B1 needs no action code at all; if they disagree, the
  // action code (or a terminal-state accessor) is load-bearing.
  {
    const distance = (position, player) => {
      const goal = checked.goalRows[player];
      const from = position.pawns[player];
      const seen = new Set([`${from.r},${from.c}`]);
      let frontier = [from], d = 0;
      while (frontier.length > 0) {
        const next = [];
        for (const cur of frontier) {
          if (cur.r === goal) return d;
          for (const [dr, dc] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
            const to = { r: cur.r + dr, c: cur.c + dc };
            if (to.r < 0 || to.r >= checked.rows || to.c < 0 || to.c >= checked.columns) continue;
            if (seen.has(`${to.r},${to.c}`)) continue;
            if (eng.edgeBlocked(checked, cur, to, position.walls)) continue;
            seen.add(`${to.r},${to.c}`); next.push(to);
          }
        }
        frontier = next; d += 1;
      }
      return null;
    };
    const targets = (state) => JSON.stringify({
      wallMap: [...state.position.walls].sort(),
      margin: distance(state.position, 'A') - distance(state.position, 'B')
    });

    let splitGames = 0, candidateTotal = 0, trueActionMissing = 0;
    const examples = [];
    for (let g = 0; g < GAMES; g += 1) {
      // Rebuild the last recorded state: replay all but the final action.
      let state = eng.createInitialState(checked);
      for (const code of openings[g]) state = eng.applyAction(checked, state, eng.decodeAction(checked, code));
      for (let i = offsets[g]; i < offsets[g + 1] - 1; i += 1) {
        state = eng.applyAction(checked, state, eng.decodeAction(checked, actionOf(i)));
      }
      const seenTargets = new Set();
      const codes = [];
      for (const code of eng.legalActionCodes(checked, state)) {
        const child = eng.applyAction(checked, state, eng.decodeAction(checked, code));
        const kind = child.outcome.kind === 'win' ? (child.outcome.winner === 'A' ? 1 : -1)
          : child.outcome.kind === 'draw' ? 0 : 2;
        if (kind !== run.outcomes[g] || child.ply !== run.plies[g]) continue;
        codes.push(code);
        seenTargets.add(targets(child));
      }
      candidateTotal += codes.length;
      const trueFinal = actionOf(offsets[g + 1] - 1);
      if (!codes.includes(trueFinal)) trueActionMissing += 1;
      if (seenTargets.size > 1) {
        splitGames += 1;
        if (examples.length < 2) {
          examples.push(`game ${g} (outcome ${run.outcomes[g]}, ply ${run.plies[g]}): ` +
            `${codes.length} candidate finals ${JSON.stringify(codes)}, ` +
            `${seenTargets.size} distinct (wallMap, margin) pairs; played ${trueFinal}`);
        }
      }
    }
    // The invariant: the filter must never exclude the action that was actually played.
    check('the played final action is always among the outcome-and-ply candidates', trueActionMissing, 0);
    // The MEASUREMENT, and it is the one that decides the fallback. If this is ever
    // non-zero, "infer the last move from outcome + ply" is not a derivation -- it is a
    // coin flip on those games, and the aux targets need the action code (recordMeta
    // field 3) or a terminal-state accessor. Reported rather than asserted to zero: a
    // small run that happens to see no ambiguity must not be readable as proof there is
    // none.
    console.log(`     final-position determinacy WITHOUT the action code: ` +
      `${candidateTotal} candidates across ${GAMES} games, ${splitGames} game(s) ambiguous ` +
      `(${(100 * splitGames / GAMES).toFixed(1)}%)`);
    for (const line of examples) console.log(`       ${line}`);
  }
}

// --- 4d. a v2 engine states the ply in the record itself ---------------------------------
// Inert against the v1 engine this probe was measured on, and the point of it: when a
// staged engine reports `stateFields`, the record's own `ply` column is a SECOND statement
// of the segmentation, so the derived boundaries can be cross-checked per record instead
// of only in aggregate. That is what makes the sidecar safe to write against an engine
// nobody re-probed.
if (STATE_FIELDS > 0) {
  const plyColumn = (i) => run.records[i * STRIDE + FEATURES + 2 * POLICY + 1];
  let mismatched = 0;
  for (let g = 0; g < GAMES; g += 1) {
    for (let i = offsets[g]; i < offsets[g + 1]; i += 1) {
      if (plyColumn(i) !== openingLens[g] + (i - offsets[g])) mismatched += 1;
    }
  }
  check('the v2 in-record ply column agrees with the derived segmentation', mismatched, 0);
} else {
  console.log('     (engine reports no stateFields: v1 records, no in-record ply column to cross-check)');
}

// --- 5. z is a per-GAME constant, which segments the buffer WITHOUT the meta block -------
// The independent check. `z` is stamped once per game in `finish()` from that game's
// outcome, flipped by the recorded mover, so within a segment it alternates between
// +1/-1 (a win) or is 0 throughout (draw/ongoing). A segmentation that cut a game in the
// wrong place would put a boundary inside a constant-magnitude run.
{
  const zAt = (i) => run.records[i * STRIDE + FEATURES + 2 * POLICY];
  let wrongZ = 0;
  for (let g = 0; g < GAMES; g += 1) {
    for (let i = offsets[g]; i < offsets[g + 1]; i += 1) {
      const moverIsA = (openingLens[g] + (i - offsets[g])) % 2 === 0;
      const want = run.outcomes[g] === 1 ? (moverIsA ? 1 : -1)
        : run.outcomes[g] === -1 ? (moverIsA ? -1 : 1) : 0;
      if (zAt(i) !== want) wrongZ += 1;
    }
  }
  check('z on every record matches its segment\'s outcome and its mover', wrongZ, 0);
}

// --- 6. ply-cap truncation: the `ongoing` case the plan gives weight 0 --------------------
// Forced, not waited for. Section 4 says a truncated game is written as `ongoing` and its
// records get aux weight 0, so the segmentation rule has to hold for those games too --
// and a truncated game is exactly the one whose "final position" is not a game ending.
{
  const CAP = Math.max(...openingLens) + 6;
  const truncated = await runBatch(openings, CAP);
  const derivedT = truncated.plies.map((p, g) => p - openingLens[g]);
  const sum = derivedT.reduce((a, b) => a + b, 0);
  console.log(`     plyCap=${CAP}: records=${truncated.count} outcomes=${JSON.stringify(truncated.outcomes)} ` +
    `pliesPlayed=${JSON.stringify(truncated.plies)}`);
  check('at least one game was truncated to `ongoing` (2)', truncated.outcomes.includes(2), true);
  check('the same rule reproduces the record count under truncation', sum, truncated.count);
  if (META_FIELDS === 4) {
    const offT = derivedT.reduce((acc, n) => (acc.push(acc[acc.length - 1] + n), acc), [0]);
    let bad = 0;
    for (let g = 0; g < GAMES; g += 1) {
      for (let i = offT[g]; i < offT[g + 1]; i += 1) if (truncated.meta[i * 4] !== g) bad += 1;
    }
    check('truncated segmentation matches the meta game index', bad, 0);
  }
  // Every record of an ongoing game carries z = 0, which is why the plan can weight them
  // out by game rather than by row -- but z alone cannot tell a truncated game from a
  // real draw, so `outcomes()` is load-bearing for the weight-0 rule.
  const drawn = truncated.outcomes.filter((o) => o === 0).length;
  console.log(`     (draws=${drawn}, ongoing=${truncated.outcomes.filter((o) => o === 2).length}; ` +
    'z is 0 for both, so outcomes() is what separates them)');
}

console.log(failures === 0 ? '\nALL PASS' : `\n${failures} FAILURE(S)`);
process.exit(failures === 0 ? 0 : 1);
