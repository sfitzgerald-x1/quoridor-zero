// B1: the auxiliary-target sidecar, and the mutants it has to catch.
//
//   node distributed/aux-targets.test.mjs
//
// Needs a BUILT engine (rust/target/wasm-candidate/release) AND its js/ tree: the
// wasm is what generates the records and does the replay, and the JS engine is the
// AUTHORITY the writer's two pieces of arithmetic are pinned against. Production
// never imports js/ -- a self-play worker is not guaranteed to have one -- so the
// pinning lives here, where a checkout is a reasonable thing to require.
//
// Every state is engine-generated. `validateState` enforces wall/stock conservation
// (stock 0/0 REQUIRES twenty walls) and refuses touching, crossing or sealing walls,
// so a hand-built fixture is a fantasy position and would prove nothing about a
// real terminal state.
//
// What this file is really about: an aux sidecar cannot be wrong loudly. Every
// failure mode below -- a segmentation that adds up but starts each game in the
// wrong place, a margin in the opposite frame to z, a truncated game trained as if
// it had ended -- produces a file that loads, a loss that falls, and a model that
// learned the wrong thing. So the mutants are run against the PRODUCTION functions,
// not against copies of them.
import { repoRoot } from '../paths.mjs';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, existsSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import {
  readAuxTargets, auxTargetsPath, auxMarginFor, auxPliesToEnd, auxWeightOf,
  writeAuxTargets, assertAuxMatchesShardPlies, repWindowPath, readShardHeader, writeShard,
  AUX_ENTRY_FIELDS, AUXTGT_HEADER_BYTES, AUX_WALL_MAP_WORDS, SHARD_STATE_FIELDS
} from './shard-format.mjs';
import {
  decodeActionCode, wallSlot, goalDistance, computeAuxTargets, assertMarginFrameMatchesZ,
  assertAuxCapable, loadWasm, POLICY_SIZE, knobEnum } from './batched-selfplay.mjs';

const ENGINE_ROOT = repoRoot;
const selfplayModule = new URL('./batched-selfplay.mjs', import.meta.url);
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
const CELLS = checked.rows * checked.columns;

let failures = 0;
const check = (label, got, want) => {
  if (JSON.stringify(got) !== JSON.stringify(want)) {
    console.log(`FAIL ${label}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`);
    failures += 1;
  } else console.log(`ok   ${label}`);
};
const throws = (label, fn, pattern) => {
  let message = null;
  try { fn(); } catch (error) { message = error.message; }
  if (message === null) { console.log(`FAIL ${label}: did not throw`); failures += 1; return; }
  if (!pattern.test(message)) {
    console.log(`FAIL ${label}: threw "${message}", expected ${pattern}`); failures += 1; return;
  }
  console.log(`ok   ${label}`);
};

// ======================================================================================
// 1. The two pieces of arithmetic production owns, pinned against the engine.
// ======================================================================================
{
  let mismatched = 0;
  for (let code = 0; code < POLICY_SIZE; code += 1) {
    if (JSON.stringify(decodeActionCode(checked, code)) !== JSON.stringify(eng.decodeAction(checked, code))) {
      mismatched += 1;
    }
  }
  // All 209, not a sample. An H/V swap is invisible on pawn codes and on the first
  // 64 wall codes it merely relabels -- it only shows up as a wrong wall, and only
  // for half the anchors.
  check(`decodeActionCode matches the engine on all ${POLICY_SIZE} codes`, mismatched, 0);

  let slotMismatched = 0;
  for (const orientation of ['H', 'V']) {
    for (let r = 0; r < checked.rows - 1; r += 1) {
      for (let c = 0; c < checked.columns - 1; c += 1) {
        const wall = `${orientation}-${r}-${c}`;
        if (wallSlot(checked, wall) !== eng.encodeAction(checked, { kind: 'wall', wall }) - CELLS) {
          slotMismatched += 1;
        }
      }
    }
  }
  check('wallSlot matches the engine on all 128 anchors', slotMismatched, 0);
  // The map is the POLICY TAIL, which is what makes it shareable with the policy
  // head's last 128 logits. Stated as a test so a future re-ordering is loud.
  check('wall slot 0 is policy code 81', wallSlot(checked, 'H-0-0') + CELLS, 81);
  check('the last wall slot is policy code 208', wallSlot(checked, 'V-7-7') + CELLS, POLICY_SIZE - 1);
}

// ======================================================================================
// 2. goalDistance, pinned against the engine's own BFS on engine-generated positions.
// ======================================================================================
const harvest = [];
{
  const search = await import('../../js/normal-duel-gumbel-search.mjs');
  for (let g = 0; g < 6; g += 1) {
    const game = search.selfPlayGame({ config: checked, simulations: 8, maxConsidered: 6, seed: (8100 + g) >>> 0 });
    let st = eng.createInitialState(checked);
    for (const ply of game.plies) {
      harvest.push(st);
      st = eng.applyAction(checked, st, eng.decodeAction(checked, ply.actionCode));
    }
    harvest.push(st);
  }
  // The engine's own wall-aware BFS, built only from `edgeBlocked` so no wall
  // geometry is restated on this side of the comparison either.
  const engineDistance = (position, player) => {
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
  let mismatched = 0, compared = 0, maxWalls = 0;
  for (const st of harvest) {
    maxWalls = Math.max(maxWalls, st.position.walls.length);
    for (const player of ['A', 'B']) {
      const ours = goalDistance(checked, st.position.walls, st.position.pawns[player], checked.goalRows[player]);
      if (ours !== engineDistance(st.position, player)) mismatched += 1;
      compared += 1;
    }
  }
  check('goalDistance matches an edgeBlocked BFS on every harvested position', mismatched, 0);
  console.log(`     (${compared} distances over ${harvest.length} states, max walls ${maxWalls})`);
  check('the harvest reaches wall-rich positions', maxWalls >= 10, true);

  // And a third, independent statement of the same number: the encoder's
  // path-distance planes ARE the engine's BFS, for every cell.
  let planeMismatched = 0;
  for (const st of harvest.slice(0, 120)) {
    let feats;
    try { feats = enc.encodeState(checked, st); } catch { continue; }
    const mover = st.position.turn;
    const opponent = mover === 'A' ? 'B' : 'A';
    for (const [player, plane] of [[mover, 8], [opponent, 9]]) {
      const cell = st.position.pawns[player].r * checked.columns + st.position.pawns[player].c;
      const fromPlane = Math.round(feats[plane * CELLS + cell] * (CELLS - 1));
      if (goalDistance(checked, st.position.walls, st.position.pawns[player], checked.goalRows[player]) !== fromPlane) {
        planeMismatched += 1;
      }
    }
  }
  check('goalDistance matches the encoder path-distance planes at the pawn cells', planeMismatched, 0);
}

// ======================================================================================
// 3. End to end: generate a real shard, derive, write, read back.
// ======================================================================================
// A ply cap chosen to produce a MIX. Too high and every game ends naturally, so the
// truncated-game path is never taken; too low and everything is truncated, so the
// draw-versus-ongoing distinction the masking rule turns on is never exercised.
const dir = mkdtempSync(join(tmpdir(), 'qz-aux-'));
const { wasm, memory } = await loadWasm(ENGINE_ROOT);
const layout = JSON.parse(wasm.normalDuelSelfPlayLayout());
console.log(`     engine layout: ${JSON.stringify(layout)}`);

function makeOpenings(n, seed) {
  const random = createLcg32(seed);
  const openings = [];
  for (let g = 0; g < n; g += 1) {
    let state = eng.createInitialState(checked);
    const codes = [];
    // Lengths 1..5, cycling. Equal-length openings would make the derived
    // segmentation indistinguishable from a constant offset, which is the exact
    // rival section 5 has to be able to reject.
    for (let i = 0; i < 1 + (g % 5); i += 1) {
      const legal = eng.legalActionCodes(checked, state);
      const code = legal[random() % legal.length];
      codes.push(code);
      state = eng.applyAction(checked, state, eng.decodeAction(checked, code));
    }
    openings.push(codes);
  }
  return openings;
}

// FIFTEEN games, and the number is load-bearing twice over. Openings cycle 1..5, so
// fifteen makes their lengths sum to 45 and average EXACTLY 3 -- which is what gives
// the k=3 constant-offset rival in section 4 the same record total as the true
// segmentation. At twelve games the mean is 2.75, no integer rival matches the
// total, and the mutant that motivated this whole guard cannot be posed.
const GAMES = 15;
// The seeds are chosen, not arbitrary: this triple is the one from a scan that
// produces all three outcome classes in one shard -- a decided game for the sign
// gate, real draws AND ply-cap truncations for the masking rule. A fixture missing
// any class turns the corresponding assertion into a vacuous pass, which is how the
// first draft of this file "passed" its sign check over zero rows.
const openings = makeOpenings(GAMES, 90210);
const options = {
  games: GAMES, simulations: 8, maxConsidered: 8, cPuct: 1.4,
  exploration: 'visitTemperature', temperature: 1.0, temperatureMoves: 8,
  plyCap: 70, seedBase: 4242, openings
};

// Generation runs in a SUBPROCESS, both times, and that is not incidental: the knob
// is read at module load, so the on and off paths are different module instances and
// the only honest way to compare their output is two processes. It also means the
// derivation under test is reached through `runBatch` -> `computeAuxTargets` ->
// `writeShardFile` exactly as the worker reaches it, rather than through a
// hand-assembled call that could pass while the wiring is wrong.
const script = `
import { mkdirSync, writeFileSync } from 'node:fs';
import { loadWasm, runBatch, computeAuxTargets, writeShardFile, POLICY_SIZE }
  from ${JSON.stringify(selfplayModule.href)};
const [engineRoot, outDir, optionsJson, configJson] = process.argv.slice(1);
const config = JSON.parse(configJson);
const options = JSON.parse(optionsJson);
const { wasm, memory } = await loadWasm(engineRoot);
const onnx = {
  async run(features, n) { return { logits: new Float32Array(n * POLICY_SIZE), values: new Float32Array(n) }; },
  stats: { calls: 0, runNs: 0n, retries: 0 }, close() {}
};
const r = await runBatch({ wasm, memory, config, options, onnx });
const aux = process.env.QZ_AUX_TARGETS === '1'
  ? computeAuxTargets({ wasm, config, records: r.records, count: r.count, layout: r.layout,
      meta: r.meta, outcomes: r.outcomes, plies: r.plies, openings: options.openings })
  : null;
mkdirSync(outDir, { recursive: true });
const bytes = writeShardFile(outDir + '/shard-0000.bin', r.records, r.count, r.layout, r.window, aux);
writeFileSync(outDir + '/summary.json', JSON.stringify({
  count: r.count, outcomes: r.outcomes, plies: r.plies, bytes,
  meta: Array.from(r.meta), audited: aux ? aux.audited : null,
  entries: aux ? aux.entries.map((e) => ({ ...e, wallMap: Array.from(e.wallMap) })) : null
}));
`;
function generate(outDir, auxOn) {
  execFileSync(process.execPath, ['--input-type=module', '-e', script,
    ENGINE_ROOT, outDir, JSON.stringify(options), JSON.stringify(checked)], {
    env: { ...process.env, QZ_AUX_TARGETS: auxOn ? '1' : '0' }, stdio: 'pipe'
  });
  return JSON.parse(readFileSync(join(outDir, 'summary.json'), 'utf8'));
}

const onDir = join(dir, 'on');
const summary = generate(onDir, true);
const shardPath = join(onDir, 'shard-0000.bin');
console.log(`     records=${summary.count} outcomes=${JSON.stringify(summary.outcomes)} plies=${JSON.stringify(summary.plies)}`);
check('the aux run wrote a sidecar', existsSync(auxTargetsPath(shardPath)), true);
check('the fixture mixes finished and ply-cap-truncated games',
  summary.outcomes.some((o) => o !== 2) && summary.outcomes.includes(2), true);

const header = readShardHeader(readFileSync(shardPath), statSync(shardPath).size, shardPath);
/** The shard's records as one flat Float32Array, the shape every reader here wants. */
const shardBody = () => new Float32Array(readFileSync(shardPath).buffer.slice(header.headerBytes));
const entries = readAuxTargets(auxTargetsPath(shardPath), header.recordCount);
check('one sidecar entry per game', entries.length, GAMES);
check('the sidecar tiles the shard', entries.reduce((s, e) => s + e.count, 0), header.recordCount);
console.log(`     (audited ${summary.audited}/${GAMES} games against the engine's own distance planes)`);

// --- the three targets, re-derived from the shard + engine and compared ----------------
{
  const metaOf = (i, f) => summary.meta[i * layout.metaFields + f];
  let pliesWrong = 0, marginWrong = 0, wallWrong = 0, weightWrong = 0;
  for (const entry of entries) {
    // plies-to-end: the sidecar stores none of these; they are a subtraction off the
    // game entry. Checked against the engine's own per-record ply.
    for (let i = entry.startRecord; i < entry.startRecord + entry.count; i += 1) {
      if (auxPliesToEnd(entry, i) !== entry.finalPly - metaOf(i, 1)) pliesWrong += 1;
    }
    // wall map: replay the game independently, through the JS engine this time, and
    // compare the terminal wall set. The writer used the wasm boundary, so agreement
    // here is two engines agreeing rather than one engine agreeing with itself.
    let state = eng.createInitialState(checked);
    for (const code of openings[entry.gameIndex]) {
      state = eng.applyAction(checked, state, eng.decodeAction(checked, code));
    }
    for (let i = entry.startRecord; i < entry.startRecord + entry.count; i += 1) {
      state = eng.applyAction(checked, state, eng.decodeAction(checked, metaOf(i, 3)));
    }
    const want = new Uint32Array(AUX_WALL_MAP_WORDS);
    for (const wall of state.position.walls) {
      const slot = wallSlot(checked, wall);
      want[slot >>> 5] |= (1 << (slot & 31)) >>> 0;
    }
    if (JSON.stringify(Array.from(entry.wallMap)) !== JSON.stringify(Array.from(want))) wallWrong += 1;
    // margin: A-frame, from the independently replayed terminal position.
    const distanceA = goalDistance(checked, state.position.walls, state.position.pawns.A, checked.goalRows.A);
    const distanceB = goalDistance(checked, state.position.walls, state.position.pawns.B, checked.goalRows.B);
    if (entry.finalMarginA !== distanceB - distanceA) marginWrong += 1;
    if (state.ply !== entry.finalPly) marginWrong += 1;
    // masking: outcome, not z. A truncated game and a real draw both carry z = 0.
    const expectWeight = summary.outcomes[entry.gameIndex] === 2 ? 0 : 1;
    if (auxWeightOf(entry) !== expectWeight) weightWrong += 1;
  }
  check('plies-to-end expands to finalPly minus the record ply', pliesWrong, 0);
  check('the wall map is the terminal wall set of an independent JS replay', wallWrong, 0);
  check('the margin is the terminal A-frame distance difference', marginWrong, 0);
  check('aux weight is 0 exactly for ply-cap-truncated games', weightWrong, 0);
}

// --- the sign convention, stated and checked against z ---------------------------------
{
  const decided = entries.filter((e) => e.outcome === 1 || e.outcome === -1);
  // Non-vacuity first. A sign check over zero rows passes, and passed, before the
  // fixture was chosen to contain a decided game.
  check('the fixture contains decided games to check the sign against', decided.length > 0, true);
  console.log(`     (${decided.length} decided game(s) in the fixture)`);
  const body = shardBody();
  const zOf = (i) => body[i * header.recordFloats + header.featureLen + 2 * header.policyLen];
  let signWrong = 0, checkedRows = 0;
  for (const entry of decided) {
    for (let i = entry.startRecord; i < entry.startRecord + entry.count; i += 1) {
      if (Math.sign(auxMarginFor(entry, i)) !== Math.sign(zOf(i))) signWrong += 1;
      checkedRows += 1;
    }
  }
  check('the mover-frame margin carries z\'s sign on every decided row', signWrong, 0);
  check('and that check saw rows', checkedRows > 0, true);
  console.log(`     (${checkedRows} rows compared against z)`);
  // And the frame itself, spelled out: a B-to-move record sees the negated A-frame
  // margin. This is the line that fails if someone "simplifies" auxMarginFor.
  const sample = entries[0];
  const firstMoverMargin = auxMarginFor(sample, sample.startRecord);
  const secondMoverMargin = auxMarginFor(sample, sample.startRecord + 1);
  check('consecutive records see opposite-signed margins', firstMoverMargin, -secondMoverMargin);
  check('the first record of a game sees the A-frame margin iff A moved first',
    firstMoverMargin, sample.firstMoverIsB ? -sample.finalMarginA : sample.finalMarginA);
}

// ======================================================================================
// 4. MUTANT (i): the k=3 constant-offset segmentation.
// ======================================================================================
// The one that motivated this whole guard. Openings cycling 1..5 average exactly 3,
// so subtracting 3 from every game's pliesPlayed reproduces the shard's record TOTAL
// while starting every game in the wrong place. A row-count check passes it.
{
  const constant = 3;
  const lens = summary.plies.map((p) => p - constant);
  const total = lens.reduce((a, b) => a + b, 0);
  check('the k=3 rival really does reproduce the record total', total, summary.count);
  const rival = [];
  let at = 0;
  for (let g = 0; g < GAMES; g += 1) {
    rival.push({ ...entries[g], startRecord: at, count: lens[g] });
    at += lens[g];
  }
  const misplaced = rival.filter((e, g) => e.startRecord !== entries[g].startRecord).length;
  check('and it misplaces games', misplaced > 0, true);
  console.log(`     (k=3 moves ${misplaced} of ${GAMES} game boundaries while the total still matches)`);

  // THE UNCOMFORTABLE HALF, asserted rather than glossed: the rival is CONTIGUOUS
  // from zero and sums to the record total, so it passes every structural check the
  // sidecar can make about itself. The first draft of this file asserted that the
  // writer rejects it; the writer accepted it, correctly, and that is the finding.
  // A tiling check is not a segmentation check.
  writeAuxTargets(join(dir, 'rival.auxtgt'), summary.count, rival);
  check('the k=3 rival passes the writer\'s tiling check (a tiling check cannot see it)',
    existsSync(join(dir, 'rival.auxtgt')), true);
  const rivalRead = readAuxTargets(join(dir, 'rival.auxtgt'), summary.count);
  check('and it passes the reader\'s structural checks too', rivalRead.length, GAMES);

  // What DOES reject it, layer one: the derivation, cross-checking the engine's
  // per-record meta block against the independent (pliesPlayed - openingLength)
  // rule. Posed on the production function by handing it the constant-offset
  // openings a k=3 segmentation implies.
  const flatOpenings = openings.map(() => [0, 0, 0]);
  throws('the derivation rejects a constant-offset segmentation', () => {
    computeAuxTargets({
      wasm, config: checked, records: shardBody(), count: summary.count, layout,
      meta: Int32Array.from(summary.meta), outcomes: summary.outcomes, plies: summary.plies,
      openings: flatOpenings
    });
  }, /the two segmentations disagree|first record is at ply/);

  // Cross-check the real v2 ply column as well as independently encoded
  // fixtures in both formats. Only v2 appends state to the common prefix.
  {
    const body = shardBody();
    if (header.version === 2) assertAuxMatchesShardPlies(entries, header, body);
    const v1Width = header.featureLen + header.policyLen + header.maskLen + header.zLen;
    const v2Width = v1Width + SHARD_STATE_FIELDS;
    const v1 = new Float32Array(summary.count * v1Width);
    const v2 = new Float32Array(summary.count * v2Width);
    for (let i = 0; i < summary.count; i += 1) {
      const start = i * header.recordFloats;
      const record = body.subarray(start, start + v1Width);
      v1.set(record, i * v1Width);
      v2.set(record, i * v2Width);
      v2.set([summary.meta[i * layout.metaFields + 1], 0, 1], i * v2Width + v1Width);
    }
    const widths = { featureLen: header.featureLen, policyLen: header.policyLen,
      maskLen: header.maskLen, zLen: header.zLen };
    const v2Path = join(dir, 'v2.bin');
    writeShard(v2Path, v2, summary.count, { ...widths, stateLen: SHARD_STATE_FIELDS });
    const v2Header = readShardHeader(readFileSync(v2Path), statSync(v2Path).size, v2Path);
    assertAuxMatchesShardPlies(entries, v2Header, v2);
    throws('the shard ply column rejects the k=3 rival', () => {
      assertAuxMatchesShardPlies(rivalRead, v2Header, v2);
    }, /should be at ply/);
    const v1Path = join(dir, 'v1.bin');
    writeShard(v1Path, v1, summary.count, widths);
    const v1Header = readShardHeader(readFileSync(v1Path), statSync(v1Path).size, v1Path);
    throws('a v1 shard explicitly refuses the ply check', () => {
      assertAuxMatchesShardPlies(entries, v1Header, v1);
    }, /does not have one/);
  }

  // The reader still catches the corruptions it CAN see: a shifted boundary that
  // breaks contiguity, and a sidecar belonging to a different shard.
  const forged = Buffer.alloc(AUXTGT_HEADER_BYTES + GAMES * AUX_ENTRY_FIELDS * 4);
  readFileSync(auxTargetsPath(shardPath)).copy(forged);
  // Move one boundary by one record and leave the total alone -- the smallest
  // possible version of the same corruption.
  const first = AUXTGT_HEADER_BYTES;
  forged.writeUInt32LE(entries[0].count + 1, first + 8);
  const forgedPath = join(dir, 'forged.auxtgt');
  writeFileSync(forgedPath, forged);
  throws('the reader rejects a shifted boundary', () => {
    readAuxTargets(forgedPath, summary.count);
  }, /does not tile the shard|cover \d+ records/);

  // The row-count cross-check on its own, and the demonstration that it is NOT
  // sufficient: a sidecar for a different shard is caught by it, a mis-tiled one
  // for the SAME shard is not.
  throws('the reader rejects a sidecar written for a different shard', () => {
    readAuxTargets(auxTargetsPath(shardPath), summary.count + 1);
  }, /sidecar describes \d+ records, the shard has/);
}

// ======================================================================================
// 5. MUTANT (ii): a sign-flipped margin.
// ======================================================================================
{
  const body = shardBody();
  const decided = entries.find((e) => e.outcome === 1 || e.outcome === -1);
  check('the fixture contains a decided game to flip', Boolean(decided), true);
  if (decided) {
    // The production gate, handed a mutated entry -- not a copy of the gate.
    assertMarginFrameMatchesZ(decided, body, layout);
    console.log('     (the true entry passes the production sign gate)');
    throws('a sign-flipped margin is rejected against z', () => {
      assertMarginFrameMatchesZ({ ...decided, finalMarginA: -decided.finalMarginA }, body, layout);
    }, /opposite frame to the value target/);
    // The other half of the same mistake: the right magnitude, the wrong parity
    // anchor. Flipping firstMoverIsB inverts every record's margin just as surely.
    throws('a flipped mover-parity anchor is rejected against z', () => {
      assertMarginFrameMatchesZ({ ...decided, firstMoverIsB: 1 - decided.firstMoverIsB }, body, layout);
    }, /opposite frame to the value target/);
    // A decided game whose terminal margin is zero is impossible -- the winner is on
    // its goal row and the loser is not -- so it means the margin was not read at the
    // terminal position at all.
    throws('a zero margin on a decided game is rejected', () => {
      assertMarginFrameMatchesZ({ ...decided, finalMarginA: 0 }, body, layout);
    }, /decided but its terminal margin is 0/);
  }
}

// ======================================================================================
// 6. MUTANT (iii): aux weight applied to ply-capped games, and the z trap.
// ======================================================================================
{
  const ongoing = entries.filter((e) => e.outcome === 2);
  const drawn = entries.filter((e) => e.outcome === 0);
  check('the fixture has ply-cap-truncated games', ongoing.length > 0, true);
  check('every truncated game is weighted out', ongoing.every((e) => auxWeightOf(e) === 0), true);
  check('every finished game is weighted in', entries.filter((e) => e.outcome !== 2)
    .every((e) => auxWeightOf(e) === 1), true);

  // WHY IT IS `outcomes()` AND NOT `z`. Both a real draw and a truncated game carry
  // z = 0 on every record, so a masking rule derived from z cannot separate them: it
  // either trains the truncated tails as if they had ended, or throws away every
  // genuine draw. Demonstrated rather than asserted in prose -- this needs the
  // fixture to contain both kinds, which is what the plyCap above is chosen for.
  const body = shardBody();
  const zOf = (i) => body[i * header.recordFloats + header.featureLen + 2 * header.policyLen];
  const zOfGame = (e) => zOf(e.startRecord);
  check('a real draw is present too', drawn.length > 0, true);
  if (drawn.length > 0 && ongoing.length > 0) {
    check('draw and truncated games are indistinguishable by z',
      zOfGame(drawn[0]), zOfGame(ongoing[0]));
    check('but distinguishable by outcome', drawn[0].outcome !== ongoing[0].outcome, true);
    check('and the weights differ accordingly',
      [auxWeightOf(drawn[0]), auxWeightOf(ongoing[0])], [1, 0]);
  }
}

// ======================================================================================
// 7. Off is BIT-IDENTICAL.
// ======================================================================================
{
  const offDir = join(dir, 'off');
  const offSummary = generate(offDir, false);
  const offShard = join(offDir, 'shard-0000.bin');
  check('the off run produced the same records', offSummary.count, summary.count);
  check('the off run wrote NO sidecar', existsSync(auxTargetsPath(offShard)), false);
  check('the shard bytes are identical with the knob on and off',
    Buffer.compare(readFileSync(offShard), readFileSync(shardPath)), 0);
  // The .repwin sidecar exists only under a v2 engine. Its EXISTENCE must match
  // across the knob either way -- an aux run that quietly stopped writing the
  // repetition window would be a v2 corpus missing the half reanalyse needs.
  check('the repetition-window sidecar exists on both sides or neither',
    existsSync(repWindowPath(offShard)), existsSync(repWindowPath(shardPath)));
  if (existsSync(repWindowPath(shardPath))) {
    check('the repetition-window sidecar bytes are identical too',
      Buffer.compare(readFileSync(repWindowPath(offShard)), readFileSync(repWindowPath(shardPath))), 0);
  } else {
    console.log('     (v1 engine: no .repwin sidecar on either side, nothing to compare)');
  }
  // And the knob is a REFUSAL on a bad spelling, not a silent falsey. `=true` and
  // `=yes` are what an operator types, both are truthy strings, and both would have
  // run the control arm under the treatment arm's launch line.
  throws('a non-enum knob spelling is fatal', () => {
    execFileSync(process.execPath, ['--input-type=module', '-e',
      `import(${JSON.stringify(selfplayModule.href)});`],
    { env: { ...process.env, QZ_AUX_TARGETS: 'true' }, stdio: 'pipe' });
  }, /QZ_AUX_TARGETS|not one of/);
}

// ======================================================================================
// 8. The staging gate: an engine that stops publishing the meta block.
// ======================================================================================
{
  assertAuxCapable(layout);
  console.log('     (the staged engine passes the aux capability gate)');
  throws('an engine without a meta block is refused at startup', () => {
    assertAuxCapable({ ...layout, metaFields: 0 });
  }, /requires an engine publishing a 4-field record meta block/);
  throws('an 8-plane engine is refused at startup', () => {
    assertAuxCapable({ ...layout, features: 8 * CELLS });
  }, /requires the 10-plane encoding/);
  // The same refusal from inside the derivation, so it does not depend on having
  // been called from `main`.
  throws('the derivation refuses a meta-less engine on its own', () => {
    computeAuxTargets({
      wasm, config: checked, records: new Float32Array(0), count: 0,
      layout: { ...layout, metaFields: 0 }, meta: new Int32Array(0),
      outcomes: [], plies: [], openings: []
    });
  }, /metaFields=0/);
}

// ======================================================================================
// 9. The wiring in `main`, read off the source.
// ======================================================================================
// Everything above drives `runBatch` -> `computeAuxTargets` -> `writeShardFile`
// directly, so all of it would still pass if `main` never called them -- an aux-on
// leg that produces a corpus with no sidecar, exits 0, and is discovered a training
// window later. `main` needs a book, weights and an ONNX runtime to run, none of
// which exist on a laptop, so the wiring is checked the way `playout-cap.test.mjs`
// checks its own: against the source text.
{
  const source = readFileSync(selfplayModule, 'utf8');
  const main = source.slice(source.indexOf('async function main()'));
  check('main gates the derivation on the knob',
    /const aux = AUX_TARGETS\s*\?\s*computeAuxTargets\(/.test(main), true);
  check('main passes the openings it actually played to the derivation',
    /computeAuxTargets\(\{[^}]*openings[^}]*\}\)/s.test(main), true);
  check('main hands aux to writeShardFile', /records, count, layout, window, aux\)/.test(main), true);
  check('main runs the capability gate before any game',
    main.indexOf('assertAuxCapable') < main.indexOf('await runBatch'), true);
  // Stamped from the artefact, not from the env: `auxTargets: AUX_TARGETS` alone would
  // print the launch line's intent, which is exactly what a leg with an empty sidecar
  // would also print.
  check('the runlog stamps the sidecar it wrote', /auxGames: aux \? aux\.entries\.length : 0/.test(main), true);
  check('and how much of it the engine audited', /auxAudited: aux \? aux\.audited : 0/.test(main), true);
}

// --- knobEnum: EMPTY means unset ------------------------------------------------------
// Check that both ways of leaving the option unset select the control value.
{
  const saved = process.env.QZ_KNOB_PROBE;
  delete process.env.QZ_KNOB_PROBE;
  check('an absent enum knob falls back', knobEnum('QZ_KNOB_PROBE', '0', ['0', '1']), '0');
  process.env.QZ_KNOB_PROBE = '';
  check('an EMPTY enum knob falls back too', knobEnum('QZ_KNOB_PROBE', '0', ['0', '1']), '0');
  process.env.QZ_KNOB_PROBE = '1';
  check('a real value is still taken', knobEnum('QZ_KNOB_PROBE', '0', ['0', '1']), '1');
  process.env.QZ_KNOB_PROBE = 'true';
  let threw = false;
  try { knobEnum('QZ_KNOB_PROBE', '0', ['0', '1']); } catch { threw = true; }
  check('a typo is still fatal, not defaulted', threw, true);
  if (saved === undefined) delete process.env.QZ_KNOB_PROBE; else process.env.QZ_KNOB_PROBE = saved;
}

console.log(failures === 0 ? '\nALL PASS' : `\n${failures} FAILURE(S)`);
process.exit(failures === 0 ? 0 : 1);
