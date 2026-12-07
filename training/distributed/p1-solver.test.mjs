// A1's oracle must be right before it judges anything. Run:
//   node distributed/p1-solver.test.mjs
//   P1_FAST=1 ...                                  (one stratum; for mutation loops)
//
// Same house rules as p0-solver.test.mjs. Every state here is produced BY THE ENGINE --
// selfPlayGame with the uniform stub, plus random LEGAL pawn walks off those states to
// spread the gold checks over one stratum without paying for a second one. Hand fixtures
// are fantasy: total stock 1 REQUIRES nineteen walls on the board and validateState
// enforces the conservation. Rule-derived assertions replace distance arithmetic.
//
// What this file has to catch, over and above P0:
//   - the exit edges: value NEGATED, indexed at the child's FLIPPED turn, distance
//     CHILD'S + 1 (dropping the +1 leaves dist one SHORT of the rollout it predicts;
//     watched, on the mutant, as "rollout length equals dist: got 35, want 34"),
//   - the stratum retrograde itself: shortest win / longest resistance, and a drawing
//     placement forbidding a loss label,
//   - the boundary: the stratum's answer for a placement must equal -(P0's own answer for
//     the child), including against a FRESH, STRICT P0 solver,
//   - the horizon at the seam, BOTH SIGNS -- a win and a loss that do not fit before
//     plyCap are each exactly 0. One-sided was a blocking review finding on P0.
import { createSolver, Unsolved, horizonValue, repetitionTainted } from './p0-race-solver.mjs';
import { createStock1Solver, totalStock, wallHolder, inTotalStockDomain } from './p1-stock1-solver.mjs';

const eng = await import('../../js/normal-duel-engine.mjs');
const search = await import('../../js/normal-duel-gumbel-search.mjs');
const { createLcg32 } = await import('../../js/lcg32.mjs');

const BASE_CONFIG = {
  ruleset: 'normal-duel-v1', rows: 9, columns: 9,
  start: { A: { r: 8, c: 4 }, B: { r: 0, c: 4 } },
  goalRows: { A: 0, B: 8 }, initialStock: { A: 10, B: 10 },
  jumpRule: 'permissive-adjacent-exit-v1', repetitionThreshold: 3, plyCap: 200,
  firstPlayer: 'A',
};
// A short cap makes the ply-cap seam REACHABLE: random play spends the 19th wall at ply
// 20-24 and forced wins in these strata run 25-38 plies, so a cap of 28 leaves 4-8 plies
// and the horizon fires on essentially every decided position. (50 does not: measured, it
// found no clipped position in a whole harvest and cost 120 s to find that out.) Note the
// solver must run its FAST universe under a cap this low -- syntheticState's ply 60/61
// window needs plyCap >= 61 -- which is the default for createStock1Solver.
const CAP_CONFIG = { ...BASE_CONFIG, plyCap: 28 };
const checked = eng.validateConfig(BASE_CONFIG);

const FAST = process.env.P1_FAST === '1';
let failures = 0;
const check = (label, got, want) => {
  if (JSON.stringify(got) !== JSON.stringify(want)) {
    console.log(`FAIL ${label}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`); failures += 1;
  } else console.log(`ok   ${label}`);
};
const secs = (ms) => `${(ms / 1000).toFixed(1)} s`;

// --- harvest total-stock-1 states from engine-played games ----------------------------
function harvest(config, nGames, seed0) {
  const cfg = eng.validateConfig(config);
  const out = [];
  for (let g = 0; g < nGames; g += 1) {
    const game = search.selfPlayGame({ config: cfg, simulations: 8, maxConsidered: 6, seed: (seed0 + g) >>> 0 });
    let st = eng.createInitialState(cfg);
    for (const ply of game.plies) {
      if (st.outcome.kind === 'ongoing' && totalStock(st) === 1) out.push({ st, game: g });
      st = eng.applyAction(cfg, st, eng.decodeAction(cfg, ply.actionCode));
    }
  }
  return out;
}

// More engine-legal states inside ONE stratum, for free: random legal PAWN moves keep the
// wall configuration and the holder fixed, so the gold checks spread over a stratum
// instead of clustering on the single ply the game happened to pass through. Skips
// repetition-tainted states -- the one seam the table cannot see (P0's documented
// residual), where a rollout can end in a repetition draw before the solved distance.
function spreadInStratum(cfg, st0, count, seed) {
  const rng = createLcg32(seed);
  const out = [];
  let cur = st0;
  for (let step = 0; step < count * 4 && out.length < count; step += 1) {
    const pawnCodes = eng.legalActionCodes(cfg, cur)
      .filter((c) => eng.decodeAction(cfg, c).kind === 'pawn');
    if (pawnCodes.length === 0) break;
    cur = eng.applyAction(cfg, cur, eng.decodeAction(cfg, pawnCodes[rng() % pawnCodes.length]));
    if (cur.outcome.kind !== 'ongoing') break;
    if (!repetitionTainted(cur)) out.push(cur);
  }
  return out;
}

// The goal-adjacent unit wants states at the END of the race that are still INSIDE the
// stratum (the last wall unspent), which neither the harvest nor a uniform walk reaches:
// both pawns march at their own goal rows here, engine-legal throughout, with a random
// tie-break so a pawn blocked head-on snakes around the wall instead of oscillating into
// a repetition draw. Best effort -- walls can genuinely pen a pawn in.
function walkTowardGoal(cfg, st0, maxSteps, seed) {
  const rng = createLcg32(seed);
  const seen = [];
  let cur = st0;
  for (let step = 0; step < maxSteps && cur.outcome.kind === 'ongoing'; step += 1) {
    seen.push(cur);
    const goal = cfg.goalRows[cur.position.turn];
    let best = [], bestGap = Infinity;
    for (const code of eng.legalActionCodes(cfg, cur)) {
      const act = eng.decodeAction(cfg, code);
      if (act.kind !== 'pawn') continue;
      const gap = Math.abs(act.to.r - goal);
      if (gap < bestGap) { bestGap = gap; best = [code]; }
      else if (gap === bestGap) best.push(code);
    }
    if (best.length === 0) break;
    cur = eng.applyAction(cfg, cur, eng.decodeAction(cfg, best[rng() % best.length]));
  }
  return { seen, last: cur };
}

const tagged = harvest(BASE_CONFIG, FAST ? 3 : 6, 46000);
check('random stub play reaches the total-stock-1 domain', tagged.length >= 2, true);
console.log(`     (${tagged.length} total-stock-1 states over ${new Set(tagged.map((t) => t.game)).size} games)`);

// --- 1. the domain predicate is on the TOTAL, not per player -------------------------
{
  const st = tagged[0].st;
  check('a harvested state has total stock 1', totalStock(st), 1);
  check('  and one identified wall holder', wallHolder(st) !== null, true);
  check('  and 19 walls on the board (conservation)', st.position.walls.length, 19);
  check('inTotalStockDomain admits it', inTotalStockDomain(st), true);
  check('inTotalStockDomain rejects it at maxTotalStock 0', inTotalStockDomain(st, { maxTotalStock: 0 }), false);
  // The predicate P0 ships would ALSO admit (1,1) at maxStock 1 -- a stratum this solver
  // cannot answer -- which is why A1 does not reuse it.
  const opening = eng.createInitialState(checked);
  check('wallHolder is null when both sides hold walls', wallHolder(opening), null);
  check('inTotalStockDomain rejects the opening', inTotalStockDomain(opening), false);
}

// --- 2. fastUniverse builds the IDENTICAL stock-0 table -------------------------------
// A1 needs ~66 stock-0 child tables per stratum; at the strict per-cell cost that is 11
// minutes a stratum. The fast path is opt-in, so P0's own callers are untouched, and this
// is the pin that says the two enumerations are the same universe with the same edges.
{
  // The 19-wall stratum board is not a legal stock-0 board -- conservation says stock 0/0
  // needs twenty walls -- so the table under test is the CHILD's, after the last wall.
  const child = eng.applyAction(checked, tagged[0].st,
    eng.decodeAction(checked, eng.legalActionCodes(checked, tagged[0].st)
      .find((c) => eng.decodeAction(checked, c).kind === 'wall')));
  check('placing the last wall lands at total stock 0', totalStock(child), 0);
  let t0 = performance.now();
  const strict = createSolver({ config: BASE_CONFIG }).rawTable(child.position.walls);
  const tStrict = performance.now() - t0;
  t0 = performance.now();
  const fast = createSolver({ config: BASE_CONFIG, fastUniverse: true }).rawTable(child.position.walls);
  const tFast = performance.now() - t0;
  let vDiff = 0, dDiff = 0, universe = 0;
  for (let i = 0; i < strict.value.length; i += 1) {
    if (strict.value[i] !== fast.value[i]) vDiff += 1;
    if (strict.dist[i] !== fast.dist[i]) dDiff += 1;
    if (strict.value[i] !== 2) universe += 1;
  }
  check('fastUniverse table: identical values', vDiff, 0);
  check('fastUniverse table: identical distances', dDiff, 0);
  check('  over a non-empty universe', universe > 1000, true);
  console.log(`     (strict ${secs(tStrict)} vs fast ${secs(tFast)} for one stock-0 table; ${universe} states)`);
}

// --- 3. the same two enumerations, cell by cell, on a stock-1 stratum ----------------
// Section 2 compares outcomes on one board; this compares the raw action sets the stratum
// build consumes, on the stratum where the mover holds a wall and legalPositionActions has
// to produce ~50 placements as well as the pawn moves.
{
  const st0 = tagged[0].st;
  const walls = st0.position.walls;
  const holder = wallHolder(st0);
  const stock = { A: holder === 'A' ? 1 : 0, B: holder === 'B' ? 1 : 0 };
  const cells = [];
  for (let a = 0; a < 81; a += 1) for (let b = 0; b < 81; b += 1) {
    if (a === b) continue;
    const pa = { r: Math.floor(a / 9), c: a % 9 };
    const pb = { r: Math.floor(b / 9), c: b % 9 };
    if (pa.r === checked.goalRows.A || pb.r === checked.goalRows.B) continue;
    for (const turn of ['A', 'B']) cells.push({ pawns: { A: pa, B: pb }, turn });
  }
  const rng = createLcg32(7717);
  const sample = FAST ? Array.from({ length: 400 }, () => cells[rng() % cells.length]) : cells;
  const t0 = performance.now();
  let mismatches = 0, enumerated = 0, withPlacements = 0;
  for (const { pawns, turn } of sample) {
    const strictCodes = (() => {
      try {
        return eng.legalActionCodes(checked, eng.validateState(checked, (() => {
          const position = eng.normalizePosition(checked, { pawns, walls, stock, turn });
          const key = eng.positionKey(checked, position);
          const ply = turn === checked.firstPlayer ? 60 : 61;
          return { position, positionKey: key, ply, historyStartPly: ply,
                   repetitionCounts: [{ positionKey: key, count: 1 }], outcome: { kind: 'ongoing' } };
        })()));
      } catch { return null; }
    })();
    const fastCodes = (() => {
      try { return eng.legalPositionActionCodes(checked, { pawns, walls, stock, turn }); }
      catch { return null; }
    })();
    if (JSON.stringify(strictCodes) !== JSON.stringify(fastCodes)) mismatches += 1;
    if (fastCodes) {
      enumerated += 1;
      if (fastCodes.some((c) => eng.decodeAction(checked, c).kind === 'wall')) withPlacements += 1;
    }
  }
  check(`stratum enumeration agrees on ${sample.length} cells`, mismatches, 0);
  check('  and the sample contains placement-bearing cells', withPlacements > 0, true);
  console.log(`     (${enumerated} in universe, ${withPlacements} with placements, ${secs(performance.now() - t0)})`);
}

// --- the stratum solve itself, and its cost ------------------------------------------
const solver = createStock1Solver({ config: BASE_CONFIG });
const anchor = tagged[0].st;
let tBuild;
{
  const t0 = performance.now();
  const v = solver.solve(anchor);
  tBuild = performance.now() - t0;
  console.log(`     STRATUM SOLVE: ${secs(tBuild)} (v=${v}, dist=${solver.distanceOfState(anchor)}, ${JSON.stringify(solver.stats())})`);
  const t1 = performance.now();
  solver.solve(anchor);
  check('a second query on the same stratum is a table lookup', performance.now() - t1 < 5, true);
}
// engine-legal siblings inside that one stratum, so the gold checks are not one ply of
// one game (the review finding that reshaped P0's harvest).
const raced = walkTowardGoal(checked, anchor, 40, 20260829);
const siblings = [anchor, ...spreadInStratum(checked, anchor, FAST ? 6 : 12, 991),
                  ...raced.seen.filter((s) => !repetitionTainted(s))];
console.log(`     (${siblings.length} engine-generated states in the anchor stratum; race walk ended ${raced.last.outcome.kind})`);

// --- 4. rule-derived: a move onto the goal row wins ----------------------------------
{
  let found = 0;
  for (const st of siblings) {
    const goal = checked.goalRows[st.position.turn];
    for (const code of eng.legalActionCodes(checked, st)) {
      const a = eng.decodeAction(checked, code);
      if (a.kind !== 'pawn' || a.to.r !== goal) continue;
      check(`goal-adjacent stratum state ${found}: solve = +1`, solver.solve(st), 1);
      check('  and the winning action scores +1', solver.valueOfAction(st, code), 1);
      check('  and it is won in one ply', solver.distanceOfState(st), 1);
      found += 1;
      break;
    }
    if (found >= 2) break;
  }
  if (found === 0) console.log('     (no goal-adjacent state in this stratum -- noted, not failed)');
}

// --- 5. THE GOLD CHECK: solver-optimal play THROUGH THE ENGINE, across the boundary ---
const terminals = [];
{
  let done = 0, crossed = 0;
  const want = FAST ? 4 : 8;
  for (const st of siblings) {
    if (done >= want) break;
    let v0;
    try { v0 = solver.solve(st); } catch (e) { if (e instanceof Unsolved) continue; throw e; }
    let cur = st, plies = 0, placed = false;
    while (cur.outcome.kind === 'ongoing' && plies < 300) {
      // MINIMAX-OPTIMAL on both sides: the winner takes the SHORTEST win, the loser the
      // LONGEST resistance. A loser that also minimises hastens its own defeat and comes
      // in SHORTER than dist -- a real bug in P0's first draft, and the reason the length
      // assertion below is worth anything.
      let bestCode = null, bestV = -2, bestD = null;
      for (const code of eng.legalActionCodes(checked, cur)) {
        const act = eng.decodeAction(checked, code);
        const wins = act.kind === 'pawn' && act.to.r === checked.goalRows[cur.position.turn];
        const v = solver.valueOfAction(cur, code);
        const d = wins ? 0 : solver.distanceOfState(eng.applyAction(checked, cur, act));
        const better = v > bestV
          || (v === bestV && v === 1 && d < bestD)
          || (v === bestV && v === -1 && d > bestD);
        if (better) { bestV = v; bestCode = code; bestD = d; }
      }
      if (eng.decodeAction(checked, bestCode).kind === 'wall') placed = true;
      cur = eng.applyAction(checked, cur, eng.decodeAction(checked, bestCode));
      plies += 1;
    }
    const startMover = st.position.turn;
    const observed = cur.outcome.kind === 'win' ? (cur.outcome.winner === startMover ? 1 : -1) : 0;
    if (cur.outcome.kind !== 'ongoing') terminals.push(cur);
    check(`rollout ${done}: outcome matches solve (v=${v0}, ${plies}p, ply0=${st.ply}, crossed=${placed})`, observed, v0);
    // dist is the exact minimax length, so optimal-vs-optimal must take exactly that many
    // plies -- INCLUDING the plies after the last wall goes down, which is the only check
    // that an exit's distance is the child's + 1 rather than the child's.
    if (v0 !== 0) check('  and the rollout length equals dist', plies, solver.distanceOfState(st));
    if (placed) crossed += 1;
    done += 1;
  }
  check('gold check ran on enough stratum positions', done >= (FAST ? 3 : 6), true);
  console.log(`     (${crossed} of ${done} optimal lines spent the last wall)`);
}

// --- 5b. a rollout FORCED across the boundary ----------------------------------------
// The optimal line need not place the wall, so the check above can leave the exit edges
// untested end-to-end. This one spends the wall first, on purpose, and then plays the
// stock-0 continuation out through the engine: the placement's value from the stratum
// must be the outcome, and the length must be 1 + the child's distance.
{
  let done = 0;
  for (const st of siblings) {
    if (done >= (FAST ? 1 : 3)) break;
    const wallCodes = eng.legalActionCodes(checked, st)
      .filter((c) => eng.decodeAction(checked, c).kind === 'wall');
    if (wallCodes.length === 0) continue;
    let bestCode = null, bestV = -2, bestD = null;
    for (const code of wallCodes) {
      const v = solver.valueOfAction(st, code);
      const d = solver.distanceOfState(eng.applyAction(checked, st, eng.decodeAction(checked, code)));
      const better = v > bestV || (v === bestV && v === 1 && d < bestD) || (v === bestV && v === -1 && d > bestD);
      if (better) { bestV = v; bestCode = code; bestD = d; }
    }
    const vPlacement = solver.valueOfAction(st, bestCode);
    let cur = eng.applyAction(checked, st, eng.decodeAction(checked, bestCode));
    const childDist = solver.distanceOfState(cur);
    let plies = 1;
    while (cur.outcome.kind === 'ongoing' && plies < 300) {
      let code2 = null, bV = -2, bD = null;
      for (const code of eng.legalActionCodes(checked, cur)) {
        const act = eng.decodeAction(checked, code);
        const wins = act.to.r === checked.goalRows[cur.position.turn];
        const v = solver.valueOfAction(cur, code);
        const d = wins ? 0 : solver.distanceOfState(eng.applyAction(checked, cur, act));
        const better = v > bV || (v === bV && v === 1 && d < bD) || (v === bV && v === -1 && d > bD);
        if (better) { bV = v; code2 = code; bD = d; }
      }
      cur = eng.applyAction(checked, cur, eng.decodeAction(checked, code2));
      plies += 1;
    }
    const mover = st.position.turn;
    const observed = cur.outcome.kind === 'win' ? (cur.outcome.winner === mover ? 1 : -1) : 0;
    check(`forced crossing ${done}: outcome matches the placement's value (${vPlacement})`, observed, vPlacement);
    if (vPlacement !== 0) check('  and the length is 1 + the child distance', plies, 1 + childDist);
    done += 1;
  }
  check('forced-crossing check ran', done >= 1, true);
}

// --- 6. CONSISTENCY ACROSS THE BOUNDARY ----------------------------------------------
// The strata are disjoint by definition, so there is no position in both domains to
// cross-check. The boundary is the check: a placement's value must be exactly the
// negation of the STOCK-0 solve of the child it produces.
{
  const st = siblings.find((s) => eng.legalActionCodes(checked, s)
    .some((c) => eng.decodeAction(checked, c).kind === 'wall')) ?? anchor;
  const wallCodes = eng.legalActionCodes(checked, st)
    .filter((c) => eng.decodeAction(checked, c).kind === 'wall');
  let disagreements = 0;
  for (const code of wallCodes) {
    const child = eng.applyAction(checked, st, eng.decodeAction(checked, code));
    if (totalStock(child) !== 0) { disagreements += 1; continue; }
    if (solver.valueOfAction(st, code) !== -solver.base.solve(child)) disagreements += 1;
  }
  check(`all ${wallCodes.length} placements equal -(stock-0 solve of the child)`, disagreements, 0);

  // ... and against a FRESH, STRICT P0 solver, so the agreement is not two readings of one
  // cached table. Strict tables cost seconds each, so this runs on a couple of placements.
  const fresh = createSolver({ config: BASE_CONFIG });
  let freshDisagreements = 0;
  const t0 = performance.now();
  for (const code of wallCodes.slice(0, FAST ? 1 : 2)) {
    const child = eng.applyAction(checked, st, eng.decodeAction(checked, code));
    if (solver.valueOfAction(st, code) !== -fresh.solve(child)) freshDisagreements += 1;
  }
  check('  and against a fresh strict-universe P0 solver', freshDisagreements, 0);
  console.log(`     (${secs(performance.now() - t0)} for the strict cross-check)`);

  // The one-ply Bellman identity at the root: the stratum value IS the best action value.
  // Only asserted where the horizon does not clip -- past the cap solve() reads dist at
  // the parent's ply and valueOfAction at the child's, and they are allowed to differ.
  let bellman = 0, tested = 0;
  for (const s of siblings) {
    const d = solver.distanceOfState(s);
    if (d >= 0 && s.ply + d > checked.plyCap) continue;
    const best = Math.max(...solver.actionValues(s).map((x) => x.v));
    if (best !== solver.solve(s)) bellman += 1;
    tested += 1;
  }
  check(`solve equals the best action value on ${tested} stratum states`, bellman, 0);
}

// --- 7. the strict-universe stratum agrees with the fast one -------------------------
{
  const strictStratum = createStock1Solver({ config: BASE_CONFIG, base: solver.base, fastUniverse: false });
  const t0 = performance.now();
  let diffs = 0;
  for (const s of siblings) {
    if (strictStratum.solve(s) !== solver.solve(s)) diffs += 1;
    if (strictStratum.distanceOfState(s) !== solver.distanceOfState(s)) diffs += 1;
  }
  check(`strict-universe stratum agrees on ${siblings.length} states (value and dist)`, diffs, 0);
  console.log(`     (${secs(performance.now() - t0)} including the strict stratum build)`);
}

// --- 8. a second stratum, from a different game --------------------------------------
if (!FAST) {
  const other = tagged.find((t) => t.game !== tagged[0].game
    && t.st.position.walls.join(',') !== anchor.position.walls.join(','));
  if (!other) console.log('     (no second stratum in this harvest -- noted, not failed)');
  else {
    const t0 = performance.now();
    const v = solver.solve(other.st);
    console.log(`     SECOND STRATUM: ${secs(performance.now() - t0)} (v=${v}, holder=${wallHolder(other.st)})`);
    let cur = other.st, plies = 0;
    while (cur.outcome.kind === 'ongoing' && plies < 300) {
      let bestCode = null, bestV = -2, bestD = null;
      for (const code of eng.legalActionCodes(checked, cur)) {
        const act = eng.decodeAction(checked, code);
        const wins = act.kind === 'pawn' && act.to.r === checked.goalRows[cur.position.turn];
        const v2 = solver.valueOfAction(cur, code);
        const d = wins ? 0 : solver.distanceOfState(eng.applyAction(checked, cur, act));
        const better = v2 > bestV || (v2 === bestV && v2 === 1 && d < bestD) || (v2 === bestV && v2 === -1 && d > bestD);
        if (better) { bestV = v2; bestCode = code; bestD = d; }
      }
      cur = eng.applyAction(checked, cur, eng.decodeAction(checked, bestCode));
      plies += 1;
    }
    const mover = other.st.position.turn;
    const observed = cur.outcome.kind === 'win' ? (cur.outcome.winner === mover ? 1 : -1) : 0;
    check('second-stratum rollout: outcome matches solve', observed, v);
    if (v !== 0) check('  and the rollout length equals dist', plies, solver.distanceOfState(other.st));
  }
}

// --- 9. the horizon seam, BOTH SIGNS, on a real short-cap stratum ---------------------
// The pure units first (the same symmetric function P0 uses), then the seam end to end:
// a stratum win that does not fit before plyCap must read 0, a stratum LOSS that does not
// fit must read 0 too, and the engine must actually adjudicate the line as a cap draw.
{
  check('fitting win passes through', horizonValue(1, 10, 20, 50), 1);
  check('fitting loss passes through', horizonValue(-1, 10, 20, 50), -1);
  check('unfitting WIN is exactly a draw', horizonValue(1, 35, 20, 50), 0);
  check('unfitting LOSS is exactly a draw', horizonValue(-1, 35, 20, 50), 0);
}
if (!FAST) {
  const capChecked = eng.validateConfig(CAP_CONFIG);
  const capTagged = harvest(CAP_CONFIG, 4, 77000);
  const capSolver = createStock1Solver({ config: CAP_CONFIG });
  let clippedWin = 0, clippedLoss = 0, rolled = false;
  const t0 = performance.now();
  // Bounded: each candidate whose stratum is not already cached costs a whole build, and
  // a harvest of undecided positions would otherwise walk the suite into ten of them.
  let attempts = 0;
  for (const { st } of capTagged) {
    if (attempts >= 3) break;
    attempts += 1;
    let raw;
    try { raw = capSolver.rawAt(st); } catch (e) { if (e instanceof Unsolved) continue; throw e; }
    if (raw.value === 0 || st.ply + raw.dist <= capChecked.plyCap) continue;
    // Walk the RAW-optimal line: values alternate sign along it, so one clipped position
    // yields both the win side and the loss side.
    let cur = st, guard = 0;
    while (cur.outcome.kind === 'ongoing' && guard < 300) {
      const r = capSolver.rawAt(cur);
      if (r.value === 1) clippedWin += (cur.ply + r.dist > capChecked.plyCap ? 1 : 0);
      if (r.value === -1) clippedLoss += (cur.ply + r.dist > capChecked.plyCap ? 1 : 0);
      if (cur.ply + r.dist > capChecked.plyCap && r.value !== 0) {
        check(`clipped ${r.value === 1 ? 'WIN' : 'LOSS'} at ply ${cur.ply}+${r.dist} > ${capChecked.plyCap} reads 0`,
              capSolver.solve(cur), 0);
      }
      let bestCode = null, bestV = -2, bestD = null;
      for (const code of eng.legalActionCodes(capChecked, cur)) {
        const act = eng.decodeAction(capChecked, code);
        const wins = act.kind === 'pawn' && act.to.r === capChecked.goalRows[cur.position.turn];
        const child = wins ? null : eng.applyAction(capChecked, cur, act);
        const cr = child === null ? { value: -1, dist: 0 } : capSolver.rawAt(child);
        const v = wins ? 1 : -cr.value;
        const d = wins ? 0 : cr.dist;
        const better = v > bestV || (v === bestV && v === 1 && d < bestD) || (v === bestV && v === -1 && d > bestD);
        if (better) { bestV = v; bestCode = code; bestD = d; }
      }
      cur = eng.applyAction(capChecked, cur, eng.decodeAction(capChecked, bestCode));
      guard += 1;
    }
    check('the clipped line really is a draw under the engine', cur.outcome.kind, 'draw');
    check('  by the ply cap', cur.outcome.reason, 'ply_cap');
    rolled = true;
    break;
  }
  if (!rolled) console.log('     (no cap-clipped stratum position in this harvest -- noted, not failed)');
  else {
    check('the seam was exercised on the WIN side', clippedWin > 0, true);
    check('the seam was exercised on the LOSS side', clippedLoss > 0, true);
  }
  console.log(`     (horizon stratum: ${secs(performance.now() - t0)})`);
}

// --- 10. solve() on a TERMINAL state uses the mover-perspective convention ------------
// The mover of a won terminal state is the LOSER (the winner just moved), so it is -1.
// This is the one live path through the terminal branch -- wins are otherwise detected as
// goal-row moves in the table build and in valueOfAction, so a sign swap here survives
// everything else. The states come from the gold rollouts, so one always exists.
{
  const won = terminals.find((t) => t.outcome.kind === 'win');
  if (!won) console.log('     (no won terminal in the rollouts -- noted, not failed)');
  else {
    check('terminal state solves as -1 for its (losing) mover', solver.solve(won), -1);
    check('  and rawAt agrees', solver.rawAt(won).value, -1);
  }
  const drawn = terminals.find((t) => t.outcome.kind === 'draw');
  if (drawn) check('a drawn terminal solves as 0', solver.solve(drawn), 0);
}

// --- 11. out of domain, and determinism ----------------------------------------------
{
  const opening = eng.createInitialState(checked);
  for (const [name, call] of [['solve', () => solver.solve(opening)],
                              ['distanceOfState', () => solver.distanceOfState(opening)],
                              ['rawAt', () => solver.rawAt(opening)]]) {
    let threw = false;
    try { call(); } catch (e) { threw = e instanceof Unsolved; }
    check(`${name} on a total stock > 1 position raises Unsolved, never a value`, threw, true);
  }

  const a = createStock1Solver({ config: BASE_CONFIG, base: solver.base }).solve(anchor);
  const b = createStock1Solver({ config: BASE_CONFIG, base: solver.base }).solve(anchor);
  check('two fresh stratum solvers agree', a, b);
}

console.log(`\n     COST: one stratum solve ${secs(tBuild)} (${JSON.stringify(solver.stats())} after the whole suite)`);
if (failures) { console.log(`\nFAIL (${failures})`); process.exit(1); }
console.log('\nall p1-solver checks passed');
