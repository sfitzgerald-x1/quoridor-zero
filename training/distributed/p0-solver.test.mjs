// The oracle must be right before it judges anything. Run:
//   node distributed/p0-solver.test.mjs
//
// Every state here is produced BY THE ENGINE (random self-play with the uniform stub),
// never hand-built: validateState enforces wall/stock conservation -- stock 0/0 REQUIRES
// twenty walls on the board -- so hand fixtures are fantasy states, and a first draft of
// this file failed on exactly that. Rule-derived assertions replace distance arithmetic:
// "a move onto the goal row wins" needs no shortest-path reimplementation to check.
import { createSolver, inDomain, Unsolved, horizonValue } from './p0-race-solver.mjs';

const eng = await import('../../js/normal-duel-engine.mjs');
const search = await import('../../js/normal-duel-gumbel-search.mjs');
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
    console.log(`FAIL ${label}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`); failures += 1;
  } else console.log(`ok   ${label}`);
};

// --- harvest legal in-domain states from engine-played random games ------------------
function harvest(nGames, seed0) {
  const out = [];
  for (let g = 0; g < nGames; g += 1) {
    const game = search.selfPlayGame({ config: checked, simulations: 8, maxConsidered: 6, seed: (seed0 + g) >>> 0 });
    // replay to states, tagging the game so gold checks can spread across mazes --
    // review finding: the first cut's ten rollouts were consecutive plies of ONE game.
    let st = eng.createInitialState(checked);
    for (const ply of game.plies) {
      if (inDomain(st) && st.ply >= 20) out.push({ st, game: g });
      st = eng.applyAction(checked, st, eng.decodeAction(checked, ply.actionCode));
    }
  }
  return out;
}
// P0_FAST=1 shrinks the harvest for mutation loops (a full run is ~12 min; a mutant
// sweep at that pace never gets run). Every unit check stays; only sample sizes drop.
const FAST = process.env.P0_FAST === '1';
const tagged = harvest(FAST ? 10 : 30, 46000);
const states = tagged.map((t) => t.st);
check('random stub play reaches the walls-exhausted domain', states.length > 30, true);
console.log(`     (${states.length} in-domain states harvested)`);

// --- 1. rule-derived value checks (no distance arithmetic) ---------------------------
{
  const solver = createSolver({ config: CONFIG });
  let winNow = 0, checkedN = 0;
  for (const st of states) {
    const mover = st.position.turn;
    const goal = checked.goalRows[mover];
    for (const code of eng.legalActionCodes(checked, st)) {
      const a = eng.decodeAction(checked, code);
      if (a.kind === 'pawn' && a.to.r === goal) {
        // a move onto the goal row ends the game as a win for the mover
        check(`goal-adjacent state ${winNow}: solve = +1`, solver.solve(st), 1);
        check(`  and the winning action scores +1`, solver.valueOfAction(st, code), 1);
        winNow += 1;
        break;
      }
    }
    checkedN += 1;
    if (winNow >= 3) break;
  }
  check('found goal-adjacent states to assert on', winNow >= 1, true);
}

// --- 2. THE GOLD CHECK: solver-optimal play through the engine matches the solve -----
{
  let done = 0;
  const usedGames = new Set();
  for (const { st, game } of tagged) {
    if (done >= (FAST ? 4 : 10)) break;
    if (usedGames.has(game)) continue;
    usedGames.add(game);
    const solver = createSolver({ config: CONFIG });
    let v0;
    try { v0 = solver.solve(st); } catch (e) { if (e instanceof Unsolved) continue; throw e; }
    let cur = st, plies = 0;
    while (cur.outcome.kind === 'ongoing' && plies < 200) {
      // MINIMAX-OPTIMAL on both sides: the winner takes the SHORTEST win, the loser the
      // LONGEST resistance. A first draft had the loser also minimise distance --
      // hastening its own defeat -- so rollouts came in SHORTER than dist and the
      // length assertion failed on games the value check passed.
      let bestCode = null, bestV = -2, bestD = null;
      for (const code of eng.legalActionCodes(checked, cur)) {
        const v = solver.valueOfAction(cur, code);
        const act = eng.decodeAction(checked, code);
        const child = act.to.r === checked.goalRows[cur.position.turn] ? null
          : eng.applyAction(checked, cur, act);
        const d = child === null ? 0 : solver.distanceOfState(child);
        const better = v > bestV
          || (v === bestV && v === 1 && d < bestD)     // winning: hurry
          || (v === bestV && v === -1 && d > bestD);   // losing: resist
        if (better) { bestV = v; bestCode = code; bestD = d; }
      }
      cur = eng.applyAction(checked, cur, eng.decodeAction(checked, bestCode));
      plies += 1;
    }
    const startMover = st.position.turn;
    const observed = cur.outcome.kind === 'win' ? (cur.outcome.winner === startMover ? 1 : -1) : 0;
    check(`rollout ${done}: outcome matches solve (v=${v0}, ${plies}p, ply0=${st.ply})`, observed, v0);
    // 9(i): dist is the exact minimax length -- optimal-vs-optimal play must take
    // exactly that many plies. Kills a max<->min swap in the LOSS distance update.
    if (v0 !== 0) check(`  and the rollout length equals dist`, plies, solver.distanceOfState(st));
    done += 1;
  }
  check('gold check ran on enough positions', done >= (FAST ? 4 : 10), true);
}

// --- 2b. a solver DRAW is an engine draw, not a hidden win ---------------------------
// Kills a draws-scored-+1 mutant: play a table-draw both-sides-optimal THROUGH the
// engine; the game must end by repetition/cap, never by a win.
{
  let found = 0;
  for (const st of states) {
    if (found >= 2) break;
    const solver = createSolver({ config: CONFIG });
    let v;
    try { v = solver.solve(st); } catch { continue; }
    if (v !== 0) continue;
    let cur = st, guard = 0;
    while (cur.outcome.kind === 'ongoing' && guard < 300) {
      let bestCode = null, bestV = -2;
      for (const { code, v: av } of solver.actionValues(cur)) {
        if (av > bestV) { bestV = av; bestCode = code; }
      }
      cur = eng.applyAction(checked, cur, eng.decodeAction(checked, bestCode));
      guard += 1;
    }
    check(`draw ${found}: optimal play never produces a win (ended ${cur.outcome.kind})`,
          cur.outcome.kind === 'win', false);
    found += 1;
  }
  if (found === 0) console.log('     (no draw positions in this harvest -- noted, not failed)');
}

// --- 2c. the horizon seam, both signs, as a pure unit --------------------------------
// Review finding 3: the first version returned -1 for forced losses that do not fit
// before plyCap; the engine adjudicates those as draws. Symmetric now, and pinned.
{
  check('fitting win passes through', horizonValue(1, 10, 100, 200), 1);
  check('fitting loss passes through', horizonValue(-1, 10, 100, 200), -1);
  check('unfitting WIN is exactly a draw', horizonValue(1, 30, 180, 200), 0);
  check('unfitting LOSS is exactly a draw', horizonValue(-1, 30, 180, 200), 0);
  check('a draw is untouched', horizonValue(0, -1, 199, 200), 0);
  check('the boundary fits (ply+dist == plyCap)', horizonValue(1, 20, 180, 200), 1);
}

// --- 3. the blunder classifier, on a real position -----------------------------------
// Find a solved-win state where some legal move is a proven non-win; assert the
// classifier's inputs (vStar, vAfter) expose it.
{
  let shown = false;
  for (const st of states) {
    const solver = createSolver({ config: CONFIG });
    let vStar;
    try { vStar = solver.solve(st); } catch { continue; }
    if (vStar !== 1) continue;
    for (const code of eng.legalActionCodes(checked, st)) {
      const v = solver.valueOfAction(st, code);
      if (v < 1) {
        check('a win-losing move is exposed as vAfter < vStar', v < vStar, true);
        shown = true; break;
      }
    }
    if (shown) break;
  }
  check('found a real win-with-a-losing-alternative to assert on', shown, true);
}

// --- 3b. solve() on a TERMINAL state uses the mover-perspective convention -----------
// terminalValue is nearly dead code now (wins are detected as goal-row moves in both the
// table build and valueOfAction), so a sign swap there survived the whole suite. This is
// the one live path: hand solve() a state the engine has already adjudicated. The mover
// of a won terminal state is the LOSER (the winner just moved), so the value is -1.
{
  const solver = createSolver({ config: CONFIG });
  let doneT = false;
  for (const st of states) {
    for (const code of eng.legalActionCodes(checked, st)) {
      const a = eng.decodeAction(checked, code);
      if (a.kind === 'pawn' && a.to.r === checked.goalRows[st.position.turn]) {
        const terminal = eng.applyAction(checked, st, a);
        check('terminal state solves as -1 for its (losing) mover', solver.solve(terminal), -1);
        doneT = true; break;
      }
    }
    if (doneT) break;
  }
  check('found a terminal state to assert on', doneT, true);
}

// --- 4. determinism ------------------------------------------------------------------
{
  const st = states[0];
  const a = createSolver({ config: CONFIG }).solve(st);
  const b = createSolver({ config: CONFIG }).solve(st);
  check('two fresh solvers agree', a, b);
}

if (failures) { console.log(`\nFAIL (${failures})`); process.exit(1); }
console.log('\nall p0-solver checks passed');
