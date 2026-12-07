// The A2 instruments must be right before they judge anything. Run:
//   node distributed/a2-lib.test.mjs
//
// The case this file exists for is the METRIC'S SEMANTICS. |v(s_t) + v(s_{t+1})| is
// claimed to be zero for a perfect value function on a value-preserving move and large
// on a blunder. That claim is not obvious -- it rests on the value head, the solver and
// the engine all agreeing on whose perspective a value is from -- and if the convention
// is off by a sign the instrument reports garbage that still looks like a plausible
// number. So it is checked against ground truth: the P0 oracle is used AS the value
// function, and the identity is required to hold exactly (0 on optimal play, 2 on a
// thrown win). A sign-flipped convention scores 2 where it should score 0 and cannot
// survive that.
//
// Every state is engine-produced (random self-play with the uniform stub), never
// hand-built: validateState enforces wall and stock conservation, so hand fixtures are
// fantasy states -- the lesson P0 already paid for.
import { createSolver, inDomain, Unsolved } from './p0-race-solver.mjs';
import { A2_CONFIG, replay, outcomeFor, tdOf, mean, median, pearson, jsd,
         scoreToElo, pairedMatchStats } from './a2-lib.mjs';

const eng = await import('../../js/normal-duel-engine.mjs');
const search = await import('../../js/normal-duel-gumbel-search.mjs');
const checked = eng.validateConfig(A2_CONFIG);

let failures = 0;
function check(name, got, want) {
  const ok = JSON.stringify(got) === JSON.stringify(want);
  if (ok) console.log(`ok   ${name}`);
  else { failures += 1; console.log(`FAIL ${name}\n       got  ${JSON.stringify(got)}\n       want ${JSON.stringify(want)}`); }
}
function checkThrows(name, fn, pattern) {
  try { fn(); failures += 1; console.log(`FAIL ${name} -- did not throw`); }
  catch (err) {
    if (pattern.test(err.message)) console.log(`ok   ${name}`);
    else { failures += 1; console.log(`FAIL ${name} -- wrong error: ${err.message}`); }
  }
}

// --- corpus rows, produced the way a2-corpus.mjs produces them (minus the network) ----
const FAST = process.env.A2_FAST === '1';
function corpusRow(seed) {
  const game = search.selfPlayGame({ config: checked, simulations: 8, maxConsidered: 6, seed: seed >>> 0 });
  let st = eng.createInitialState(checked);
  const actions = [];
  for (const ply of game.plies) { actions.push(ply.actionCode); st = eng.applyAction(checked, st, eng.decodeAction(checked, ply.actionCode)); }
  return { row: { seed, actions, plies: actions.length, outcome: st.outcome.kind,
                  winner: st.outcome.winner ?? null, finalPly: st.ply }, final: st };
}
const rows = [];
for (let g = 0; g < (FAST ? 6 : 20); g += 1) rows.push(corpusRow(47000 + g));
check('self-play produced corpus rows', rows.length > 0 && rows[0].row.actions.length > 0, true);

// --- 1. replay is faithful, and says so loudly when it is not ------------------------
{
  let allMatch = true;
  for (const { row, final } of rows) {
    const { states, final: replayed } = replay(eng, checked, row);
    if (states.length !== row.actions.length) allMatch = false;
    if (replayed.outcome.kind !== final.outcome.kind) allMatch = false;
    if (replayed.positionKey !== final.positionKey) allMatch = false;
  }
  check('replay reproduces every game exactly', allMatch, true);

  // The integrity check is the whole reason the corpus stores actions rather than
  // serialized states: an engine that drifted under a stored corpus would otherwise
  // measure a different game in silence.
  const decisive = rows.find((r) => r.row.outcome !== 'ongoing');
  if (decisive) {
    checkThrows('a corpus whose recorded outcome is wrong is refused',
      () => replay(eng, checked, { ...decisive.row, outcome: 'ongoing' }), /replay mismatch/);
    checkThrows('a corpus whose recorded winner is wrong is refused',
      () => replay(eng, checked, { ...decisive.row, winner: decisive.row.winner === 'A' ? 'B' : 'A' }), /winner mismatch/);
  } else console.log('ok   (no decisive game in this harvest -- outcome checks noted, not run)');
}

// --- 2. whose perspective a value is from -------------------------------------------
{
  const decisive = rows.find((r) => r.row.outcome !== 'ongoing');
  if (decisive) {
    const { states, final } = replay(eng, checked, decisive.row);
    const last = states[states.length - 1];
    // The player who moved last is the player who won: from that state's mover, +1.
    check('outcomeFor gives +1 to the side that made the winning move', outcomeFor(last, final), 1);
    // And it must alternate: consecutive to-move states are opposite sides.
    const alternates = states.every((s, i) => i === 0 || outcomeFor(s, final) === -outcomeFor(states[i - 1], final));
    check('outcomeFor alternates along the game', alternates, true);
  }
  const capped = rows.find((r) => r.row.outcome === 'ongoing');
  if (capped) {
    const { states, final } = replay(eng, checked, capped.row);
    check('a ply-capped game is a draw for whoever is on move', outcomeFor(states[states.length - 1], final), 0);
  } else console.log('ok   (no ply-capped game in this harvest -- draw case noted, not run)');
}

// --- 3. THE METRIC, against ground truth ---------------------------------------------
// The oracle is used as the value function. On an optimally played transition out of a
// solved position the identity must hold EXACTLY; on a move that throws the win it must
// register the full swing. This is what separates "TD means something" from "TD is a
// number that happens to correlate with strength".
{
  const solver = createSolver({ config: A2_CONFIG });
  let optimalChecked = 0, optimalZero = 0, blunderChecked = 0, blunderTwo = 0;
  outer:
  for (const { row } of rows) {
    const { states } = replay(eng, checked, row);
    for (const st of states) {
      if (!inDomain(st, { maxStock: 0 }) || st.ply < 20) continue;
      let vs;
      try { vs = solver.actionValues(st); } catch (err) { if (err instanceof Unsolved) continue; throw err; }
      if (!vs.length) continue;
      const best = Math.max(...vs.map((x) => x.v));
      const worst = Math.min(...vs.map((x) => x.v));
      const vNow = best;   // the value of the position IS the value of its best action
      for (const [pick, tag] of [[best, 'optimal'], [worst, 'blunder']]) {
        const move = vs.find((x) => x.v === pick);
        const next = eng.applyAction(checked, st, eng.decodeAction(checked, move.code));
        if (next.outcome.kind !== 'ongoing') continue;   // terminal: covered by outcomeFor
        let vNext;
        try { vNext = solver.solve(next); } catch (err) { if (err instanceof Unsolved) continue; throw err; }
        const td = tdOf(vNow, vNext);
        if (tag === 'optimal') { optimalChecked += 1; if (td === 0) optimalZero += 1; }
        else if (worst !== best) { blunderChecked += 1; if (td === 2) blunderTwo += 1; }
      }
      if (optimalChecked >= (FAST ? 5 : 25) && blunderChecked >= (FAST ? 3 : 10)) break outer;
    }
  }
  check('TD is exactly 0 across every optimal transition', [optimalChecked > 0, optimalZero === optimalChecked],
        [true, true]);
  if (blunderChecked > 0) {
    check('TD is exactly 2 across every thrown win', blunderTwo === blunderChecked, true);
  } else console.log('ok   (no value-changing alternative in this harvest -- blunder case noted, not run)');
  console.log(`     (${optimalChecked} optimal and ${blunderChecked} blunder transitions checked against the oracle)`);
}

// --- 4. the summary arithmetic --------------------------------------------------------
{
  check('median of an even-length sample', median([1, 2, 3, 4]), 2.5);
  check('median of an odd-length sample', median([3, 1, 2]), 2);
  check('mean', mean([1, 2, 3]), 2);
  check('empty samples report null, not zero', [median([]), mean([])], [null, null]);
  check('pearson is +1 on a perfect line', Math.round(pearson([1, 2, 3, 4], [2, 4, 6, 8]) * 1e6) / 1e6, 1);
  check('pearson is -1 when reversed', Math.round(pearson([1, 2, 3, 4], [8, 6, 4, 2]) * 1e6) / 1e6, -1);
  check('pearson declines a constant column', pearson([1, 1, 1, 1], [1, 2, 3, 4]), null);
  check('pearson declines too few points', pearson([1, 2], [2, 4]), null);
  check('tdOf is symmetric and non-negative', [tdOf(0.5, -0.5), tdOf(-0.5, 0.5), tdOf(1, 1)], [0, 0, 2]);
}

// --- 5. policy divergence -------------------------------------------------------------
{
  const legal = [0, 1, 2];
  const same = new Float32Array(209); same[0] = 0.5; same[1] = 0.25; same[2] = 0.25;
  const other = new Float32Array(209); other[0] = 0.25; other[1] = 0.25; other[2] = 0.5;
  check('identical policies diverge by 0', jsd(same, same, legal), 0);
  check('jsd is symmetric', Math.abs(jsd(same, other, legal) - jsd(other, same, legal)) < 1e-12, true);
  check('disagreement is positive', jsd(same, other, legal) > 0, true);
  // Bounded by ln 2: disjoint support is the most two policies can differ, and a metric
  // that ran away past that bound would make one outlying position dominate a bucket.
  const p1 = new Float32Array(209); p1[0] = 1;
  const p2 = new Float32Array(209); p2[1] = 1;
  check('disjoint policies sit at the ln2 bound', Math.abs(jsd(p1, p2, legal) - Math.LN2) < 1e-6, true);
  // Only legal actions count: the server returns raw logits over all 209 codes, so an
  // illegal-tail difference must not register as disagreement.
  const q1 = new Float32Array(209); q1[0] = 0.5; q1[1] = 0.5; q1[200] = 0.9;
  const q2 = new Float32Array(209); q2[0] = 0.5; q2[1] = 0.5; q2[201] = 0.9;
  check('illegal actions are ignored', jsd(q1, q2, [0, 1]), 0);
}


// --- 6. the paired-match readout ------------------------------------------------------
// This is the PRIMARY gate for the wall-phase A/B, so its arithmetic decides whether a
// lever ships. The case it exists for is the unit of observation: the two games of a pair
// share a seed and an opening and differ only in seating, so they are not independent.
// Computing the interval over GAMES instead of PAIRS narrows it by about sqrt(2) and
// manufactures significance exactly at the margins this experiment is trying to resolve.
{
  check('an even split is 0 Elo', Math.round(scoreToElo(0.5, 1000)), 0);
  // 0.75 is the textbook +191; if this drifts the Elo formula has been edited.
  check('0.75 is about +191 Elo', Math.round(scoreToElo(0.75, 1000)), 191);
  check('losing is the mirror of winning',
        Math.round(scoreToElo(0.25, 1000) + scoreToElo(0.75, 1000)), 0);
  // A clean sweep has no finite Elo; it must degrade to a BOUND, not Infinity, or the
  // report is unreadable exactly when the result is strongest.
  check('a sweep is a finite bound, not Infinity',
        Number.isFinite(scoreToElo(1, 200)), true);
  check('and the bound grows with the sample',
        scoreToElo(1, 2000) > scoreToElo(1, 200), true);

  // All pairs drawn: no evidence either way.
  const flat = pairedMatchStats(new Array(200).fill(0.5));
  check('all-draws is not significant', flat.significant, false);
  check('all-draws is 0 Elo', Math.round(flat.eloDelta), 0);
  check('the unit is the pair, and games is twice it', [flat.pairs, flat.games], [200, 400]);

  // A real, consistent edge: 60% of pairs won outright, the rest drawn.
  const edge = [...new Array(120).fill(1), ...new Array(80).fill(0.5)];
  const st = pairedMatchStats(edge);
  check('a consistent edge is significant', st.significant, true);
  check('and the Elo delta is positive', st.eloDelta > 0, true);
  check('the interval is ordered and brackets the estimate',
        st.ci95[0] < st.scoreA && st.scoreA < st.ci95[1], true);

  // THE CASE THIS FILE EXISTS FOR: the same games scored per-GAME would have a smaller
  // standard error than scored per-PAIR whenever the two seats agree, because pairing
  // removes variance that the game-level view keeps. Here every pair is internally
  // consistent (both seats give the same score), so the per-pair spread is the honest
  // one and a per-game calculation on 2x the n would report a tighter interval for the
  // same evidence.
  const perPairSe = st.se;
  const asGames = edge.flatMap((s) => [s, s]);
  const gm = asGames.reduce((a, b) => a + b, 0) / asGames.length;
  const gVar = asGames.reduce((a, s) => a + (s - gm) ** 2, 0) / (asGames.length - 1);
  const perGameSe = Math.sqrt(gVar / asGames.length);
  check('treating games as independent would understate the error', perGameSe < perPairSe, true);

  // A single pair cannot support an interval, and must not claim one.
  const one = pairedMatchStats([1]);
  check('one pair reports no spread', one.se, 0);
  check('an empty match is null, not a fabricated zero', pairedMatchStats([]), null);
}

console.log(failures === 0 ? '\nall ok' : `\n${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
