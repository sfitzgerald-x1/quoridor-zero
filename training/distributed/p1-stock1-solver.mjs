// A1: the exact oracle extended from "both stocks 0" to "TOTAL stock <= 1" -- the strata
// (A=0,B=1) and (A=1,B=0), where exactly one player still holds exactly one wall. (1,1)
// is out of scope: it needs placements^2 stock-0 child tables per configuration.
//
// THE SHAPE OF THE ALGORITHM, because an informal "one lookup into the solved stock-0
// table" version of this was wrong and was caught in review. Inside a total-stock-1
// position the PAWN moves lead to other total-stock-1 positions with the SAME wall
// configuration, so the values in the stratum are mutually dependent and need a full
// retrograde over the stratum's own graph. Only the WALL PLACEMENT leaves: spending the
// last wall lands in a total-stock-0 position under a NEW configuration W+w, which the
// existing P0 machinery solves as its own table. So:
//
//   1. enumerate the stratum (pawnA x pawnB x turn, same skip rules as buildTable: a
//      pawn already on its goal row is terminal, a == b is impossible),
//   2. pawn edges stay in-stratum; every legal placement w is an EXIT edge, pre-labelled
//      with the NEGATED stock-0 value of the child under W+w (~40-70 child tables, one
//      per legal placement, built and cached by the P0 solver),
//   3. run the same degree-counter retrograde as buildTable with those exits already
//      known, unknown -> draw at the end,
//   4. propagate DISTANCE across the boundary (an exit's distance is the child's + 1),
//      because the ply-cap seam needs it, and keep horizonValue SYMMETRIC -- an
//      unfitting forced win AND an unfitting forced loss are both exactly 0.
//
// One thing (3) needs that P0's version does not: a BUCKET QUEUE. P0 seeds every win at
// distance 1 (a move onto the goal row), so a plain FIFO visits states in nondecreasing
// distance order and the first label a state gets is its minimum. Here the seeds are
// wins at distance 1 AND wins through an exit at distance childDist+1, so the seed
// distances are mixed; a FIFO would hand a state the first winning distance it happens
// to meet rather than the shortest. Distances are load-bearing twice over -- the gold
// rollout asserts the rollout length equals dist, and horizonValue reads dist to decide
// whether a win fits before plyCap -- so wins are labelled on POP from the bucket for
// their distance, which restores the "shortest first" invariant exactly.
//
// A drawing exit is the other asymmetry. A state whose pawn moves all hand the opponent
// a win is normally a LOSS; if it also has a placement that only draws, the mover takes
// the draw and the state is a DRAW. drawExit[] blocks the loss label for exactly that.
import { createSolver, Unsolved, horizonValue, syntheticState } from './p0-race-solver.mjs';

const eng = await import('../../js/normal-duel-engine.mjs');

export function totalStock(state) {
  const s = state.position.stock;
  return s.A + s.B;
}

// The player still holding a wall, or null when neither does. The stratum is keyed on it
// because (A=1,B=0) and (A=0,B=1) over the same walls are DIFFERENT games: the placement
// edges hang off the holder's states only.
export function wallHolder(state) {
  const s = state.position.stock;
  if (s.A > 0 && s.B > 0) return null;
  return s.A > 0 ? 'A' : s.B > 0 ? 'B' : null;
}

// P0's inDomain is PER-PLAYER (stock.A <= max && stock.B <= max), which at max 1 would
// also admit (1,1) -- a stratum this solver cannot answer. This one is on the TOTAL.
export function inTotalStockDomain(state, { maxTotalStock = 1 } = {}) {
  return state.outcome.kind === 'ongoing' && totalStock(state) <= maxTotalStock;
}

export function createStock1Solver({ config, base, fastUniverse = true } = {}) {
  const checked = eng.validateConfig(config);
  const N = checked.rows * checked.columns;
  // The stock-0 machinery, shared: its per-wall-set table cache is what makes the exit
  // edges affordable, and passing `base` in lets one process amortise it across strata.
  const p0 = base ?? createSolver({ config, fastUniverse });
  const strata = new Map(); // `${walls}|${holder}` -> {value, dist, ...}

  const idx = (a, b, t) => ((a * N) + b) * 2 + (t === 'A' ? 0 : 1);
  const otherOf = (t) => (t === 'A' ? 'B' : 'A');

  // The stratum's universe and its edges, straight from the engine. Both branches ask the
  // same question and both throw for a position outside the universe (a pawn walled off
  // from its goal row); the fast one skips the two validateState passes that the
  // state-level API runs per cell, which on a stratum whose mover holds a wall -- 128
  // placement candidates, two path searches each -- is the difference between 17 s and a
  // minute. p1-solver.test.mjs pins the two against each other cell by cell.
  function codesAt(pawns, turn, wallsSorted, stock) {
    if (fastUniverse) {
      return eng.legalPositionActionCodes(checked, { pawns, walls: wallsSorted, stock, turn });
    }
    return eng.legalActionCodes(checked, syntheticState(checked, pawns, turn, wallsSorted, stock));
  }

  function buildStratum(wallsSorted, holder) {
    const stock = { A: holder === 'A' ? 1 : 0, B: holder === 'B' ? 1 : 0 };
    const childStock = { A: 0, B: 0 };
    const size = N * N * 2;
    const value = new Int8Array(size).fill(2);    // 2 = unknown -> draw at the end
    const dist = new Int32Array(size).fill(-1);
    const succ = new Array(size);                 // IN-STRATUM successors only
    const degree = new Int32Array(size).fill(-1); // -1 = not in the universe
    // noLoss: this state has an option that is NOT a win for the opponent -- a drawing
    // placement, a winning placement, or a move onto the goal row -- so the degree counter
    // must never label it a LOSS however its pawn successors turn out. Without it a state
    // holding a distance-10 winning placement whose only pawn move loses in 2 gets
    // labelled a LOSS while its win claim is still sitting in bucket 10.
    const noLoss = new Uint8Array(size);
    const drawExit = new Uint8Array(size);        // a placement that only draws
    const lossExit = new Int32Array(size).fill(-1); // longest losing placement, for dist
    const immediateWin = new Int32Array(size).fill(-1); // shortest goal move / winning placement
    const buckets = [];                           // buckets[d] = states claiming distance d
    const pushAt = (i, d) => { (buckets[d] ??= []).push(i); };
    let stuck = 0;
    let exitEdges = 0;

    // Child tables are keyed on the placement text and built on first use. The child's
    // wall list comes back from normalizePosition so it carries the ENGINE's ordering --
    // p0's cache is keyed on walls.join(','), and an unsorted list would build the same
    // board twice under two keys.
    const childTables = new Map();
    function childTableFor(wallText, pawns) {
      let t = childTables.get(wallText);
      if (t === undefined) {
        const childPosition = eng.normalizePosition(checked, {
          pawns, walls: [...wallsSorted, wallText], stock: childStock, turn: 'A',
        });
        t = p0.rawTable(childPosition.walls);
        childTables.set(wallText, t);
      }
      return t;
    }

    for (let a = 0; a < N; a += 1) {
      for (let b = 0; b < N; b += 1) {
        if (a === b) continue;
        const pa = { r: Math.floor(a / checked.columns), c: a % checked.columns };
        const pb = { r: Math.floor(b / checked.columns), c: b % checked.columns };
        if (pa.r === checked.goalRows.A || pb.r === checked.goalRows.B) continue;
        for (const turn of ['A', 'B']) {
          let codes;
          try { codes = codesAt({ A: pa, B: pb }, turn, wallsSorted, stock); } catch { continue; }
          const i = idx(a, b, turn);
          const goal = checked.goalRows[turn];
          const nextTurn = otherOf(turn);
          const out = [];
          let winDist = -1;                       // -1 = no winning move found yet
          for (const code of codes) {
            const act = eng.decodeAction(checked, code);
            if (act.kind === 'pawn') {
              if (act.to.r === goal) { if (winDist < 0 || winDist > 1) winDist = 1; continue; }
              const to = act.to.r * checked.columns + act.to.c;
              out.push(idx(turn === 'A' ? to : a, turn === 'B' ? to : b, nextTurn));
              continue;
            }
            // EXIT: the holder spends its last wall. The child is a total-stock-0
            // position under W+w with the pawns where they are and the turn flipped --
            // exactly one entry of a table P0 already knows how to build.
            const t = childTableFor(act.wall, { A: pa, B: pb });
            const j = t.index(a, b, nextTurn);
            const cv = t.value[j];
            // The two universes are the same predicate (both pawns have a path under
            // W+w); the engine just called the placement legal here, so the child MUST
            // be enumerated. A sentinel means the two enumerations disagree -- an
            // instrument defect, never a draw.
            if (cv === 2) throw new Unsolved('placement child outside the stock-0 universe');
            exitEdges += 1;
            const d = t.dist[j] + 1;              // ACROSS the boundary: child's + 1
            if (cv === -1) { if (winDist < 0 || d < winDist) winDist = d; }
            else if (cv === 0) drawExit[i] = 1;
            else if (d > lossExit[i]) lossExit[i] = d;
          }
          succ[i] = out;
          degree[i] = out.length;
          if (drawExit[i]) noLoss[i] = 1;
          if (winDist >= 0) { noLoss[i] = 1; immediateWin[i] = winDist; pushAt(i, winDist); } // a CLAIM, labelled on pop
          else if (out.length === 0 && !noLoss[i]) {
            // No pawn move survives and no placement draws. A pawn move always exists in
            // a valid position (a mover boxed in implies a pawn with no goal path, which
            // normalizePosition rejects), so the first arm is unreachable and the second
            // is the same "the universe is wrong" assertion P0 makes -- kept explicit so
            // a real one cannot be mislabelled as a loss.
            if (lossExit[i] >= 0) { value[i] = -1; dist[i] = lossExit[i]; pushAt(i, dist[i]); }
            else stuck += 1;
          }
        }
      }
    }

    const pred = new Array(size);
    for (let i = 0; i < size; i += 1) {
      if (degree[i] < 0 || !succ[i]) continue;
      for (const j of succ[i]) { (pred[j] ??= []).push(i); }
    }

    // Backward induction, buckets ascending so a win is labelled at its SHORTEST claim.
    // Every insertion lands strictly above the bucket being drained (a win claims
    // dist[j]+1; a loss claims a resistance that is at least dist[j]+1 because j is one of
    // the options it maximises over), so one forward pass over a growing array is a
    // complete priority queue here.
    const done = new Uint8Array(size);
    for (let d = 0; d < buckets.length; d += 1) {
      const bucket = buckets[d];
      if (!bucket) continue;
      for (let qi = 0; qi < bucket.length; qi += 1) {
        const j = bucket[qi];
        if (done[j]) continue;
        if (value[j] === 2) { value[j] = 1; dist[j] = d; } // shortest win, by bucket order
        else if (dist[j] !== d) continue;                  // a stale, longer claim
        done[j] = 1;
        for (const i of (pred[j] ?? [])) {
          if (value[i] !== 2) continue;
          if (value[j] === -1) {                // a child that LOSES for its mover -> I win
            // A CLAIM, not a label. Labelling here would freeze this distance even when a
            // shorter winning placement is still queued in this very bucket -- the gold
            // rollouts came in one ply UNDER dist on 3 of 4 boards until this became a
            // claim. The pop applies the shortest claim; the rest go stale.
            pushAt(i, dist[j] + 1);
          } else {                              // that child is a win for THEM
            degree[i] -= 1;
            if (degree[i] === 0 && !noLoss[i]) { // every option hands them a win -> I lose
              // The longest resistance, counted in plies FROM HERE. lossExit already is
              // (child's dist + 1) because a placement's cost was added when the exit was
              // read; a pawn successor's dist still needs its +1. Adding one to the max of
              // the two raw numbers -- the obvious way to write this -- charges the
              // placement twice, and only bites when the stubbornest option IS a
              // placement, which is why the gold rollouts missed it and the cell audit
              // below did not.
              let worst = lossExit[i];
              for (const k of succ[i]) worst = Math.max(worst, dist[k] + 1);
              value[i] = -1; dist[i] = worst; pushAt(i, dist[i]);
            }
          }
        }
      }
    }
    for (let i = 0; i < size; i += 1) if (value[i] === 2 && degree[i] >= 0) value[i] = 0;
    if (stuck > 0) throw new Error(`${stuck} stuck positions in the stratum`);

    // BELLMAN AUDIT over every enumerated cell, not just the lines a gold rollout happens
    // to walk. The bucket ordering here is subtle -- an earlier draft labelled wins
    // eagerly and came out one ply long on three of four boards -- and a mislabelled cell
    // no rollout visits is silent wrongness in an instrument whose entire job is to be
    // trusted. One pass over the successor lists, milliseconds against a ~30 s build, so
    // it runs always: a violation means every value on this board is suspect, and the
    // oracle must fail rather than score. (It re-derives the minimax rule from the SAME
    // edges the build consumed, so it certifies the labelling, not the enumeration --
    // the rollouts and the boundary checks cover that half.)
    for (let i = 0; i < size; i += 1) {
      if (degree[i] < 0) continue;
      let best = immediateWin[i] >= 0 ? 1 : drawExit[i] ? 0 : lossExit[i] >= 0 ? -1 : -2;
      let winBest = immediateWin[i] >= 0 ? immediateWin[i] : Infinity;
      let lossWorst = lossExit[i];
      for (const j of succ[i]) {
        const v = -value[j];                      // the child's value, from MY seat
        const d = dist[j] + 1;
        if (v > best) best = v;
        if (v === 1 && d < winBest) winBest = d;
        if (v === -1 && d > lossWorst) lossWorst = d;
      }
      const wantDist = best === 1 ? winBest : best === -1 ? lossWorst : -1;
      if (value[i] !== best || dist[i] !== wantDist) {
        throw new Error(`stratum audit failed at cell ${i}: labelled ${value[i]}/${dist[i]}, `
          + `its own options give ${best}/${wantDist}`);
      }
    }
    return { value, dist, index: idx, exitEdges, childTables: childTables.size };
  }

  // Every entry point funnels through here, so the domain check lives here too: a
  // (0,3) position has a single "holder" and would otherwise build a plausible-looking
  // stratum whose exits are wrong by three walls.
  function stratumFor(state) {
    const total = totalStock(state);
    if (total !== 1) throw new Unsolved(`total stock ${total} is not a stock-1 stratum`);
    const holder = wallHolder(state);
    if (holder === null) throw new Unsolved('no single wall holder: not a total-stock-1 stratum');
    const key = `${state.position.walls.join(',')}|${holder}`;
    let t = strata.get(key);
    if (!t) { t = buildStratum([...state.position.walls], holder); strata.set(key, t); }
    return t;
  }

  function indexOf(state) {
    const p = state.position;
    return idx(p.pawns.A.r * checked.columns + p.pawns.A.c,
               p.pawns.B.r * checked.columns + p.pawns.B.c, p.turn);
  }

  // Total stock 0 dispatches to the P0 solver unchanged, so one object answers the whole
  // stock<=1 domain and a placement's child needs no special-casing by callers.
  function solve(state) {
    if (state.outcome.kind !== 'ongoing') {
      const o = state.outcome;
      return o.kind === 'win' ? (o.winner === state.position.turn ? 1 : -1) : 0;
    }
    const total = totalStock(state);
    if (total === 0) return p0.solve(state);
    if (total !== 1) throw new Unsolved(`total stock ${total} is outside the stock<=1 domain`);
    const t = stratumFor(state);
    const i = indexOf(state);
    const v = t.value[i];
    if (v === 2) throw new Unsolved('position outside the enumerated stratum');
    return horizonValue(v, t.dist[i], state.ply, checked.plyCap);
  }

  function distanceOfState(state) {
    if (totalStock(state) === 0) return p0.distanceOfState(state);
    return stratumFor(state).dist[indexOf(state)];
  }

  // The PRE-horizon label, on either side of the boundary. Reported rows want to know
  // that a 0 is a cap-clipped win rather than a real draw, and the horizon seam cannot be
  // tested at all without a way to see what the table said before it was clipped.
  function rawAt(state) {
    if (state.outcome.kind !== 'ongoing') {
      const o = state.outcome;
      return { value: o.kind === 'win' ? (o.winner === state.position.turn ? 1 : -1) : 0, dist: 0 };
    }
    const total = totalStock(state);
    if (total > 1) throw new Unsolved(`total stock ${total} is outside the stock<=1 domain`);
    const t = total === 0 ? p0.rawTable(state.position.walls) : stratumFor(state);
    const i = indexOf(state);
    if (t.value[i] === 2) throw new Unsolved('position outside the enumerated universe');
    return { value: t.value[i], dist: t.dist[i] };
  }

  // Value AFTER an action, from the MOVER's perspective. A placement and a pawn move take
  // the same route on purpose: the child's value is read at the CHILD's real ply, so the
  // horizon is applied once, at the ply the engine would actually adjudicate.
  function valueOfAction(state, actionCode) {
    const act = eng.decodeAction(checked, actionCode);
    if (act.kind === 'pawn' && act.to.r === checked.goalRows[state.position.turn]) return 1;
    return -solve(eng.applyAction(checked, state, act));
  }

  function actionValues(state) {
    const out = [];
    for (const code of eng.legalActionCodes(checked, state)) {
      out.push({ code, v: valueOfAction(state, code) });
    }
    return out;
  }

  return { solve, valueOfAction, distanceOfState, actionValues, rawAt, base: p0,
           stats: () => ({ strata: strata.size, ...p0.stats() }) };
}
