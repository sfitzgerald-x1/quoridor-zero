// Shared, testable core of the A2 instruments. Everything here is pure: the engine is
// passed in, nothing is fetched, nothing is written. The scripts (a2-corpus, a2-td,
// a2-census) own the I/O; this file owns the arithmetic and the game semantics, which is
// the half that has to be right.
export const A2_CONFIG = {
  ruleset: 'normal-duel-v1', rows: 9, columns: 9,
  start: { A: { r: 8, c: 4 }, B: { r: 0, c: 4 } },
  goalRows: { A: 0, B: 8 }, initialStock: { A: 10, B: 10 },
  jumpRule: 'permissive-adjacent-exit-v1', repetitionThreshold: 3, plyCap: 200,
  firstPlayer: 'A',
};

// Replay a corpus row through the real engine and hand back every to-move state.
//
// The corpus stores action codes, not serialized states, so every position an instrument
// sees is engine-produced by construction. The recorded outcome is ASSERTED here: if the
// engine under the corpus has changed, this throws instead of quietly measuring a
// different game than the one that was recorded.
export function replay(eng, checked, row) {
  let state = eng.createInitialState(checked);
  const states = [];
  for (const code of row.actions) {
    states.push(state);
    state = eng.applyAction(checked, state, eng.decodeAction(checked, code));
  }
  if (state.outcome.kind !== row.outcome) {
    throw new Error(`corpus replay mismatch on seed ${row.seed}: engine says ${state.outcome.kind}, corpus says ${row.outcome}`);
  }
  if (row.winner != null && (state.outcome.winner ?? null) !== row.winner) {
    throw new Error(`corpus replay winner mismatch on seed ${row.seed}: engine says ${state.outcome.winner}, corpus says ${row.winner}`);
  }
  return { states, final: state };
}

// The game's result from the perspective of the side to move in `state` -- the same
// convention the value head is trained in, and the same one the solver reports (see
// p0-race-solver's terminal value, which reads the identical field).
//
// The side to move is `state.position.turn`. There is no `state.turn`: reading it yields
// undefined, every comparison against it is false, and this function then returns -1 for
// EVERY position -- a whole run of terminal-calibration numbers that are wrong and still
// look plausible. The first draft did exactly that and the oracle test below caught it. A
// ply-capped game is a draw, which is what the engine's own semantics and the solver's
// horizon both say; scoring it as a loss for the side to move would punish whichever net
// happened to be on move at ply 200.
export function outcomeFor(state, final) {
  if (final.outcome.kind === 'ongoing') return 0;
  const w = final.outcome.winner;
  if (w === undefined || w === null) return 0;
  return w === state.position.turn ? 1 : -1;
}

// The instrument itself. Mover-perspective values alternate sign along a game, so a
// perfect value function scores 0 on a value-preserving move; noise and blunders both
// push it up, which is why the corpus is frozen (moves common-mode) and why the oracle
// cross-check exists (to show it tracks real error).
export function tdOf(vNow, vNext) { return Math.abs(vNow + vNext); }

export const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
export const median = (a) => {
  if (!a.length) return null;
  const s = [...a].sort((x, y) => x - y); const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
export const pearson = (xs, ys) => {
  const n = xs.length; if (n < 3 || ys.length !== n) return null;
  const mx = mean(xs), my = mean(ys);
  let num = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i += 1) { const a = xs[i] - mx, b = ys[i] - my; num += a * b; dx += a * a; dy += b * b; }
  return dx > 0 && dy > 0 ? num / Math.sqrt(dx * dy) : null;
};

// Jensen-Shannon divergence between two policies over a state's LEGAL actions -- a
// bounded, symmetric "how differently do these two nets see this position". Symmetric
// matters: plain KL would answer a different question depending on which net was named
// first, and the gap map has no privileged net. Restricted to legal actions because the
// server returns raw unmasked logits over all 209 codes and the illegal tail is noise
// neither net was ever trained to shape.
export function jsd(pa, pb, legal) {
  let out = 0;
  for (const code of legal) {
    const p = Math.max(pa[code], 1e-12), q = Math.max(pb[code], 1e-12), m = 0.5 * (p + q);
    out += 0.5 * p * Math.log(p / m) + 0.5 * q * Math.log(q / m);
  }
  return out;
}

// Score -> Elo. Undefined at a clean sweep, so the score is clamped just inside the range
// implied by the sample size: the report then degrades to a bound instead of printing
// Infinity, which is what a sweep actually licenses.
export function scoreToElo(score, games) {
  const eps = 0.5 / (games + 1);
  const c = Math.min(Math.max(score, eps), 1 - eps);
  return -400 * Math.log10(1 / c - 1);
}

// The readout for a PAIRED match. `pairScores` holds A's mean score in each pair, so a
// pair -- not a game -- is the unit of observation.
//
// That choice is the whole point. The two games of a pair share an opening and a seed and
// differ only in seating; they are not independent. Computing the interval over GAMES
// would divide by roughly twice the effective sample size and narrow it by about sqrt(2),
// which manufactures significance at exactly the margins this experiment is trying to
// resolve. Seat-swapping within the pair is also what cancels the first-move advantage,
// measured at 0.581 here and larger than any effect being hunted.
export function pairedMatchStats(pairScores, { z = 1.959963985 } = {}) {
  const n = pairScores.length;
  if (n === 0) return null;
  const games = 2 * n;
  const mean = pairScores.reduce((x, y) => x + y, 0) / n;
  const variance = n > 1
    ? pairScores.reduce((acc, s) => acc + (s - mean) ** 2, 0) / (n - 1)
    : 0;
  const se = Math.sqrt(variance / n);
  const lo = mean - z * se;
  const hi = mean + z * se;
  return {
    pairs: n, games, scoreA: mean, se, ci95: [lo, hi],
    eloDelta: scoreToElo(mean, games),
    eloCi95: [scoreToElo(lo, games), scoreToElo(hi, games)],
    // Stated in the artefact rather than left to the reader: a delta is only a result if
    // the interval excludes an even split.
    significant: lo > 0.5 || hi < 0.5,
  };
}
