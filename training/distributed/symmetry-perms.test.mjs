// The permutations in distributed/symmetry-perms.json, re-derived from scratch.
//
// Run: node distributed/symmetry-perms.test.mjs \
//        distributed/symmetry-perms.json
//
// WHY THIS FILE EXISTS. test_symmetry.py derives every one of its expectations from the
// same JSON it is checking, so it is self-consistent by construction: it pins that the
// four elements form a group, that each is an involution or a bijection, that mass and
// legality are conserved. A CONSISTENTLY WRONG pair passes all of it. Review built one
// -- both transforms treating the vertical-wall plane's anchors as cells rather than
// edges -- and only the sha256 pin fired. Since updating that pin is exactly what a
// legitimate regeneration does, the exactness claim had no in-repo reproduction at all.
//
// So this derives the answer independently and twice over:
//   (a) analytically, all 810 feature and 209 policy indices from NN_PLANE_LAYOUT and
//       the engine's action codec, and
//   (b) empirically, by replaying transformed games through the REAL engine and
//       comparing encodeState and legalActionMask ply by ply. The swap case replays
//       under `firstPlayer: 'B'`, which is the ply-parity shift the transform induces.
//
// Deliberate sabotage of the anchors (V off-by-one, dropped flip, H row off-by-one) is
// caught by 5, 1 and 4 checks respectively.
import { readFileSync } from 'node:fs';
import {
  validateConfig, createInitialState, legalActionCodes, decodeAction, encodeAction,
  applyAction, legalActionMask, edgeBlocked
} from '../../js/normal-duel-engine.mjs';
import { encodeState } from '../../js/normal-duel-nn-encoding.mjs';

const permsFile = process.argv[2] ?? new URL('./symmetry-perms.json', import.meta.url);
const PERMS = JSON.parse(readFileSync(permsFile, 'utf8'));
const N = 9, CELLS = 81, PLANES = 10, F = 810, P = 209;
let fails = 0;
const ok = (label, cond, extra = '') => {
  if (!cond) { fails += 1; console.log(`FAIL ${label} ${extra}`); }
  else console.log(`ok   ${label}`);
};

const cfg = (firstPlayer) => validateConfig({
  ruleset: 'normal-duel-v1', rows: 9, columns: 9,
  start: { A: { r: 8, c: 4 }, B: { r: 0, c: 4 } },
  goalRows: { A: 0, B: 8 }, initialStock: { A: 10, B: 10 },
  jumpRule: 'permissive-adjacent-exit-v1', repetitionThreshold: 3,
  plyCap: 200, firstPlayer,
});
const CFG_A = cfg('A'), CFG_B = cfg('B');

// ---------------------------------------------------------------- (a) analytic
// Plane semantics, straight from NN_PLANE_LAYOUT:
//   0 mover_pawn      cell (r,c)
//   1 opponent_pawn   cell (r,c)
//   2 wall_horizontal cell (r,c) = the edge (r,c)-(r+1,c)     [row 8 always 0]
//   3 wall_vertical   cell (r,c) = the edge (r,c)-(r,c+1)     [col 8 always 0]
//   4 mover_stock     constant
//   5 opponent_stock  constant
//   6 goal_proximity  row gradient toward goalRows[mover]
//   7 side_to_move    constant, 1 iff A to move
//   8 mover_path_distance
//   9 opponent_path_distance
// A cell plane transforms as the cell does.  wall_horizontal's anchor is the
// UPPER row of the pair, so a transform that reverses rows sends r -> 7-r; the
// column is a plain cell column.  wall_vertical's anchor is the LEFT column of
// the pair, so a transform that reverses columns sends c -> 7-c.
const cellMap = {                    // (r,c) of the SOURCE that lands on (r,c)
  mirror: (r, c) => [r, 8 - c],
  swap: (r, c) => [8 - r, 8 - c],
};
const wallHMap = {                   // horizontal-wall plane anchors
  mirror: (r, c) => [r, 8 - c],
  swap: (r, c) => (r === 8 ? [8, 8 - c] : [7 - r, 8 - c]),
};
const wallVMap = {                   // vertical-wall plane anchors
  mirror: (r, c) => (c === 8 ? [r, 8] : [r, 7 - c]),
  swap: (r, c) => (c === 8 ? [8 - r, 8] : [8 - r, 7 - c]),
};
function derivedFeatures(kind) {
  const perm = new Array(F);
  for (let p = 0; p < PLANES; p += 1) {
    const map = p === 2 ? wallHMap[kind] : p === 3 ? wallVMap[kind] : cellMap[kind];
    for (let r = 0; r < N; r += 1) for (let c = 0; c < N; c += 1) {
      const [sr, sc] = map(r, c);
      perm[p * CELLS + r * N + c] = p * CELLS + sr * N + sc;
    }
  }
  return perm;
}
// Policy: codes are absolute engine action codes, so the permutation is just the
// transform expressed on actions -- derived through the ENGINE's own codec.
const actionTransform = {
  mirror: (a) => (a.kind === 'pawn'
    ? { kind: 'pawn', to: { r: a.to.r, c: 8 - a.to.c } }
    : { kind: 'wall', wall: `${a.wall[0]}-${a.wall.split('-')[1]}-${7 - Number(a.wall.split('-')[2])}` }),
  swap: (a) => (a.kind === 'pawn'
    ? { kind: 'pawn', to: { r: 8 - a.to.r, c: 8 - a.to.c } }
    : { kind: 'wall', wall: `${a.wall[0]}-${7 - Number(a.wall.split('-')[1])}-${7 - Number(a.wall.split('-')[2])}` }),
};
function derivedPolicy(kind) {
  const perm = new Array(P);
  for (let i = 0; i < P; i += 1) {
    perm[i] = encodeAction(CFG_A, actionTransform[kind](decodeAction(CFG_A, i)));
  }
  return perm;
}
for (const kind of ['mirror', 'swap']) {
  const df = derivedFeatures(kind), dp = derivedPolicy(kind);
  const jf = PERMS[kind].features, jp = PERMS[kind].policy;
  const badF = [];
  for (let i = 0; i < F; i += 1) if (df[i] !== jf[i]) badF.push(`[${i}] json=${jf[i]} derived=${df[i]} (plane ${Math.floor(i / 81)} r${Math.floor((i % 81) / 9)} c${i % 9})`);
  const badP = [];
  for (let i = 0; i < P; i += 1) if (dp[i] !== jp[i]) badP.push(`[${i}] json=${jp[i]} derived=${dp[i]}`);
  ok(`${kind}.features matches an independent derivation`, badF.length === 0, badF.slice(0, 8).join('  '));
  ok(`${kind}.policy matches an independent derivation (via engine encode/decode)`, badP.length === 0, badP.slice(0, 8).join('  '));
}
// spot values called out in the brief
const mf = PERMS.mirror.features, sf = PERMS.swap.features;
ok('mirror: pawn cell (0,0) <- (0,8)', mf[0] === 8, `got ${mf[0]}`);
ok('mirror: H-wall anchor plane2 (3,0) <- (3,8)', mf[162 + 27] === 162 + 27 + 8, `got ${mf[162 + 27]}`);
ok('mirror: V-wall anchor plane3 (0,0) <- (0,7)', sfEq(PERMS.mirror.features[243], 243 + 7), `got ${PERMS.mirror.features[243]}`);
ok('mirror: V-wall anchor plane3 col 8 fixed', mf[243 + 8] === 243 + 8, `got ${mf[243 + 8]}`);
ok('mirror: side_to_move plane maps into itself', mf.slice(567, 648).every((v) => v >= 567 && v < 648), '');
ok('swap: side_to_move plane maps into itself', sf.slice(567, 648).every((v) => v >= 567 && v < 648), '');
ok('swap: H-wall plane2 (0,0) <- (7,8)', sf[162] === 162 + 7 * 9 + 8, `got ${sf[162]}`);
ok('swap: V-wall plane3 (0,0) <- (8,7)', sf[243] === 243 + 8 * 9 + 7, `got ${sf[243]}`);
function sfEq(a, b) { return a === b; }

// ------------------------------------------------------------- (b) empirical
// Wall planes straight off the engine's edgeBlocked, for arbitrary wall sets.
function wallPlanes(config, walls) {
  const out = new Float32Array(2 * CELLS);
  for (let r = 0; r < N; r += 1) for (let c = 0; c < N; c += 1) {
    if (r + 1 < N && edgeBlocked(config, { r, c }, { r: r + 1, c }, walls)) out[r * N + c] = 1;
    if (c + 1 < N && edgeBlocked(config, { r, c }, { r, c: c + 1 }, walls)) out[CELLS + r * N + c] = 1;
  }
  return out;
}
const wallXf = {
  mirror: (w) => { const [o, r, c] = w.split('-'); return `${o}-${r}-${7 - Number(c)}`; },
  swap: (w) => { const [o, r, c] = w.split('-'); return `${o}-${7 - Number(r)}-${7 - Number(c)}`; },
};
let rng = 1234567;
const rnd = (n) => { rng = (rng * 1103515245 + 12345) & 0x7fffffff; return rng % n; };
for (const kind of ['mirror', 'swap']) {
  let bad = 0;
  for (let trial = 0; trial < 400; trial += 1) {
    const walls = new Set();
    for (let k = 0; k < 12; k += 1) {
      walls.add(`${rnd(2) ? 'H' : 'V'}-${rnd(8)}-${rnd(8)}`);      // geometry only
    }
    const base = wallPlanes(CFG_A, [...walls]);
    const img = wallPlanes(CFG_A, [...walls].map(wallXf[kind]));
    const perm = PERMS[kind].features;
    for (let i = 162; i < 405; i += 1) {                            // planes 2 and 3
      const j = perm[i];
      const gi = i - 162, gj = j - 162;
      if (img[gi] !== base[gj]) bad += 1;
    }
  }
  ok(`${kind}: wall planes agree with the engine's edgeBlocked over 400 random wall sets`, bad === 0, `${bad} mismatched cells`);
}

// Full encoding + legal mask, by replaying the transformed game through the engine.
function playout(config, seed, plies) {
  let state = createInitialState(config);
  const actions = [];
  let r = seed;
  const next = (n) => { r = (r * 1103515245 + 12345) & 0x7fffffff; return r % n; };
  const states = [state];
  for (let i = 0; i < plies; i += 1) {
    if (state.outcome.kind !== 'ongoing') break;
    const codes = legalActionCodes(config, state);
    if (!codes.length) break;
    const a = decodeAction(config, codes[next(codes.length)]);
    actions.push(a);
    state = applyAction(config, state, a);
    states.push(state);
  }
  return { states, actions };
}
for (const [kind, config2] of [['mirror', CFG_A], ['swap', CFG_B]]) {
  let badEnc = 0, badMask = 0, compared = 0;
  for (let seed = 1; seed <= 40; seed += 1) {
    const { states, actions } = playout(CFG_A, seed * 7919, 40);
    // replay the transformed action list; under `swap` the mirror-image game is
    // played in a config whose first player is B, which is exactly the ply-parity
    // shift the transform induces.
    let s2 = createInitialState(config2);
    const states2 = [s2];
    for (const a of actions) {
      s2 = applyAction(config2, s2, actionTransform[kind](a));
      states2.push(s2);
    }
    for (let k = 0; k < states.length; k += 1) {
      const s = states[k], t = states2[k];
      if (s.outcome.kind !== 'ongoing') break;
      const e1 = encodeState(CFG_A, s), e2 = encodeState(config2, t);
      const pf = PERMS[kind].features;
      const flipSet = new Set(PERMS[kind].flip || []);   // read from the FILE, not assumed
      for (let i = 0; i < F; i += 1) {
        let want = e1[pf[i]];
        if (flipSet.has(i)) want = 1 - want;
        if (Math.abs(e2[i] - want) > 1e-6) badEnc += 1;
      }
      const m1 = legalActionMask(CFG_A, s), m2 = legalActionMask(config2, t);
      const pp = PERMS[kind].policy;
      for (let i = 0; i < P; i += 1) if (m2[i] !== m1[pp[i]]) badMask += 1;
      compared += 1;
    }
  }
  ok(`${kind}: encodeState is exactly permuted over ${compared} real positions`, badEnc === 0, `${badEnc} mismatched features`);
  ok(`${kind}: engine legal mask is exactly permuted`, badMask === 0, `${badMask} mismatched entries`);
}

console.log(fails === 0 ? '\nALL SYMMETRY CHECKS PASSED' : `\n${fails} CHECK(S) FAILED`);
process.exit(fails === 0 ? 0 : 1);
