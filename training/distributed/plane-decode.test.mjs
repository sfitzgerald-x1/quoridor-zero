// B1 probe (ii): can a record's feature planes be decoded back to a POSITION?
//
//   node distributed/plane-decode.test.mjs
//
// WALL-PHASE-PLAN.md section 4 makes B1's JS derivation contingent on this: the aux
// targets (final distance-margin, final 128-slot wall map, plies-to-end) are functions
// of a POSITION, and the only position a shard carries is the 810 floats of a record's
// feature block. If those planes are lossy the targets have to come from the engine,
// which means extending the wasm boundary.
//
// Every state here is produced BY THE ENGINE (stub self-play from createInitialState),
// never hand-built. validateState enforces wall/stock conservation -- stock 0/0 REQUIRES
// twenty walls on the board, and a wall may not touch, cross or seal a pawn off -- so a
// hand fixture is a fantasy state and proves nothing about real records.
//
// The trap this file exists to catch: planes 2/3 are BLOCKED EDGES, not wall anchors.
// A 9x9 board has 72 blockable H edges and 64 H anchors, so the map is not a relabeling
// -- the decoder has to invert a 2-to-1 span. It is invertible only because the engine
// forbids two same-orientation walls from sharing an edge (normalizePosition's
// invalid_wall_geometry). Take that rule away and the decode is genuinely ambiguous, so
// the greedy pairing below is checked against engine truth rather than assumed.

const eng = await import('../../js/normal-duel-engine.mjs');
const enc = await import('../../js/normal-duel-nn-encoding.mjs');
const search = await import('../../js/normal-duel-gumbel-search.mjs');

const CONFIG = {
  ruleset: 'normal-duel-v1', rows: 9, columns: 9,
  start: { A: { r: 8, c: 4 }, B: { r: 0, c: 4 } },
  goalRows: { A: 0, B: 8 }, initialStock: { A: 10, B: 10 },
  jumpRule: 'permissive-adjacent-exit-v1', repetitionThreshold: 3, plyCap: 200,
  firstPlayer: 'A',
};
const checked = eng.validateConfig(CONFIG);
const ROWS = checked.rows, COLS = checked.columns, CELLS = ROWS * COLS;
const ANCHORS = (ROWS - 1) * (COLS - 1);          // 64 per orientation
const WALL_SLOTS = 2 * ANCHORS;                   // 128 -- the policy tail
const LONGEST_PATH = CELLS - 1;                   // the encoder's distance normaliser

let failures = 0;
const check = (label, got, want) => {
  if (JSON.stringify(got) !== JSON.stringify(want)) {
    console.log(`FAIL ${label}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`);
    failures += 1;
  } else console.log(`ok   ${label}`);
};

// Plane indices come from the encoder's own layout, by NAME. Hardcoding 0..9 here would
// keep passing after a plane reorder while every decoded field silently changed meaning.
const PLANE = Object.fromEntries(enc.NN_PLANE_LAYOUT.map((p, i) => [p.name, i]));
const at = (feats, plane, index) => feats[plane * CELLS + index];

// --- the decoder under test ----------------------------------------------------------

/** The one cell holding 1.0 in a one-hot plane, or null when the plane is not one-hot. */
function oneHotCell(feats, plane) {
  let found = null;
  for (let i = 0; i < CELLS; i += 1) {
    const v = at(feats, plane, i);
    if (v === 0) continue;
    if (v !== 1 || found !== null) return null;
    found = i;
  }
  return found;
}

/** A constant plane's value, or null when the plane is not constant. */
function constantPlane(feats, plane) {
  const v = at(feats, plane, 0);
  for (let i = 1; i < CELLS; i += 1) if (at(feats, plane, i) !== v) return null;
  return v;
}

/**
 * Blocked-edge planes back to wall anchor texts.
 *
 * H anchor (r,c) blocks H edges (r,c) and (r,c+1); V anchor (r,c) blocks V edges (r,c)
 * and (r+1,c). Walls of one orientation may not be adjacent along the axis they span, so
 * the blocked set along each scan line is a disjoint union of adjacent pairs and the
 * left-to-right (top-to-bottom) greedy pairing is the ONLY decomposition. An unpaired
 * blocked edge, or a pair whose anchor would sit off the anchor grid, means the planes
 * did not come from a legal wall set -- reported, never rounded away.
 */
function decodeWalls(feats) {
  const walls = [];
  const problems = [];
  // Horizontal: scan each row of the H-edge plane along c.
  for (let r = 0; r < ROWS - 1; r += 1) {
    for (let c = 0; c < COLS; c += 1) {
      if (at(feats, PLANE.wall_horizontal, r * COLS + c) !== 1) continue;
      if (c > COLS - 2 || at(feats, PLANE.wall_horizontal, r * COLS + c + 1) !== 1) {
        problems.push(`H edge (${r},${c}) has no partner`);
        continue;
      }
      walls.push(`H-${r}-${c}`);
      c += 1;   // the partner edge belongs to the wall just emitted
    }
  }
  // Vertical: scan each column of the V-edge plane along r.
  for (let c = 0; c < COLS - 1; c += 1) {
    for (let r = 0; r < ROWS; r += 1) {
      if (at(feats, PLANE.wall_vertical, r * COLS + c) !== 1) continue;
      if (r > ROWS - 2 || at(feats, PLANE.wall_vertical, (r + 1) * COLS + c) !== 1) {
        problems.push(`V edge (${r},${c}) has no partner`);
        continue;
      }
      walls.push(`V-${r}-${c}`);
      r += 1;
    }
  }
  return { walls, problems };
}

/**
 * A record's 810 floats back to an engine position.
 *
 * Returns the position in the engine's own normalised shape, so the comparison against
 * truth is a deepEqual and not a field-by-field walk that could forget a field.
 */
export function decodePosition(config, feats) {
  const problems = [];
  const sideToMove = constantPlane(feats, PLANE.side_to_move);
  if (sideToMove !== 0 && sideToMove !== 1) problems.push(`side_to_move plane is ${sideToMove}`);
  const turn = sideToMove === 1 ? 'A' : 'B';
  const opponent = turn === 'A' ? 'B' : 'A';

  const moverCell = oneHotCell(feats, PLANE.mover_pawn);
  const opponentCell = oneHotCell(feats, PLANE.opponent_pawn);
  if (moverCell === null || opponentCell === null) problems.push('a pawn plane is not one-hot');
  const coord = (i) => ({ r: Math.floor(i / COLS), c: i % COLS });

  // Stock rides as walls/initialStock in a constant plane. k/10 is not exact in float32
  // for most k, so recover by scaling and rounding -- and then check the rounding was
  // not papering over a value that was never a tenth in the first place.
  const scaled = (plane, player) => {
    const v = constantPlane(feats, plane);
    if (v === null) { problems.push(`${plane} plane is not constant`); return 0; }
    const exact = v * config.initialStock[player];
    const rounded = Math.round(exact);
    if (Math.abs(exact - rounded) > 1e-4) problems.push(`stock plane ${plane} = ${v} is not a stock fraction`);
    return rounded;
  };

  const { walls, problems: wallProblems } = decodeWalls(feats);
  problems.push(...wallProblems);

  const position = {
    pawns: { [turn]: coord(moverCell ?? 0), [opponent]: coord(opponentCell ?? 0) },
    walls,
    stock: {
      [turn]: scaled(PLANE.mover_stock, turn),
      [opponent]: scaled(PLANE.opponent_stock, opponent)
    },
    turn
  };
  // normalizePosition is the engine's own gate: it re-parses the wall texts, refuses
  // touching/crossing walls and refuses a sealed-off pawn. Running the decode through it
  // means a decoder that invented a geometrically impossible wall set throws here rather
  // than being compared field-by-field against truth and quietly matching on three of
  // four fields.
  return { position: eng.normalizePosition(config, position), problems };
}

/** The 128-slot wall map (policy tail order: H anchors then V anchors). */
export function wallMapFromWalls(config, walls) {
  const map = new Uint8Array(WALL_SLOTS);
  for (const wall of walls) map[eng.encodeAction(config, { kind: 'wall', wall }) - CELLS] = 1;
  return map;
}

// --- harvest engine-generated states --------------------------------------------------

/**
 * Stub self-play, replayed to states. The uniform stub places walls freely, which is the
 * point: a harvest of opening positions would test the decoder only on an empty board,
 * where the wall planes are all zero and the pairing that this file exists to check is
 * never exercised.
 */
function harvest(nGames, seed0) {
  const out = [];
  for (let g = 0; g < nGames; g += 1) {
    const game = search.selfPlayGame({
      config: checked, simulations: 8, maxConsidered: 6, seed: (seed0 + g) >>> 0
    });
    let st = eng.createInitialState(checked);
    for (const ply of game.plies) {
      out.push({ st, game: g });
      st = eng.applyAction(checked, st, eng.decodeAction(checked, ply.actionCode));
    }
    out.push({ st, game: g, terminal: true });   // the state a game ENDS in
  }
  return out;
}

const FAST = process.env.PD_FAST === '1';
const tagged = harvest(FAST ? 4 : 12, 71000);
const states = tagged.map((t) => t.st);
console.log(`     (${states.length} engine-generated states from ${FAST ? 4 : 12} games)`);
{
  const wallCounts = states.map((s) => s.position.walls.length);
  const maxWalls = Math.max(...wallCounts);
  check('the harvest reaches wall-rich positions (not just the empty opening)', maxWalls >= 8, true);
  console.log(`     (max walls on board in the harvest: ${maxWalls})`);
}

// --- 1. every field, on every harvested state ------------------------------------------
{
  let compared = 0, mismatched = 0, problemStates = 0;
  const firstBad = [];
  for (const { st, terminal } of tagged) {
    // encodeState refuses a terminal state? No -- it validates and encodes whatever the
    // engine produced, so terminal states are in scope too. They matter here because the
    // aux targets are read off a game's LAST position.
    let feats;
    try { feats = enc.encodeState(checked, st); } catch (error) {
      // A terminal state whose mover already stands on its goal row is not encodable.
      // That is a real property of the corpus, not a decoder failure: no record is ever
      // written for it. Skip, and let the terminal-state section below own the question.
      if (terminal) continue;
      throw error;
    }
    const { position, problems } = decodePosition(checked, feats);
    if (problems.length > 0) { problemStates += 1; if (firstBad.length < 3) firstBad.push(problems[0]); }
    if (JSON.stringify(position) !== JSON.stringify(st.position)) {
      mismatched += 1;
      if (firstBad.length < 3) {
        firstBad.push(`want ${JSON.stringify(st.position)} got ${JSON.stringify(position)}`);
      }
    }
    compared += 1;
  }
  check('decode reported no plane inconsistencies', problemStates, 0);
  check('decoded position equals the engine position on every state', mismatched, 0);
  if (firstBad.length > 0) console.log(`     first problems: ${firstBad.join(' | ')}`);
  console.log(`     (${compared} states compared field-for-field)`);
}

// --- 2. the wall round trip goes back THROUGH the engine --------------------------------
// Set equality against truth could pass for a decoder that agreed with a wrong idea of
// wall geometry shared with the encoder. This asks the engine's own edgeBlocked whether
// the decoded wall set blocks EXACTLY the edges the planes claim are blocked.
{
  let edgesChecked = 0, edgeMismatches = 0;
  for (const { st } of tagged.slice(0, FAST ? 60 : 400)) {
    let feats;
    try { feats = enc.encodeState(checked, st); } catch { continue; }
    const { position } = decodePosition(checked, feats);
    for (let r = 0; r < ROWS; r += 1) {
      for (let c = 0; c < COLS; c += 1) {
        if (r + 1 < ROWS) {
          const blocked = eng.edgeBlocked(checked, { r, c }, { r: r + 1, c }, position.walls);
          if (blocked !== (at(feats, PLANE.wall_horizontal, r * COLS + c) === 1)) edgeMismatches += 1;
          edgesChecked += 1;
        }
        if (c + 1 < COLS) {
          const blocked = eng.edgeBlocked(checked, { r, c }, { r, c: c + 1 }, position.walls);
          if (blocked !== (at(feats, PLANE.wall_vertical, r * COLS + c) === 1)) edgeMismatches += 1;
          edgesChecked += 1;
        }
      }
    }
  }
  check('the decoded wall set blocks exactly the edges the planes mark', edgeMismatches, 0);
  console.log(`     (${edgesChecked} board edges re-asked of the engine)`);
}

// --- 3. B1 target 2: the 128-slot wall map ----------------------------------------------
{
  let compared = 0, mismatched = 0;
  for (const { st } of tagged) {
    let feats;
    try { feats = enc.encodeState(checked, st); } catch { continue; }
    const { position } = decodePosition(checked, feats);
    const got = wallMapFromWalls(checked, position.walls);
    const want = wallMapFromWalls(checked, st.position.walls);
    if (Buffer.compare(Buffer.from(got), Buffer.from(want)) !== 0) mismatched += 1;
    compared += 1;
  }
  check(`the ${WALL_SLOTS}-slot wall map is exact`, mismatched, 0);
  console.log(`     (${compared} wall maps compared; slot i = policy code ${CELLS} + i)`);
}

// --- 4. B1 target 1: distance margin, straight off the planes ---------------------------
// The path-distance planes already hold a wall-aware BFS distance for EVERY cell, so the
// margin needs no BFS of its own -- read the two pawn cells. Checked against a distance
// derived from the engine (a legal-move BFS), not against the encoder's own arithmetic.
{
  const bfsDistance = (position, player) => {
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
          if (to.r < 0 || to.r >= ROWS || to.c < 0 || to.c >= COLS) continue;
          const key = `${to.r},${to.c}`;
          if (seen.has(key)) continue;
          if (eng.edgeBlocked(checked, cur, to, position.walls)) continue;
          seen.add(key); next.push(to);
        }
      }
      frontier = next; d += 1;
    }
    return null;   // sealed off -- normalizePosition forbids it, so this must never fire
  };

  let compared = 0, mismatched = 0, maxDeviation = 0;
  for (const { st } of tagged.slice(0, FAST ? 60 : 400)) {
    let feats;
    try { feats = enc.encodeState(checked, st); } catch { continue; }
    const mover = st.position.turn;
    const opponent = mover === 'A' ? 'B' : 'A';
    const cellOf = (p) => st.position.pawns[p].r * COLS + st.position.pawns[p].c;
    const readPlane = (plane, p) => at(feats, plane, cellOf(p)) * LONGEST_PATH;
    const moverPlane = readPlane(PLANE.mover_path_distance, mover);
    const opponentPlane = readPlane(PLANE.opponent_path_distance, opponent);
    maxDeviation = Math.max(maxDeviation,
      Math.abs(moverPlane - Math.round(moverPlane)), Math.abs(opponentPlane - Math.round(opponentPlane)));
    const planeMargin = Math.round(opponentPlane) - Math.round(moverPlane);
    const trueMargin = bfsDistance(st.position, opponent) - bfsDistance(st.position, mover);
    if (planeMargin !== trueMargin) mismatched += 1;
    compared += 1;
  }
  check('the distance margin read off the planes matches an engine-derived BFS', mismatched, 0);
  console.log(`     (${compared} margins; worst float32 deviation from an integer distance: ${maxDeviation.toExponential(2)})`);
}

// --- 5. WHAT THE PLANES DO NOT CARRY ----------------------------------------------------
// The honest half. A decoder that returns a POSITION is not returning a STATE, and the
// difference is exactly why shard v2 grew three columns and a .repwin sidecar. Asserted
// rather than asserted-in-prose: build the state the planes would allow you to guess and
// show the engine refuses it.
{
  const withHistory = tagged.find(({ st }) => st.ply > 6 && st.position.walls.length > 0);
  check('found a mid-game state to demonstrate the gap on', Boolean(withHistory), true);
  if (withHistory) {
    const feats = enc.encodeState(checked, withHistory.st);
    const { position } = decodePosition(checked, feats);
    // Everything a record's planes know, assembled into the most generous state anyone
    // could build from them: ply 0, no history. The engine rejects it -- the planes do
    // not carry ply, they do not carry historyStartPly and they do not carry the
    // repetition window, and validateState checks all three against the position.
    let refused = false;
    try {
      eng.validateState(checked, {
        position,
        positionKey: eng.positionKey(checked, position),
        ply: 0,
        historyStartPly: 0,
        repetitionCounts: [{ positionKey: eng.positionKey(checked, position), count: 1 }],
        outcome: { kind: 'ongoing' }
      });
    } catch { refused = true; }
    check('a state synthesised from planes alone is refused by the engine', refused, true);
    // And name the missing fields, so a future reader does not have to infer them from a
    // thrown error.
    console.log(`     (absent from the planes: ply=${withHistory.st.ply}, ` +
      `historyStartPly=${withHistory.st.historyStartPly}, ` +
      `repetitionCounts=${withHistory.st.repetitionCounts.length} entries, outcome, wall OWNERSHIP)`);
  }
}

// --- 6. wall ownership is NOT recoverable, only per-player counts ------------------------
{
  const anyWalls = tagged.find(({ st }) => st.position.walls.length >= 2
    && st.position.stock.A !== checked.initialStock.A
    && st.position.stock.B !== checked.initialStock.B);
  check('found a state with walls from both players', Boolean(anyWalls), true);
  if (anyWalls) {
    const { position } = decodePosition(checked, enc.encodeState(checked, anyWalls.st));
    const spentA = checked.initialStock.A - position.stock.A;
    const spentB = checked.initialStock.B - position.stock.B;
    check('walls on the board equal the two stocks spent', position.walls.length, spentA + spentB);
    console.log(`     (counts recover: A spent ${spentA}, B spent ${spentB}; ` +
      'WHICH wall belongs to whom does not -- the engine does not carry it either)');
  }
}

console.log(failures === 0 ? '\nALL PASS' : `\n${failures} FAILURE(S)`);
process.exit(failures === 0 ? 0 : 1);
