// Quoridor Zero, the play page: the board, your moves, and the conversation with the engine worker.
// The rules are the project's own reference engine; nothing about legality is decided here.
import { createInitialState, applyAction, legalActions, encodeAction, decodeAction } from './engine/normal-duel-engine.mjs';

const CONFIG = Object.freeze({
  ruleset: 'normal-duel-v1', rows: 9, columns: 9,
  start: { A: { r: 8, c: 4 }, B: { r: 0, c: 4 } },
  goalRows: { A: 0, B: 8 }, initialStock: { A: 10, B: 10 },
  jumpRule: 'permissive-adjacent-exit-v1', repetitionThreshold: 3, plyCap: 200, firstPlayer: 'A'
});
const LEVELS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048];
const TARGET_SECONDS = 2.5;                 // the default strength is the most this device does in about this long
const DEFAULT_FLOOR = 32, DEFAULT_CEILING = 128;   // 256 against 128 showed no gain in 60 games, at twice the wait
const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);

// ---- geometry: a square is 1 unit, a gap 0.22; nine squares and eight gaps make 10.76
const GAP = 0.22, PITCH = 1 + GAP, SPAN = 9 + 8 * GAP, MID = 1 + GAP / 2;
const pct = (u) => `${(u / SPAN) * 100}%`;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

// ---- the game
let human = 'A';
let states = [createInitialState(CONFIG)];   // states[i] is the position after i moves
let moves = [];                               // action codes
let salt = (Math.random() * 0x7fffffff) | 0;  // so two games are not the same game
let wallMode = false, ghost = null, pending = null;   // ghost: wall under the pointer; pending: a touched wall awaiting "Place"
let pointerKind = 'mouse', seenPointer = false;   // the hand in use, once the board has been touched or clicked
let armed = false;                            // "New game" asks twice mid-game
let lastValue = null;
const cur = () => states[states.length - 1];
const over = () => cur().outcome.kind !== 'ongoing';
const myTurn = () => !over() && cur().position.turn === human;
const flipped = () => human === 'B';          // you always play up the screen

// ---- the engine worker
// plain: started on the processor alone (the way back after a failure). moved: why it was restarted there, if it was.
const engine = { worker: null, state: 'idle', evalsPerSec: 0, backend: '', thinking: null, nextId: 1, msPerSim: null, plain: false, moved: '', quiet: 0 };

// ---- what is remembered between visits: the game in progress and your settings
const GAME_KEY = 'quoridor-zero.game', PREF_KEY = 'quoridor-zero.prefs';
const prefs = { level: null, side: 'A' };
try {                                         // only values this page could have written are taken back
  const p = JSON.parse(localStorage.getItem(PREF_KEY) || '{}') || {};
  if (Number.isInteger(p.level) && p.level >= 0 && p.level < LEVELS.length) prefs.level = p.level;
  if (p.side === 'A' || p.side === 'B' || p.side === 'R') prefs.side = p.side;
} catch { /* storage may be blocked */ }
const savePrefs = () => { try { localStorage.setItem(PREF_KEY, JSON.stringify(prefs)); } catch { /* fine */ } };
const saveGame = () => { try { localStorage.setItem(GAME_KEY, JSON.stringify({ v: 1, human, moves, salt })); } catch { /* fine */ } };
function restoreGame() {
  try {
    const d = JSON.parse(localStorage.getItem(GAME_KEY) || 'null');
    if (!d || d.v !== 1 || !Array.isArray(d.moves) || d.moves.length > CONFIG.plyCap || (d.human !== 'A' && d.human !== 'B')) return false;
    const st = [createInitialState(CONFIG)];
    for (const code of d.moves) st.push(applyAction(CONFIG, st[st.length - 1], decodeAction(CONFIG, code)));
    if (st[st.length - 1].outcome.kind !== 'ongoing') return false;
    human = d.human; states = st; moves = d.moves.slice(); salt = d.salt | 0;
    return true;
  } catch { return false; }
}

function sims() { return LEVELS[clamp(prefs.level ?? 3, 0, LEVELS.length - 1)]; }

// ---- drawing
const board = $('board');
function view(r, c) { return flipped() ? [8 - r, 8 - c] : [r, c]; }
function viewAnchor(r, c) { return flipped() ? [7 - r, 7 - c] : [r, c]; }
function place(el, left, top, w, h) { el.style.left = pct(left); el.style.top = pct(top); if (w !== undefined) { el.style.width = pct(w); el.style.height = pct(h); } }
function wallBox(text) {
  const [kind, rs, cs] = text.split('-'); const [r, c] = viewAnchor(+rs, +cs); const T = GAP * 0.82, off = 1 + (GAP - T) / 2;
  return kind === 'H' ? [c * PITCH, r * PITCH + off, 2 + GAP, T] : [c * PITCH + off, r * PITCH, T, 2 + GAP];
}
let legal = { pawn: new Set(), wall: new Set() };

function draw() {
  const s = cur(), p = s.position;
  const acts = myTurn() ? legalActions(CONFIG, s) : [];
  legal = { pawn: new Set(acts.filter((a) => a.kind === 'pawn').map((a) => `${a.to.r},${a.to.c}`)), wall: new Set(acts.filter((a) => a.kind === 'wall').map((a) => a.wall)) };
  if (!legal.wall.size) { wallMode = false; ghost = null; pending = null; }
  if (pending && !legal.wall.has(pending)) pending = null;

  // the last move, to mark it
  let lastTo = null, lastFrom = null, lastWall = null;
  if (moves.length) {
    const a = decodeAction(CONFIG, moves[moves.length - 1]);
    if (a.kind === 'wall') lastWall = a.wall;
    else { lastTo = `${a.to.r},${a.to.c}`; const mover = states[states.length - 2].position.turn, f = states[states.length - 2].position.pawns[mover]; lastFrom = `${f.r},${f.c}`; }
  }
  const owner = new Map();
  moves.forEach((code, i) => { const a = decodeAction(CONFIG, code); if (a.kind === 'wall') owner.set(a.wall, states[i].position.turn); });
  const cls = (who) => (who === human ? 'you' : 'net');

  const frag = document.createDocumentFragment();
  for (let r = 0; r < 9; r += 1) for (let c = 0; c < 9; c += 1) {
    const d = document.createElement('div'); const [vr, vc] = view(r, c); const k = `${r},${c}`;
    d.className = 'sq' + (r === CONFIG.goalRows[human] ? ' goal-you' : r === CONFIG.goalRows[human === 'A' ? 'B' : 'A'] ? ' goal-net' : '')
      + (legal.pawn.has(k) ? ' tgt' : '') + (k === lastTo ? ' to' : '') + (k === lastFrom ? ' from' : '');
    place(d, vc * PITCH, vr * PITCH);
    frag.appendChild(d);
  }
  for (const w of p.walls) {
    const d = document.createElement('div'); d.className = `wall ${owner.has(w) ? cls(owner.get(w)) : ''}` + (w === lastWall ? ' last' : '');
    place(d, ...wallBox(w)); frag.appendChild(d);
  }
  const g = pending || ghost;
  if (g && legal.wall.has(g)) { const d = document.createElement('div'); d.className = 'ghost' + (pending ? ' pending' : ''); place(d, ...wallBox(g)); frag.appendChild(d); }
  for (const who of ['A', 'B']) {
    const d = document.createElement('div'); d.className = `pawn ${cls(who)}`; const [vr, vc] = view(p.pawns[who].r, p.pawns[who].c);
    place(d, vc * PITCH + 0.145, vr * PITCH + 0.145); frag.appendChild(d);
  }
  board.replaceChildren(frag);
  board.classList.toggle('walling', wallMode && myTurn());

  // the two tallies: the network above, you below
  const tally = (el, who) => {
    const mine = who === human; el.className = `tally ${mine ? 'you' : 'net'}` + (!over() && p.turn === who ? ' turn' : '');
    el.querySelector('b').textContent = mine ? 'You' : 'The network';
    const st = el.querySelector('.stock'); st.replaceChildren();
    for (let i = 0; i < 10; i += 1) { const b = document.createElement('i'); if (i >= p.stock[who]) b.className = 'spent'; st.appendChild(b); }
    const em = document.createElement('em'); em.textContent = `${p.stock[who]} wall${p.stock[who] === 1 ? '' : 's'}`; st.appendChild(em);
    st.setAttribute('aria-label', `${p.stock[who]} walls left`);
  };
  tally($('tallyTop'), human === 'A' ? 'B' : 'A'); tally($('tallyBottom'), human);

  // status and controls
  const st = $('status'); st.className = '';
  if (over()) {
    const o = cur().outcome;
    st.textContent = o.kind === 'win' ? (o.winner === human ? 'You win.' : 'The network wins.')
      : `A draw: ${o.reason === 'threefold_repetition' ? 'the same position three times' : '200 moves played'}.`;
  } else if (myTurn()) st.textContent = pending ? 'Place this wall?' : 'Your move.';
  else if (engine.state === 'failed') { st.textContent = 'The network is not running, so it cannot reply. Use Try again under “The network”.'; st.className = 'dim'; }
  else if (engine.state !== 'ready') { st.textContent = 'The network is still loading; it will reply when it is ready.'; st.className = 'dim'; }
  else { const t = engine.thinking; st.textContent = t && t.total ? `The network is thinking: ${t.done} of ${t.total}` : 'The network is thinking…'; st.className = 'dim'; }

  $('modeMove').setAttribute('aria-pressed', String(!wallMode)); $('modeWall').setAttribute('aria-pressed', String(wallMode));
  $('modeWall').disabled = !myTurn() || !legal.wall.size; $('modeMove').disabled = !myTurn();
  $('place').hidden = !pending;
  $('undo').disabled = !canUndo();
  $('fresh').textContent = armed ? 'Start over?' : 'New game'; $('fresh').className = armed ? 'arm' : '';
  // by finger or by mouse: say only what applies to the hand in use
  const finger = pointerKind !== 'mouse' || (pointerKind === 'mouse' && !seenPointer && matchMedia('(pointer: coarse)').matches);
  $('hint').textContent = !myTurn() ? '' : wallMode
    ? (finger ? 'Touch the board and slide: the wall follows your finger. Lift, then tap the wall again or press Place wall.' : 'Click a gap between squares to place a wall there.')
    : p.stock[human] === 0 ? `${finger ? 'Tap' : 'Click'} a marked square to move. You have no walls left.`
      : (finger ? 'Tap a marked square to move. For a wall, press Wall.' : 'Click a marked square to move, or a gap between squares to place a wall.');
}

function showValue() {
  const g = $('gauge'), note = $('gaugeNote');
  if (lastValue === null) { g.classList.remove('live'); g.firstElementChild.style.width = '50%'; note.textContent = 'Its own estimate of the game appears here after it moves.'; return; }
  const net = Math.round(((lastValue + 1) / 2) * 100);
  g.classList.add('live'); g.firstElementChild.style.width = `${100 - net}%`;
  note.textContent = `After its last move the network put its own chances at ${net}%. This is its search's estimate, not a fact about the position.`;
}

// ---- moves
function push(action) {
  const next = applyAction(CONFIG, cur(), action);   // throws if the move is not legal
  moves.push(encodeAction(CONFIG, action)); states.push(next);
  ghost = null; pending = null; wallMode = false; armed = false;
  saveGame(); draw();
}
function playHuman(action) {
  if (!myTurn()) return;
  push(action);
  if (!over()) askNetwork();
}
function canUndo() {
  // back to your previous turn: there must be a move of yours to take back
  for (let i = moves.length - 1; i >= 0; i -= 1) if (states[i].position.turn === human) return true;
  return false;
}
function undo() {
  if (!canUndo()) return;
  cancelThinking();
  do { moves.pop(); states.pop(); } while (cur().position.turn !== human);
  lastValue = null; ghost = null; pending = null; wallMode = false; armed = false;
  saveGame(); showValue(); draw();
}
function newGame() {
  cancelThinking();
  human = prefs.side === 'R' ? (Math.random() < 0.5 ? 'A' : 'B') : prefs.side;
  states = [createInitialState(CONFIG)]; moves = []; salt = (Math.random() * 0x7fffffff) | 0;
  lastValue = null; ghost = null; pending = null; wallMode = false; armed = false;
  if (engine.worker && engine.state === 'ready') engine.worker.postMessage({ type: 'forget' });
  saveGame(); showValue(); draw();
  if (!myTurn()) askNetwork();
}

// ---- talking to the engine
function askNetwork() {
  if (over() || myTurn()) return;
  if (engine.state !== 'ready') { draw(); return; }           // asked again when it becomes ready
  if (engine.thinking) return;
  const id = engine.nextId++;
  engine.thinking = { id, done: 0, total: sims(), ply: moves.length };
  engine.worker.postMessage({ type: 'move', id, codes: moves.slice(), sims: sims(), seed: (salt + moves.length * 7919) >>> 0 });
  draw();
}
function cancelThinking() {
  if (engine.thinking && engine.worker) engine.worker.postMessage({ type: 'cancel', id: engine.thinking.id });
  engine.thinking = null;
}
function onEngine(m) {
  engine.quiet = 0;                                           // it is alive
  if (m.type === 'progress') {
    $('netBar').hidden = false;
    if (m.stage === 'download') {
      const mb = (n) => (n / 1048576).toFixed(1);
      $('netLine').textContent = `Loading the network: ${mb(m.loaded)} of ${mb(m.total)} MB`;
      $('netBar').firstElementChild.style.width = `${Math.min(100, (m.loaded / m.total) * 100)}%`;
    } else { $('netLine').textContent = 'Starting the network…'; $('netBar').firstElementChild.style.width = '100%'; }
  } else if (m.type === 'ready') {
    engine.state = 'ready'; engine.evalsPerSec = m.evalsPerSec; engine.backend = m.backend; engine.info = m;
    $('netBar').hidden = true;
    const how = m.backend === 'webgpu' ? 'on your graphics processor' : (m.threads > 1 ? `on ${m.threads} processor threads` : 'on your processor');
    $('netLine').textContent = `Ready. Running ${how}, about ${Math.round(m.evalsPerSec)} positions a second.${engine.moved ? ` ${engine.moved}` : ''}`;
    engine.msPerSim = null;
    if (prefs.level === null) {                               // first visit: as strong as this device plays in a few seconds
      let level = LEVELS.indexOf(DEFAULT_FLOOR);
      for (let i = level; i < LEVELS.length && LEVELS[i] <= DEFAULT_CEILING; i += 1) if (LEVELS[i] / m.evalsPerSec <= TARGET_SECONDS) level = i;
      prefs.level = level;
    }
    showStrength(); draw(); askNetwork();
  } else if (m.type === 'thinking') {
    if (engine.thinking && engine.thinking.id === m.id) { engine.thinking.done = m.done; engine.thinking.total = m.total; if (!myTurn() && !over()) $('status').textContent = `The network is thinking: ${m.done} of ${m.total}`; }
  } else if (m.type === 'move') {
    const t = engine.thinking;
    if (!t || t.id !== m.id || t.ply !== moves.length) return;   // an answer to a question no longer asked
    engine.thinking = null;
    const per = m.ms / Math.max(1, m.sims); engine.msPerSim = engine.msPerSim === null ? per : engine.msPerSim * 0.6 + per * 0.4;
    lastValue = m.rootValue;
    try { push(decodeAction(CONFIG, m.code)); } catch (e) { fail(`The network answered with a move the rules refuse (${e.message}).`); return; }
    showValue(); showStrength();
  } else if (m.type === 'cancelled') { /* nothing: the question was withdrawn */ }
  else if (m.type === 'error') {
    // A failure on the graphics processor at any time, or a worker that dies while loading, is answered once
    // by a fresh engine on the processor alone; the game is kept. Any other failure that stops the engine, or
    // that leaves its session in doubt (on the processor, the network not answering or its answer refused),
    // ends this worker and shows the way back: a restart is offered, never repeated by itself, and nothing is
    // left "thinking". Only a move it could not choose for another reason leaves it running.
    if (!engine.plain && (m.gpu || (m.stopped && engine.state === 'loading'))) {
      startEngine(true, engine.state === 'ready' ? 'The graphics processor stopped answering, so the network was restarted here; your game was kept.' : '');
    } else if (m.fatal) engineDown(`The network did not load: ${m.message}. You can still move the pieces, but nothing will answer.`);
    else if (m.stopped) engineDown(`The network stopped (${m.message}). Your game is kept: Try again restarts it.`);
    else if (m.network) engineDown(`The network failed in the middle of a move (${m.message}). Your game is kept: Try again restarts it.`);
    else if (engine.thinking && engine.thinking.id === m.id) { engine.thinking = null; fail(`The network could not choose a move (${m.message}).`); }
  }
}
function engineDown(text) {
  if (engine.worker) { engine.worker.terminate(); engine.worker = null; }
  engine.state = 'failed'; engine.thinking = null;
  $('netBar').hidden = true; $('netLine').className = 'bad'; $('netLine').textContent = text; $('retry').hidden = false;
  draw();
}
// A worker that dies says so (onerror). One that hangs says nothing: a lost graphics processor can leave a
// question unanswered for ever, and so can a browser whose graphics processor or runtime never finishes
// starting. So silence is timed, both while a move is awaited and while the engine is starting (it reports
// each megabyte fetched and each step of starting, so a slow connection or a slow device is not silence).
// Only seconds in which this page was itself awake and in view are counted: a sleeping laptop or a hidden
// tab proves nothing about the engine.
const QUIET_LIMIT = 20000, START_QUIET_LIMIT = 30000, WATCH_EVERY = 2000;
let watched = performance.now();
setInterval(() => {
  const t = performance.now(), gap = t - watched; watched = t;
  const starting = engine.state === 'loading';
  if (!engine.thinking && !starting) { engine.quiet = 0; return; }
  if (document.hidden || gap > 2 * WATCH_EVERY) return;
  engine.quiet += gap;
  if (starting) {
    if (engine.quiet > START_QUIET_LIMIT) engineDown(`The network did not start: nothing was heard from it for ${START_QUIET_LIMIT / 1000} seconds. Try again starts it on the processor alone.`);
  } else if (engine.quiet > QUIET_LIMIT) onEngine({ type: 'error', stopped: true, gpu: engine.backend === 'webgpu', message: 'it stopped answering' });
}, WATCH_EVERY);
function fail(text) { const st = $('status'); st.className = ''; st.textContent = `${text} Undo, or start a new game.`; }
// plain: what a second try should be. The processor alone, without even asking whether there is a graphics
// processor; and the manifest and the files it lists with a checksum (the weights, the graph, the runtime's
// WebAssembly) fetched past the browser's cache. Scripts are loaded as the browser ordinarily loads them.
function startEngine(plain, moved) {
  if (engine.worker) engine.worker.terminate();
  engine.worker = null; engine.state = 'loading'; engine.thinking = null; engine.backend = ''; engine.quiet = 0;
  engine.plain = plain === true; engine.moved = typeof moved === 'string' ? moved : '';
  $('netLine').className = ''; $('netLine').textContent = 'Loading the network…'; $('retry').hidden = true;
  let w;
  try { w = new Worker(new URL('./engine-worker.js', import.meta.url), { type: 'module' }); }
  catch (e) { onEngine({ type: 'error', fatal: true, message: 'this browser cannot start the engine' }); return; }
  engine.worker = w;
  // Messages from a worker that has been replaced are dropped.
  w.onmessage = (e) => { if (engine.worker === w) onEngine(e.data); };
  // An error nothing caught, or a message that could not be read: the worker is no longer to be trusted.
  const died = (e) => { if (engine.worker === w) onEngine({ type: 'error', stopped: true, fatal: engine.state !== 'ready', gpu: engine.backend === 'webgpu', message: (e && e.message) || 'the engine stopped' }); };
  w.onerror = died; w.onmessageerror = died;
  w.postMessage({ type: 'init', backend: engine.plain ? 'wasm' : params.get('backend') || undefined, fresh: engine.plain, threads: Number(params.get('threads')) || undefined, batch: Number(params.get('batch')) || undefined, jspi: params.get('jspi') === '0' ? false : undefined });
}

function showStrength() {
  const n = sims(); $('sims').value = String(LEVELS.indexOf(n)); $('simsOut').textContent = String(n);
  let note = 'More simulations play stronger and slower.';
  if (engine.state === 'ready') {
    const secs = engine.msPerSim !== null ? (engine.msPerSim * n) / 1000 : n / engine.evalsPerSec;
    note = `${secs < 0.2 ? 'A fraction of a second' : `About ${secs < 10 ? secs.toFixed(1) : Math.round(secs)} s`} a move on this device. More simulations play stronger and slower.`;
  }
  $('simsNote').textContent = note;
}

// ---- the pointer: squares to move, gaps for walls
function units(e) {
  const b = board.getBoundingClientRect(); let x = ((e.clientX - b.left) / b.width) * SPAN, y = ((e.clientY - b.top) / b.height) * SPAN;
  if (flipped()) { x = SPAN - x; y = SPAN - y; }
  return [x, y];
}
function squareAt(x, y) {
  const c = Math.floor(x / PITCH), r = Math.floor(y / PITCH);
  if (r < 0 || r > 8 || c < 0 || c > 8 || x - c * PITCH > 1 || y - r * PITCH > 1) return null;
  return { r, c };
}
// The legal wall nearest the pointer, and how far the pointer is from the nearest gap.
function wallAt(x, y) {
  const gr = clamp(Math.round((y - MID) / PITCH), 0, 7), gc = clamp(Math.round((x - MID) / PITCH), 0, 7);
  const dy = Math.abs(y - (gr * PITCH + MID)), dx = Math.abs(x - (gc * PITCH + MID));
  const tryH = () => { for (const c of along(x, gc)) if (legal.wall.has(`H-${gr}-${c}`)) return `H-${gr}-${c}`; return null; };
  const tryV = () => { for (const r of along(y, gr)) if (legal.wall.has(`V-${r}-${gc}`)) return `V-${r}-${gc}`; return null; };
  const wall = dy <= dx ? (tryH() || tryV()) : (tryV() || tryH());
  return { wall, near: Math.min(dx, dy) };
}
// A wall is two squares long, so two anchors cover any point of a gap: the nearer one first.
function along(v, nearest) {
  const other = v < nearest * PITCH + MID ? nearest - 1 : nearest + 1;
  return other >= 0 && other <= 7 ? [nearest, other] : [nearest];
}
let touchDown = false, downWall = null;
function setGhost(w) { if (w !== ghost) { ghost = w; draw(); } }
// A finger placing a wall: it follows the finger, waits when the finger lifts, and is placed by a second tap on it.
board.addEventListener('pointerdown', (e) => {
  pointerKind = e.pointerType || 'mouse'; seenPointer = true;
  if (!myTurn() || !wallMode || pointerKind === 'mouse') return;
  e.preventDefault(); touchDown = true; board.setPointerCapture?.(e.pointerId);
  const [x, y] = units(e); const { wall } = wallAt(x, y);
  downWall = wall && wall === pending ? wall : null;
  if (wall && wall !== pending) { pending = wall; ghost = null; draw(); }
});
// Everything else is a click, so a finger that is scrolling the page moves nothing.
board.addEventListener('click', (e) => {
  if (!myTurn()) return;
  const [x, y] = units(e); const mouse = pointerKind === 'mouse';
  if (wallMode) { if (mouse) { const { wall } = wallAt(x, y); if (wall) playHuman({ kind: 'wall', wall }); } return; }
  const sq = squareAt(x, y);
  if (sq) { if (legal.pawn.has(`${sq.r},${sq.c}`)) playHuman({ kind: 'pawn', to: sq }); return; }
  if (mouse) { const { wall, near } = wallAt(x, y); if (wall && near < 0.2) playHuman({ kind: 'wall', wall }); }
});
board.addEventListener('pointermove', (e) => {
  if (!myTurn()) return;
  const [x, y] = units(e);
  if (e.pointerType === 'mouse') {
    const { wall, near } = wallAt(x, y);
    setGhost(wallMode ? wall : (!squareAt(x, y) && near < 0.2 ? wall : null));
  } else if (wallMode && touchDown) {
    const { wall } = wallAt(x, y);
    if (wall && wall !== pending) { pending = wall; downWall = null; draw(); }
  }
});
board.addEventListener('pointerup', (e) => {
  if (!touchDown) return; touchDown = false;
  // lifted on the wall that was already waiting, without sliding off it: that is the second tap
  if (wallMode && pending && downWall === pending && myTurn()) playHuman({ kind: 'wall', wall: pending });
});
board.addEventListener('pointercancel', () => { touchDown = false; });
board.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') setGhost(null); });

$('modeMove').addEventListener('click', () => { wallMode = false; ghost = null; pending = null; draw(); });
$('modeWall').addEventListener('click', () => { wallMode = true; draw(); });
$('place').addEventListener('click', () => { if (pending && myTurn()) playHuman({ kind: 'wall', wall: pending }); });
$('undo').addEventListener('click', undo);
$('fresh').addEventListener('click', () => {
  if (moves.length && !over() && !armed) { armed = true; draw(); return; }
  newGame();
});
$('retry').addEventListener('click', () => startEngine(true));        // the second try is the plainest path: the processor
$('sims').addEventListener('input', () => { prefs.level = clamp(Math.trunc(Number($('sims').value)) || 0, 0, LEVELS.length - 1); savePrefs(); showStrength(); });
document.querySelectorAll('[data-side]').forEach((b) => b.addEventListener('click', () => {
  prefs.side = b.dataset.side; savePrefs(); showSide();
  if (!moves.length) newGame();                 // nothing played yet: take the new side now
}));
function showSide() { document.querySelectorAll('[data-side]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.side === prefs.side))); }
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && (pending || wallMode)) { pending = null; ghost = null; wallMode = false; draw(); } });

// ---- begin: the board first; the network only once the page has painted
showSide(); showStrength();
if (!restoreGame()) { human = prefs.side === 'R' ? (Math.random() < 0.5 ? 'A' : 'B') : prefs.side; saveGame(); }
showValue(); draw();
// This script is a module, so it runs when the document has been parsed, and that is all the engine waits
// for: not the window's load event, nor DOMContentLoaded, which both wait for every other script on the page.
const begin = () => requestAnimationFrame(() => setTimeout(() => startEngine(), 0));
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', begin); else begin();
