// Quoridor Zero, the play page: the board, your moves, and the conversation with the engine worker.
// The rules are the project's own reference engine; nothing about legality is decided here.
import { createInitialState, applyAction, legalActions, encodeAction, decodeAction } from './engine/normal-duel-engine.mjs';
import { BAND, askJson, readBoard, readReceipt, readSaved, resultsAddresses } from './results.mjs';

const CONFIG = Object.freeze({
  ruleset: 'normal-duel-v1', rows: 9, columns: 9,
  start: { A: { r: 8, c: 4 }, B: { r: 0, c: 4 } },
  goalRows: { A: 0, B: 8 }, initialStock: { A: 10, B: 10 },
  jumpRule: 'permissive-adjacent-exit-v1', repetitionThreshold: 3, plyCap: 200, firstPlayer: 'A'
});
const LEVELS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192];
const GPU_ONLY_FROM = LEVELS.indexOf(8192);  // the stops from here up are offered only while a graphics processor runs the network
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
let undone = false, sent = false, low = 0;    // for the results board: Undo was used in this game; it has been sent; the weakest strength the network played it at
// the board of results, if there is one; the id it gave this visitor's last game; what to say of it; and a count that
// moves on whenever the game in hand does (a move, an Undo, a new game), so that an answer that comes late, for
// a game since left behind, says nothing over this one
const results = { data: null, mineId: '', note: '', turn: 0 };
// its two addresses, if the build was given one: a <meta> in the page. With none, or one that is not a plain address, there is no board.
const resultsAt = resultsAddresses(document.querySelector('meta[name="quoridor-zero:results"]')?.content || '');
let chances = [];                             // [moves played, your chance 0..1]: one for each of the network's moves, as its search saw it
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
const saveGame = () => { try { localStorage.setItem(GAME_KEY, JSON.stringify({ v: 1, human, moves, salt, chances, undone, sent, low })); } catch { /* fine */ } };
// Take back the game in progress, all of it or none: it is read and checked whole (results.mjs) before any of it
// is taken. If it is not there, or is not wholly a game this page could have saved, nothing of it is kept.
function restoreGame() {
  let d = null;
  try { d = JSON.parse(localStorage.getItem(GAME_KEY) || 'null'); } catch { return false; }
  const g = readSaved(d, LEVELS, CONFIG.plyCap, (codes) => {
    const st = [createInitialState(CONFIG)];
    for (const code of codes) st.push(applyAction(CONFIG, st[st.length - 1], decodeAction(CONFIG, code)));
    return st[st.length - 1].outcome.kind === 'ongoing' ? st : null;
  });
  if (!g) return false;
  ({ human, states, moves, salt, chances, undone, sent, low } = g);
  return true;
}

// The slider's last stop on this device, now: all of them while the network is running on a graphics processor, and
// 4096 otherwise (before the network has started, and on the processor path). A higher stop that was chosen is kept as
// the visitor's wish and plays again when a graphics processor does; meanwhile the slider ends, and plays, at this one.
function topLevel() { return engine.state === 'ready' && engine.backend === 'webgpu' ? LEVELS.length - 1 : GPU_ONLY_FROM - 1; }
function sims() { return LEVELS[clamp(prefs.level ?? 3, 0, topLevel())]; }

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
  else if (engine.state === 'failed') { st.textContent = 'The network is not running, so it cannot reply. Try again, below, restarts it.'; st.className = 'dim'; }
  else if (engine.state !== 'ready') { st.textContent = 'The network is still loading; it will reply when it is ready.'; st.className = 'dim'; }
  else { const t = engine.thinking; st.textContent = t && t.total ? `The network is thinking: ${t.done} of ${t.total}` : 'The network is thinking…'; st.className = 'dim'; }

  $('modeMove').setAttribute('aria-pressed', String(!wallMode)); $('modeWall').setAttribute('aria-pressed', String(wallMode));
  $('modeWall').disabled = !myTurn() || !legal.wall.size; $('modeMove').disabled = !myTurn();
  $('place').hidden = !pending;
  $('undo').disabled = !canUndo();
  $('fresh').textContent = armed ? (wouldCount(true) ? 'Give up?' : 'Start over?') : 'New game'; $('fresh').className = armed ? 'arm' : '';
  // by finger or by mouse: say only what applies to the hand in use
  const finger = pointerKind !== 'mouse' || (pointerKind === 'mouse' && !seenPointer && matchMedia('(pointer: coarse)').matches);
  $('hint').textContent = !myTurn() ? '' : wallMode
    ? (finger ? 'Touch the board and slide: the wall follows your finger. Lift, then tap the wall again or press Place wall.' : 'Click a gap between squares to place a wall there.')
    : p.stock[human] === 0 ? `${finger ? 'Tap' : 'Click'} a marked square to move. You have no walls left.`
      : (finger ? 'Tap a marked square to move. For a wall, press Wall.' : 'Click a marked square to move, or a gap between squares to place a wall.');
}

// ---- your chance, move by move. One mark for each of the network's moves: your chance as its search saw it
// then (the other side of its own estimate). It is the network's opinion, and the page says so; when the game
// is over a last, hollow mark shows how it ended, which is a fact and is drawn differently.
const SVG = 'http://www.w3.org/2000/svg';
const svgEl = (name, attrs, text) => { const e = document.createElementNS(SVG, name); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v)); if (text !== undefined) e.textContent = text; return e; };
function showChance() {
  const svg = $('chartSvg'), W = Math.max(180, Math.round($('chart').clientWidth) || 300), H = 132;
  const L = 2, R = 36, T = 8, B = 20, pw = W - L - R, ph = H - T - B;
  const span = Math.max(24, Math.ceil((moves.length + 1) / 8) * 8);        // moves across: room ahead, so the first marks are not stretched
  const x = (ply) => L + (ply / span) * pw, y = (p) => T + (1 - p) * ph;
  const kids = [];
  for (const [p, cls] of [[1, 'grid'], [0.5, 'half'], [0, 'grid']]) {
    kids.push(svgEl('line', { x1: L, x2: L + pw, y1: y(p), y2: y(p), class: cls }), svgEl('text', { x: L + pw + 6, y: y(p) + 3.5 }, `${p * 100}%`));
  }
  kids.push(svgEl('text', { x: L, y: H - 4 }, 'start'), svgEl('text', { x: L + pw, y: H - 4, 'text-anchor': 'end' }, `move ${span}`));
  const pts = chances.map(([ply, p]) => [x(ply), y(p)]);
  if (pts.length > 1) {
    const line = pts.map(([px, py], i) => `${i ? 'L' : 'M'}${px.toFixed(1)} ${py.toFixed(1)}`).join(' ');
    kids.push(svgEl('path', { class: 'area', d: `${line} L${pts[pts.length - 1][0].toFixed(1)} ${y(0)} L${pts[0][0].toFixed(1)} ${y(0)} Z` }), svgEl('path', { class: 'line', d: line }));
  }
  const ended = over() ? cur().outcome : null;
  pts.forEach(([px, py], i) => kids.push(svgEl('circle', i === pts.length - 1 && !ended ? { class: 'now', cx: px, cy: py, r: 4.5 } : { class: 'pt', cx: px, cy: py, r: 2.5 })));
  if (ended) {
    const p = ended.kind === 'win' ? (ended.winner === human ? 1 : 0) : 0.5, ex = x(moves.length), ey = y(p);
    if (pts.length) kids.push(svgEl('path', { class: 'endline', d: `M${pts[pts.length - 1][0].toFixed(1)} ${pts[pts.length - 1][1].toFixed(1)} L${ex.toFixed(1)} ${ey.toFixed(1)}` }));
    kids.push(svgEl('rect', { class: 'end', x: ex - 4.5, y: ey - 4.5, width: 9, height: 9, transform: `rotate(45 ${ex.toFixed(1)} ${ey.toFixed(1)})` }));
  }
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.replaceChildren(...kids);

  const last = chances.length ? chances[chances.length - 1] : null, show = (p) => `${Math.round(p * 100)}%`;
  const how = ended ? (ended.kind === 'win' ? (ended.winner === human ? 'you won' : 'the network won') : 'a draw') : '';
  $('chanceNow').textContent = last ? show(last[1]) : '–';
  $('chanceWhen').textContent = !last ? 'as the network\'s search sees it'
    : ended ? `was its last estimate, after move ${last[0]}; then the game ended: ${how}` : `after move ${last[0]}, as the network's search sees it`;
  $('chanceNote').textContent = !last ? (ended ? `The game ended before the network had moved: ${how}.` : 'Nothing to show yet: the first mark comes with the network\'s first move.')
    : `One mark for each of the network's moves: your chance as its search saw it then. An estimate, not a fact about the position.${ended ? ' The last, hollow mark is how the game ended.' : ''}`;
  $('chartText').textContent = !last ? 'No estimate yet.'
    : `Your chance as the network's search saw it after each of its moves: ${chances.map(([, p]) => show(p)).join(', ')}.${ended ? ` The game ended: ${how}.` : ''}`;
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
  results.turn += 1;
  if (results.note) { results.note = ''; showAfter(); }            // what was said of the last game gives way to this one
  push(action);
  if (over()) gameEnded(); else askNetwork();
}
// The game has just ended (by your move or the network's).
function gameEnded() { showChance(); sendGame(false); }
function canUndo() {
  // back to your previous turn: there must be a move of yours to take back
  for (let i = moves.length - 1; i >= 0; i -= 1) if (states[i].position.turn === human) return true;
  return false;
}
function undo() {
  if (!canUndo()) return;
  cancelThinking();
  do { moves.pop(); states.pop(); } while (cur().position.turn !== human);
  chances = chances.filter(([ply]) => ply <= moves.length);       // the marks of the moves taken back go with them
  undone = true; results.note = ''; results.turn += 1;            // and this game is no longer one for the results board
  ghost = null; pending = null; wallMode = false; armed = false;
  saveGame(); showChance(); showAfter(); draw();
}
function newGame() {
  cancelThinking();
  results.note = ''; results.turn += 1; sendGame(true);           // a game left in the middle is sent as given up, if it counts
  human = prefs.side === 'R' ? (Math.random() < 0.5 ? 'A' : 'B') : prefs.side;
  states = [createInitialState(CONFIG)]; moves = []; salt = (Math.random() * 0x7fffffff) | 0;
  chances = []; ghost = null; pending = null; wallMode = false; armed = false;
  undone = false; sent = false; low = 0;
  if (engine.worker && engine.state === 'ready') engine.worker.postMessage({ type: 'forget' });
  saveGame(); showChance(); showResults(); showAfter(); draw();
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
  low = low ? Math.min(low, sims()) : sims();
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
    engine.state = 'ready'; engine.evalsPerSec = m.evalsPerSec; engine.backend = m.backend; engine.info = m; engine.model = typeof m.model === 'string' ? m.model : '';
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
    try { push(decodeAction(CONFIG, m.code)); } catch (e) { fail(`The network answered with a move the rules refuse (${e.message}).`); return; }
    // its search's own estimate of the game, from -1 (it loses) to 1 (it wins): kept as YOUR chance, with the move it came with
    if (Number.isFinite(m.rootValue)) { chances.push([moves.length, clamp((1 - m.rootValue) / 2, 0, 1)]); saveGame(); }
    showChance(); showStrength();
    if (over()) gameEnded();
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
  showStrength();                                             // the slider ends where it does without a graphics processor until one is running the network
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
  const n = sims(); $('sims').max = String(topLevel()); $('sims').value = String(LEVELS.indexOf(n)); $('simsOut').textContent = String(n);
  let note = 'More simulations play stronger and slower.';
  if (engine.state === 'ready') {
    const secs = engine.msPerSim !== null ? (engine.msPerSim * n) / 1000 : n / engine.evalsPerSec;
    const about = secs < 0.2 ? 'A fraction of a second' : secs < 10 ? `About ${secs.toFixed(1)} s` : secs < 90 ? `About ${Math.round(secs)} s` : `About ${Math.round(secs / 60)} minutes`;
    note = `${about} a move on this device. More simulations play stronger and slower.`;
    // a higher stop was chosen while a graphics processor ran the network, and it no longer does
    if ((prefs.level ?? 0) > topLevel()) note = `${LEVELS[clamp(prefs.level, 0, LEVELS.length - 1)]} needs the graphics processor: playing at ${n}. ${note}`;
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
$('sims').addEventListener('input', () => { prefs.level = clamp(Math.trunc(Number($('sims').value)) || 0, 0, topLevel()); savePrefs(); showStrength(); });
document.querySelectorAll('[data-side]').forEach((b) => b.addEventListener('click', () => {
  prefs.side = b.dataset.side; savePrefs(); showSide();
  if (!moves.length) newGame();                 // nothing played yet: take the new side now
}));
function showSide() { document.querySelectorAll('[data-side]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.side === prefs.side))); }
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !document.querySelector('dialog[open]') && (pending || wallMode)) { pending = null; ghost = null; wallMode = false; draw(); } });

// ---- cards over the page: How to play, and the leaderboard. Each is closed by its own button, by Escape (the
// browser does that for a dialog), or by a press on the dimmed page outside the card; whatever opened it has
// the focus again.
function card(id, closeId, onOpen) {
  const box = $(id); let opener = null;
  const close = () => { if (typeof box.close === 'function') box.close(); else { box.removeAttribute('open'); if (opener) opener.focus(); } };
  $(closeId).addEventListener('click', close);
  box.addEventListener('click', (e) => { if (e.target === box) close(); });      // the card fills the dialog, so this is a press outside the card
  box.addEventListener('close', () => { if (opener) opener.focus(); });
  // Opened at its top, with the card itself in focus: not scrolled down to its first button.
  box.tabIndex = -1;
  return (from) => { opener = from; if (onOpen) onOpen(); if (typeof box.showModal === 'function') box.showModal(); else box.setAttribute('open', ''); box.focus({ preventScroll: true }); box.scrollTop = 0; };
}

// ---- how to play: six small pictures of the board, drawn here with the board's own measures (a square is 1,
// a gap GAP), so they are the game and not a likeness of it. Each has its words beside it in the page; the
// picture's own description is for a reader who cannot see it.
function picture(cols, rows, label, parts) {
  const el = (tag, attrs) => svgEl(tag, attrs);
  const w = cols + (cols - 1) * GAP, h = rows + (rows - 1) * GAP, side = Math.max(w, h), pad = 0.12;
  const svg = el('svg', { viewBox: `${-pad - (side - w) / 2} ${-pad - (side - h) / 2} ${side + 2 * pad} ${side + 2 * pad}`, role: 'img', 'aria-label': label, focusable: 'false' });
  const mid = (i) => i * PITCH + 0.5, far = parts.far || {};
  for (let r = 0; r < rows; r += 1) for (let c = 0; c < cols; c += 1)
    svg.appendChild(el('rect', { x: c * PITCH, y: r * PITCH, width: 1, height: 1, rx: 0.1, class: `q${far.you === r ? ' far-you' : far.net === r ? ' far-net' : ''}` }));
  if (parts.corner) svg.appendChild(el('path', { d: `M${w + 0.05} -0.11 L-0.11 -0.11 L-0.11 ${h + 0.05}`, class: 'edge' }));   // the board's own edges: this is its corner
  // a wall: [kind, row, column, whose], as the game names them (H under row r from column c; V right of column c from row r)
  const wall = ([kind, r, c, cls]) => (kind === 'H' ? { x: c * PITCH, y: r * PITCH + 1 + 0.03, width: 2 + GAP, height: GAP - 0.06, rx: 0.06, class: cls }
    : { x: c * PITCH + 1 + 0.03, y: r * PITCH, width: GAP - 0.06, height: 2 + GAP, rx: 0.06, class: cls });
  for (const one of parts.walls || []) svg.appendChild(el('rect', wall(one)));
  for (const one of parts.no || []) {
    const a = wall([...one, 'no']), x = a.x + a.width / 2, y = a.y + a.height / 2, d = 0.2;
    svg.appendChild(el('rect', a));
    svg.appendChild(el('line', { x1: x - d, y1: y - d, x2: x + d, y2: y + d, class: 'cross' })); svg.appendChild(el('line', { x1: x - d, y1: y + d, x2: x + d, y2: y - d, class: 'cross' }));
  }
  for (const [r, c] of parts.to || []) { svg.appendChild(el('circle', { cx: mid(c), cy: mid(r), r: 0.33, class: 'to' })); svg.appendChild(el('circle', { cx: mid(c), cy: mid(r), r: 0.1, class: 'dot' })); }
  if (parts.way) { const [[r1, c1], [r2, c2]] = parts.way, x = mid(c1), y1 = mid(r1) - 0.55, y2 = mid(r2) + 0.1;
    svg.appendChild(el('path', { d: `M${x} ${y1} L${mid(c2)} ${y2} M${x - 0.45} ${y2 + 0.5} L${x} ${y2} L${x + 0.45} ${y2 + 0.5}`, class: 'way' })); }
  for (const [r, c, who] of parts.pawns || []) svg.appendChild(el('circle', { cx: mid(c), cy: mid(r), r: 0.36, class: who }));
  return svg;
}
const PICTURES = {
  goal: () => picture(9, 9, 'The whole board. Your pawn is in the middle of the near edge and the network\'s in the middle of the far edge. The far row is marked as your goal, the near row as the network\'s.',
    { far: { you: 0, net: 8 }, pawns: [[8, 4, 'you'], [0, 4, 'net']], way: [[8, 4], [1, 4]] }),
  step: () => picture(3, 3, 'Your pawn with the four squares it may step to marked: the ones above, below, left and right of it.',
    { pawns: [[1, 1, 'you']], to: [[0, 1], [1, 0], [1, 2], [2, 1]] }),
  wall: () => picture(4, 4, 'A wall lying in the gap between two rows, two squares long, in front of the network\'s pawn.',
    { pawns: [[1, 1, 'net'], [3, 2, 'you']], walls: [['H', 1, 1, 'you']] }),
  shut: () => picture(3, 3, 'A corner of the board. The network\'s pawn is in it, with a wall standing two squares to its right. A second wall, crossed out, would lie below it and close the corner with the pawn inside.',
    { corner: true, pawns: [[0, 0, 'net']], walls: [['V', 0, 1, 'you']], no: [['H', 1, 0]] }),
  jump: () => picture(3, 3, 'Your pawn directly below the network\'s. One square is marked: the one straight beyond the network\'s pawn.',
    { pawns: [[2, 1, 'you'], [1, 1, 'net']], to: [[0, 1]] }),
  // The same two pawns with a wall behind the network's: the straight jump is blocked, and the squares at either side
  // of the network's pawn are marked. (In this game those two are open to you whenever the pawns stand next to each
  // other, blocked jump or not; the picture shows the case where they are the only way past.)
  hop: () => picture(3, 3, 'Your pawn directly below the network\'s, and a wall just beyond the network\'s pawn, which blocks the jump. Two squares are marked: the ones to the left and right of the network\'s pawn.',
    { pawns: [[2, 1, 'you'], [1, 1, 'net']], walls: [['H', 0, 1, 'net']], to: [[1, 0], [1, 2]] }),
};
for (const slot of document.querySelectorAll('.pic[data-pic]')) if (Object.hasOwn(PICTURES, slot.dataset.pic)) slot.appendChild(PICTURES[slot.dataset.pic]());
// How it is done here, for the hand in use: a finger if the board was last touched (or, before any press, if the device's pointer is coarse), else a mouse.
function showHowHere() {
  const finger = seenPointer ? pointerKind !== 'mouse' : matchMedia('(pointer: coarse)').matches;
  $('howHere').textContent = finger ? 'tap a marked square to step. For a wall, press Wall, slide over the board, lift, then tap the wall again.'
    : 'click a marked square to step. For a wall, click a gap between squares.';
}
const openHow = card('how', 'howClose', showHowHere);
$('howBtn').addEventListener('click', () => openHow($('howBtn')));
const openLead = card('lead', 'leadClose');
$('leadBtn').addEventListener('click', () => openLead($('leadBtn')));
$('afterOpen').addEventListener('click', () => openLead($('afterOpen')));

// ---- on a narrow screen, what is beside the board on a wide one is behind tabs under it (play.css decides
// which; with ?panes=stack it is simply one thing after another, to compare the two).
const layout = $('layout'), tabs = [...document.querySelectorAll('#tabs [role="tab"]')];
function showTab(name) {
  layout.dataset.tab = name;
  for (const t of tabs) { const on = t.dataset.tab === name; t.setAttribute('aria-selected', String(on)); t.tabIndex = on ? 0 : -1; }
  showChance();                                                     // the chart is drawn to the width it now has
}
$('tabs').addEventListener('click', (e) => { const t = e.target.closest('[role="tab"]'); if (t) showTab(t.dataset.tab); });
$('tabs').addEventListener('keydown', (e) => {
  if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
  const shown = tabs.filter((t) => !t.hidden), at = shown.findIndex((t) => t.getAttribute('aria-selected') === 'true');
  const next = shown[(at + (e.key === 'ArrowRight' ? 1 : shown.length - 1)) % shown.length];
  showTab(next.dataset.tab); next.focus(); e.preventDefault();
});
if (params.get('panes') === 'stack') layout.classList.add('stacked');
if (typeof ResizeObserver === 'function') { let asked = 0; new ResizeObserver(() => { cancelAnimationFrame(asked); asked = requestAnimationFrame(showChance); }).observe($('chart')); }

// ---- a board of results, if the build was given an address for one (a <meta> in the page). With none,
// nothing is asked for, nothing is sent and nothing is shown; if it cannot be had, or is not what it should
// be, the same. The page plays on either way. Everything it shows is set as text: nothing from that address
// is read as HTML.
//   GET  {address}board   the board            POST {address}games   one game, when it ends
// What the page puts in a game it sends: the network's name, the moves, the side played, the strength, how it
// ended. Nothing else, and never a game in which Undo was used. (Like any request it also carries what a
// browser sends with one: the address it comes from among them. No cookies and no referrer go with it.)
// How a request is made, and what is taken from an answer, are in results.mjs: an answer that is late, too
// long, or not wholly what it should be is no answer.
// A result is kept from the person's side (win, loss, draw, gave-up); wherever one is shown, the words say WHO won.
// [the words, the words on this visitor's own row, the colour's class]
const WORDS = { win: ['Player won', 'You won', 'won'], loss: ['Network won', 'Network won', 'lost'], draw: ['Draw', 'Draw', ''], 'gave-up': ['Player gave up', 'You gave up', 'lost'] };
const GIVE_UP_FROM = 8;                       // plies: each side has moved four times
let countryNames = null;
function placeName(country, region) {
  let name = '';
  try { countryNames = countryNames || new Intl.DisplayNames(['en'], { type: 'region' }); name = country ? countryNames.of(country) : ''; } catch { name = country; }
  return name ? (region ? `${region}, ${name}` : name) : 'somewhere';
}
function showResults() {
  const d = results.data, body = $('resultsBody');
  $('leadBtn').hidden = !d;
  if (!d) { body.replaceChildren(); return; }
  const node = (tag, cls, txt) => { const e = document.createElement(tag); if (cls) e.className = cls; if (txt !== undefined) e.textContent = txt; return e; };
  const table = (rows) => { const t = node('table'), b = node('tbody'); for (const [cls, cells] of rows) { const tr = node('tr', cls); for (const c of cells) tr.appendChild(c); b.appendChild(tr); } t.appendChild(b); return t; };
  const games = (n) => `${n} ${n === 1 ? 'game' : 'games'}`;
  // One bar, its parts adding up to the games: players' wins, draws, the games the network won on the board, and the
  // games given up (which are the network's too, and are counted apart, not twice). The same numbers in words under it.
  // Where only players' wins are known (draws is null: the board counts a country's games and players' wins, no more),
  // the bar is players' wins and the rest, and the words claim no more than that.
  const bar = (label, total, wins, draws, gaveUp) => {
    const row = node('div'), what = node('div', 'what', label), strip = node('div', 'bar3'), nums = node('div', 'nums');
    const lost = draws === null ? 0 : Math.max(0, total - wins - draws - gaveUp);
    const parts = draws === null ? [['p', wins], ['o', Math.max(0, total - wins)]] : [['p', wins], ['d', draws], ['n', lost], ['g', gaveUp]];
    what.appendChild(node('span', '', games(total)));
    for (const [cls, n] of parts) if (n > 0) { const part = node('i', cls); part.style.width = `${(n / total) * 100}%`; strip.appendChild(part); }
    strip.setAttribute('aria-hidden', 'true');
    if (draws === null) nums.appendChild(node('b', 'p', `Players won ${wins} of ${total}`));
    else {
      nums.appendChild(node('b', 'p', `Players won ${wins}`));
      if (draws) nums.append(` · ${draws} drawn`);
      nums.append(' · '); nums.appendChild(node('b', 'n', `the network won ${lost}`));
      if (gaveUp) nums.append(` · ${gaveUp} given up`);
    }
    row.append(what, strip, nums); return row;
  };
  const wrap = node('div', 'res');
  if (!d.games) wrap.appendChild(node('p', 'none', 'No games yet.'));
  else {
    wrap.appendChild(node('h3', '', 'Who has won, by the network\'s strength'));
    const key = node('p', 'key'); for (const [cls, txt] of [['p', 'players won'], ['d', 'drawn'], ['n', 'the network won'], ['g', 'given up']]) { const k = node('span'); k.appendChild(node('i', cls)); k.append(txt); key.appendChild(k); }
    key.setAttribute('aria-hidden', 'true'); wrap.appendChild(key);
    const bars = node('div', 'bars');
    for (const b of d.bands.filter((x) => x.games)) bars.appendChild(bar(`At ${b.label} simulations`, b.games, b.wins, b.draws, b.gaveUp));
    wrap.appendChild(bars);
    if (d.countries.length) {
      wrap.appendChild(node('h3', '', 'By country'));
      const places = node('div', 'bars');
      for (const c of d.countries) places.appendChild(bar(placeName(c.country, ''), c.games, c.wins, null));
      wrap.appendChild(places);
    }
    // This visitor's own last game is the row with the id the board gave back for it.
    const rows = d.recent.map((r) => {
      const cell = node('td', 'place', placeName(r.country, r.region)); cell.appendChild(node('div', 'sub', `${r.sims} simulations · ${r.when}`));
      const mine = !!r.id && r.id === results.mineId, w = WORDS[r.result] || ['', '', ''];
      return [mine ? 'mine' : '', [cell, node('td', `n ${w[2]}`, mine ? w[1] : w[0])]];
    });
    if (rows.length) { wrap.appendChild(node('h3', '', 'Recent games')); wrap.appendChild(table(rows)); }
  }
  $('resultsTrial').hidden = !d.trial; body.replaceChildren(wrap);
}
// Would this game go to the board if it ended now (or, with leaving, if it were left now)?
function wouldCount(leaving) {
  if (!resultsAt || !results.data || results.data.closed || undone || sent) return false;
  if (!engine.model || engine.model !== results.data.network) return false;            // the board is for one network: this page's, or nothing is sent
  return leaving ? !over() && moves.length >= GIVE_UP_FROM : over();
}
// The one line under the board's controls about the leaderboard: why this game will not count, or what became of the last one. A press on it opens the leaderboard.
function showAfter() {
  const text = results.note || (undone && results.data && !sent ? 'This game will not count: Undo was used.' : '');
  $('afterText').textContent = text; $('after').hidden = !text;
}
// Send this game, once: when it ends, or (leaving) when a new game is started in the middle of it. If the
// sending fails, or is refused, or is answered with anything but a whole receipt, nothing is shown and
// nothing is tried again.
async function sendGame(leaving) {
  if (!wouldCount(leaving)) { showAfter(); return; }
  const o = cur().outcome, result = leaving ? 'gave-up' : o.kind === 'draw' ? 'draw' : o.winner === human ? 'win' : 'loss';
  const strength = low || sims(), body = JSON.stringify({ v: 1, net: engine.model, moves: moves.slice(), side: human, sims: strength, result });
  sent = true; saveGame();
  const turn = results.turn;                  // the game in hand as it stands now: the answer speaks only if it still stands so
  try {
    const r = await askJson(resultsAt.games, { method: 'POST', headers: { 'content-type': 'text/plain' }, body, keepalive: true });
    const a = r.ok ? readReceipt(r.data, LEVELS) : null;           // a status that is not a success is a refusal, whatever it says
    if (a) {
      if (a.board) results.data = a.board;                         // the board as it now is, this game on it
      let note = '';
      if (a.recorded) {
        // The receipt says which network the game was counted for. Its row and its number are this board's
        // only if that is the network this board shows; otherwise the game is recorded, and no more is said.
        const here = !!results.data && a.network === results.data.network;
        results.mineId = here ? a.id : '';
        const who = result === 'win' ? 'You won.' : result === 'loss' ? 'The network won.' : 'A draw.';
        note = leaving ? 'You gave up that game. Recorded as the network\'s win.'
          : result === 'win' && here ? `You won. Recorded: players have now won ${a.wins} of ${a.games} ${a.games === 1 ? 'game' : 'games'} at ${BAND[a.band]} simulations.`
          : `${who} Recorded.`;
      } else if (a.why === 'seen') note = 'This exact game was already recorded.';
      if (turn === results.turn) results.note = note;              // said only of the game it is about
    }
  } catch { /* nothing is shown */ }
  showResults(); showAfter();
}
async function loadResults() {
  if (!resultsAt) return;
  try {
    const r = await askJson(resultsAt.board, { cache: 'no-store' });
    results.data = r.ok ? readBoard(r.data, LEVELS) : null;
  } catch { return; }
  if (!results.data) return;
  showResults(); showAfter(); draw();
}

if (!restoreGame()) { human = prefs.side === 'R' ? (Math.random() < 0.5 ? 'A' : 'B') : prefs.side; saveGame(); }
showSide(); showChance(); draw();
// This script is a module, so it runs when the document has been parsed, and that is all the engine waits
// for: not the window's load event, nor DOMContentLoaded, which both wait for every other script on the page.
const begin = () => requestAnimationFrame(() => setTimeout(() => { startEngine(); loadResults(); }, 0));
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', begin); else begin();
