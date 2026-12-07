#!/usr/bin/env node
/** Local WASM search backed by the inference service in infer_server.py. */
import { createHash } from 'node:crypto';
import { readFileSync, statSync } from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';

import { rootWidth } from '../js/normal-duel-root-width.mjs';
import {
  createInitialState, applyAction, legalActions, decodeAction
} from '../js/normal-duel-engine.mjs';
import { CANONICAL_STRENGTH_CONFIG as CONFIG } from '../scripts/evaluation/normal-duel-strength-constants.mjs';
import { createNetGuard } from '../scripts/net-guard.mjs';
import { createStore, localPlayer } from './play-store.mjs';
import { defaultRoster, loadRoster, pick as pickOpponent, publicView as rosterView } from './play-roster.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..');
const argv = process.argv.slice(2);
const arg = (n, d) => { const i = argv.indexOf(`--${n}`); return i === -1 ? d : argv[i + 1]; };
const PORT = Number(arg('port', 8177));
const INFER = String(arg('infer', 'http://127.0.0.1:8099')).replace(/\/$/, '');
const ROSTER = loadRoster(arg('roster', process.env.QZ_PLAY_ROSTER)) ?? defaultRoster(INFER);
// Leaves per request. A batch of one uses sequential search.
const BATCH = Math.max(1, Number(arg('batch', process.env.QZ_PLAY_BATCH || 1)) || 1);
// The in-flight penalty. 0 keeps the search bit-identical to the sequential one
// and caps a batch at the surviving candidates; above 0 it batches deeper and
// becomes a DIFFERENT search, which is a strength question, not a speed one.
const VIRTUAL_LOSS = Math.max(0, Number(arg('virtual-loss', process.env.QZ_PLAY_VIRTUAL_LOSS || 0)) || 0);
// Loopback by DEFAULT: this serves a game with no authentication, so exposing it on
// a network has to be an explicit choice rather than something that happens because
// a port was free. Pass --host 0.0.0.0 to publish it.
const HOST = String(arg('host', '127.0.0.1'));
const store = createStore({ dir: arg('data', process.env.QZ_PLAY_DATA || path.join(HERE, 'data')) });

// ---------------------------------------------------------------- wasm loading
async function loadWasm() {
  const rel = `${ROOT}/rust/target/wasm-candidate/release`;
  const wasmPath = `${rel}/normal-duel-wasm_bg.wasm`;
  const wasm = await import(`${rel}/normal-duel-wasm.mjs`);
  const bytes = readFileSync(wasmPath);
  const instance = await wasm.default({ module_or_path: bytes });
  const memory = instance.memory ?? wasm.__wasm?.memory ?? wasm.memory;
  if (!memory || !(memory.buffer instanceof ArrayBuffer)) {
    throw new Error('wasm memory not reachable');
  }
  const build = createHash('sha256').update(bytes).digest('hex').slice(0, 16);
  return { wasm, memory, build, bytes: statSync(wasmPath).size };
}

// -------------------------------------------------------------- the evaluator
// One keep-alive agent for the whole process: a 512-simulation move is 512
// requests, and a fresh connection each time would dominate the measurement.
// noDelay: without TCP_NODELAY a 512-simulation move cost 25.6 s on Linux against
// 8.8 ms of actual network time -- ~40 ms of delayed-ACK stall per simulation. Both
// ends have to set it; one is not enough.
const agent = new http.Agent({ keepAlive: true, maxSockets: 4, noDelay: true });
const inferUrlCache = new Map();
const inferUrlFor = (base) => {
  let u = inferUrlCache.get(base);
  if (!u) { u = new URL(`${base}/infer`); inferUrlCache.set(base, u); }
  return u;
};

/**
 * The features MUST be copied out of wasm memory before any await.
 *
 * `Buffer.from(view.buffer, ...)` is a zero-copy window onto the wasm heap. Any wasm
 * allocation can grow that heap, which DETACHES the old ArrayBuffer -- and every
 * concurrent game shares one wasm instance here. When it detaches mid-request the
 * body write truncates, the server blocks forever waiting for bytes that never come,
 * and the move hangs with no error anywhere. A 3.2 KB copy against a multi-ms forward
 * costs nothing. Found by a search-scaling run where it hung 1 game for 90 minutes at
 * 0% CPU, and it is the likeliest cause of a game freezing mid-turn on the site.
 */
function inferOne(features, base = INFER) {
  const inferUrl = inferUrlFor(base);
  // copyBytesFrom, NOT Buffer.from: the latter coerces each float to a single byte
  // and silently sends a body a quarter of the right size.
  const body = Buffer.copyBytesFrom(features);   // copy NOW, before any await
  return new Promise((resolve, reject) => {
    const req = http.request({
      agent, hostname: inferUrl.hostname, port: inferUrl.port,
      path: inferUrl.pathname, method: 'POST',
      headers: { 'content-type': 'application/octet-stream', 'content-length': body.length }
    }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => {
        if (res.statusCode !== 200) return reject(new Error(`infer ${res.statusCode}`));
        const buf = Buffer.concat(chunks);
        resolve(new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4));
      });
    });
    req.on('socket', (sock) => sock.setNoDelay(true));
    // Belt and braces: if a request ever does stall, fail it rather than hanging the
    // turn. The client already retries.
    req.setTimeout(60000, () => req.destroy(new Error('infer_timeout')));
    req.on('error', reject);
    req.end(body);
  });
}

/* ---------------------------------------------------------------- eval cache
 * The network is FIXED for the life of this process, so a position's answer is
 * the same number every time it is asked for. Serving a repeat from memory is
 * therefore bit-identical to asking again, and removes a round trip -- unlike
 * inheriting a search tree, which changes what the search ranks on and measured
 * between -191 and +27 Elo depending on configuration.
 *
 * Measured in the eval harness: 48.3% of positions are repeats, and caching them
 * cut wall time about 30%. Two sources, both present here: this game's walls
 * commute, so the same position is reached by different move orders within one
 * turn and the tree -- being a tree, not a DAG -- evaluates each arrival
 * separately; and the position a player moves into was already explored last turn.
 *
 * Keyed on the FEATURE BYTES, never on the position. The features are what the
 * network sees, so if the encoding carries ply or repetition state then two
 * identical boards are legitimately different inputs and this cannot confuse them.
 *
 * GENERATIONS. Walls are only ever added in this ruleset -- `apply` pushes to
 * `walls` and decrements stock, and no action removes one -- so once the game has
 * N walls down, every cached position with fewer is unreachable. Entries are
 * bucketed by wall count and whole buckets below the current one are dropped in a
 * single map delete, AFTER a move has been served rather than before it.
 */
const evalCache = { buckets: new Map(), generation: 0, hits: 0, misses: 0 };

const cacheKey = (features) => Buffer.from(
  features.buffer, features.byteOffset, features.byteLength).toString('latin1');

function cacheLookup(key) {
  for (const bucket of evalCache.buckets.values()) {
    const hit = bucket.get(key);
    if (hit) return hit;
  }
  return undefined;
}

function cacheStore(key, value) {
  let bucket = evalCache.buckets.get(evalCache.generation);
  if (!bucket) { bucket = new Map(); evalCache.buckets.set(evalCache.generation, bucket); }
  bucket.set(key, value);
}

/** Drop everything the game can no longer reach. Call AFTER serving a move. */
function cacheEvict(wallCount) {
  evalCache.generation = wallCount;
  let dropped = 0;
  for (const key of [...evalCache.buckets.keys()]) {
    if (key < wallCount) { dropped += evalCache.buckets.get(key).size; evalCache.buckets.delete(key); }
  }
  return dropped;
}

// ------------------------------------------------------------------ AI move
/**
 * EVERY served move comes from the network, or no move is served at all.
 *
 * There is no heuristic path in here to fall back TO, but that alone does not make
 * the guarantee: this search returns a legal move even when the network's
 * contribution is worthless, and it has done exactly that twice. Once because
 * `pendingLeafMask()` was never called, so an all-zero policy was submitted and the
 * search ran with no priors; once because a wrong-sized body made the response
 * garbage. Both times the move was legal, the timings looked right, the root value
 * looked plausible, and the bot was simply weak. Nothing in the response said so.
 *
 * So the net's contribution is checked rather than assumed, and a violation throws
 * instead of returning a move:
 *
 *   net_bad_shape      the response must be exactly policyLen + 1 floats
 *   net_bad_value      the value must be finite and inside [-1, 1]; a NaN used to be
 *                      clamped to 0 at every leaf, which degrades the search to
 *                      priors-plus-visit-counts while every other signal looks fine
 *   net_mask_empty     a leaf handed to us always has a legal move, so an empty mask
 *                      means pendingLeafMask() is not filling the buffer
 *   net_degenerate     a leaf with legal moves must gain prior mass, and the legal
 *                      logits must not be flat (up to two tolerated, refused in bulk)
 *   net_never_consulted no leaf was network-informed
 *   net_input_ignored  every leaf returned bit-identical logits, so the network is
 *                      not reading the position it was given
 *
 * WHAT THIS DOES NOT PROVE. These are all checks on the RESPONSE, so they establish
 * that a live network answered plausibly and read its input -- not that it read the
 * CORRECT input. Request-side corruption (the Buffer.from bug sent a body a quarter of
 * the right size) yields a well-shaped varying policy for the wrong position, and only
 * the inference server's own length check catches that. `netLeaves` is evidence, not a
 * proof of correctness.
 */
async function aiMove({ wasm, memory }, state, sims, seed, base = INFER) {
  sims = Math.min(4096, Math.max(1, Math.trunc(sims)));
  const t0 = performance.now();
  const search = new wasm.NormalDuelSearch(
    JSON.stringify(CONFIG), JSON.stringify(state),
    JSON.stringify({ simulations: sims, maxConsidered: rootWidth(sims), cPuct: 1.25, seed })
  );
  const guard = createNetGuard(search.policyLen());
  try {
    if (BATCH > 1) {
      const policyLen = search.policyLen();
      const stride = search.featuresLen();          // one leaf's width, before resizing
      search.configureBatch(BATCH);
      search.setVirtualLoss(VIRTUAL_LOSS);

      for (;;) {
        const n = search.collectLeaves();
        if (n === 0) break;
        // Rebuilt after every wasm call: an allocation can grow the heap and
        // detach these views, which then read freed memory rather than throwing.
        const features = new Float32Array(memory.buffer, search.featuresPtr(), stride * n);
        // Send cache misses together. The guard still checks each leaf.
        const keys = [];
        const known = new Array(n);
        const missIndex = [];
        for (let i = 0; i < n; i += 1) {
          const key = base + "\0" + cacheKey(features.subarray(i * stride, (i + 1) * stride));
          keys.push(key);
          const hit = cacheLookup(key);
          if (hit) { known[i] = hit; evalCache.hits += 1; }
          else { missIndex.push(i); evalCache.misses += 1; }
        }
        let out = null;
        if (missIndex.length) {
          const send = new Float32Array(missIndex.length * stride);
          missIndex.forEach((index, slot) => {
            send.set(features.subarray(index * stride, (index + 1) * stride), slot * stride);
          });
          out = await inferOne(send, base);
          const want = missIndex.length * (policyLen + 1);
          if (out.length !== want) {
            throw new Error(`batch shape: got ${out.length} floats, want ${want}`);
          }
          missIndex.forEach((index, slot) => {
            const record = out.slice(slot * (policyLen + 1), (slot + 1) * (policyLen + 1));
            known[index] = record;
            cacheStore(keys[index], record);
          });
        }
        for (let i = 0; i < n; i += 1) {
          search.batchLeafMask(i);
          const mask = new Float32Array(memory.buffer, search.maskPtr(), policyLen);
          const { probs, value } = guard.classify(known[i], mask);
          new Float32Array(memory.buffer, search.policyPtr(), policyLen * BATCH)
            .set(probs, i * policyLen);
          new Float64Array(memory.buffer, search.valuesPtr(), BATCH)[i] = value;
        }
        search.submitBatch(n);
        if (guard.doomed) break;
      }
    } else
    while (!search.isDone()) {
      search.nextLeaf();
      if (search.isDone()) break;
      // Views are rebuilt every leaf on purpose: any wasm allocation can grow the
      // heap and detach an old ArrayBuffer, and a stale view then reads freed
      // memory rather than throwing.
      const features = new Float32Array(memory.buffer, search.featuresPtr(), search.featuresLen());
      const out = await inferOne(features, base);

      // submit() wants NON-NEGATIVE PROBABILITIES over the whole policy vector, not
      // the network's raw logits, and it validates every entry -- including ones behind
      // illegal codes. The guard does that conversion and records what the network
      // actually contributed at this leaf.
      //
      // pendingLeafMask() FILLS the mask buffer; maskPtr() only says where it lives.
      // Without this call the buffer stays zero, the masked softmax finds no legal
      // entry, an ALL-ZERO policy gets submitted (which submit() accepts), and the
      // search runs with no priors at all -- picking near-arbitrary moves while every
      // latency number and the root value still look plausible.
      //
      // Pointers are re-read after the await because any wasm allocation can grow the
      // heap and detach the buffers these views were built on.
      const policyLen = search.policyLen();
      search.pendingLeafMask();
      const mask = new Float32Array(memory.buffer, search.maskPtr(), policyLen);
      const { probs, value } = guard.classify(out, mask);
      new Float32Array(memory.buffer, search.policyPtr(), policyLen).set(probs);
      search.submit(value);

      // Stop as soon as the network is known to be broken. Waiting for the loop to end
      // meant a degenerate network at 4096 sims completed all 4096 round trips before
      // refusing, and each client retry would repeat that work.
      if (guard.doomed) break;
    }
    // Refuse rather than return. A caller cannot tell a priorless move from a real one
    // by looking at it, so this is the only place the distinction can be made.
    guard.finish();
    const code = search.actionCode();
    const used = search.simulationsUsed();
    const rootValue = search.rootValue();
    return {
      action: decodeAction(CONFIG, code),
      ms: Math.round(performance.now() - t0),
      sims: used, leaves: guard.leaves, rootValue,
      netLeaves: guard.netLeaves   // evidence-of-network, carried to the caller and log
    };
  } finally {
    search.free();
  }
}

// ------------------------------------------------------------------ the game
const games = new Map();
let nextId = 1;
// Only /dev uses these, and nothing ever removed them: a long-lived server accumulated
// one entry per game it had ever hosted. Bounded by dropping the oldest, which is safe
// because a game is addressed by id and an evicted one simply reads as unknown.
const MAX_GAMES = 200;
function freshGame(humanSide, sims, opponent = null) {
  const id = String(nextId++);
  games.set(id, { id, state: createInitialState(CONFIG), humanSide, sims, opponent, history: [] });
  while (games.size > MAX_GAMES) games.delete(games.keys().next().value);
  return games.get(id);
}
function view(g, extra = {}) {
  return {
    id: g.id, humanSide: g.humanSide, sims: g.sims,
    state: g.state, legal: legalActions(CONFIG, g.state),
    outcome: g.state.outcome, history: g.history.slice(-8), ...extra
  };
}

// ------------------------------------------------------------------- HTTP
const wasmBits = await loadWasm();
console.log(`[play] wasm ${wasmBits.build} (${wasmBits.bytes} bytes)`);
console.log(`[play] opponents: ${ROSTER.opponents.map((o) => o.id).join(', ')}`);

function json(res, code, obj) {
  const body = Buffer.from(JSON.stringify(obj));
  res.writeHead(code, { 'content-type': 'application/json', 'content-length': body.length });
  res.end(body);
}
async function readBody(req) {
  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  try {
    const data = JSON.parse(Buffer.concat(chunks).toString());
    if (data && typeof data === 'object' && !Array.isArray(data)) return data;
  } catch {
    // Invalid or incomplete request.
  }
  throw Object.assign(new Error('expected a JSON object'), { code: 400 });
}

const pages = new Map([
  ['/', path.join(HERE, 'play.html')],
  ['/play.html', path.join(HERE, 'play.html')],
  ['/dev', path.join(HERE, 'play-ui.html')],
  ['/js/normal-duel-engine.mjs', path.join(ROOT, 'js/normal-duel-engine.mjs')]
]);

async function networkHealth(opponent) {
  const response = await fetch(`${opponent.url}/healthz`, { signal: AbortSignal.timeout(5000) });
  if (!response.ok) throw new Error(`inference health HTTP ${response.status}`);
  const info = await response.json();
  if (!info.ok || (opponent.require && info.version !== opponent.require)
      || (opponent.sha256 && info.sha256 !== opponent.sha256)) {
    throw new Error('inference checkpoint does not match the roster');
  }
  return info;
}

function stateFromHistory(history, expect) {
  if (!Array.isArray(history)) throw Object.assign(new Error('expected a history array'), { code: 400 });
  let state = createInitialState(CONFIG);
  for (const entry of history) {
    let action = null;
    if (entry && entry.type === 'move') action = { kind: 'pawn', to: { r: entry.r, c: entry.c } };
    else if (entry && entry.type === 'wall') action = { kind: 'wall', wall: entry.k };
    else throw Object.assign(new Error('invalid history entry'), { code: 400 });
    try {
      state = applyAction(CONFIG, state, action);
    } catch (err) {
      throw Object.assign(new Error(`invalid history at ply ${state.ply}: ${err.message}`), { code: 400 });
    }
  }
  if (expect) {
    const p = state.position;
    const same = p.turn === expect.turn
      && p.pawns.A.r === expect.pawns?.A?.r && p.pawns.A.c === expect.pawns?.A?.c
      && p.pawns.B.r === expect.pawns?.B?.r && p.pawns.B.c === expect.pawns?.B?.c
      && p.stock.A === Number(expect.stock?.A) && p.stock.B === Number(expect.stock?.B)
      // The wall SET, not just its size. Comparing counts let a same-count,
      // different-keys divergence through, which is the one case where the server
      // would search a board the player is not looking at -- the exact thing this
      // check exists to prevent.
      && [...p.walls].map(String).sort().join('|')
         === Array.from(expect.walls || []).map(String).sort().join('|');
    if (!same) {
      throw Object.assign(new Error('history_replay_mismatch'), { code: 400 });
    }
  }
  return state;
}

http.createServer(async (req, res) => {
  try {
    const route = req.url.split('?')[0];
    if (req.method === 'GET' && pages.has(route)) {
      const body = readFileSync(pages.get(route));
      const type = route.endsWith('.mjs') ? 'text/javascript' : 'text/html';
      res.writeHead(200, { 'content-type': type + '; charset=utf-8' });
      return res.end(body);
    }
    if (req.method === 'GET' && route === '/api/opponents') return json(res, 200, rosterView(ROSTER));
    if (req.method === 'GET' && route === '/api/leaderboard') return json(res, 200, store.leaderboard());
    if (req.method === 'GET' && route === '/api/me') return json(res, 200, { user: localPlayer });
    if (req.method === 'POST' && route === '/api/result') {
      const game = store.recordGame(await readBody(req));
      return json(res, 200, { ok: true, game });
    }
    if (req.method === 'POST' && route === '/api/bestmove') {
      const b = await readBody(req);
      const sims = Math.max(1, Math.min(4096, Number(b.sims) || 128));
      const state = stateFromHistory(b.history || [], b.expect);
      const opp = pickOpponent(ROSTER, b.opponent);
      await networkHealth(opp);
      const mv = await aiMove(wasmBits, state, sims, Number(b.seed) || 1, opp.url);
      // After the search, never before it. Walls only ever go down, so anything
      // cached from a shallower position is unreachable and its bucket can go --
      // a couple of map deletes, off the path to a move.
      cacheEvict(state.position.walls.length);
      console.log(`[play] move vs=${opp.id} ply=${state.ply} sims=${sims} ${mv.ms}ms `
        + `net=${mv.netLeaves}/${mv.leaves} v=${mv.rootValue.toFixed(3)} `
        + `-> ${JSON.stringify(mv.action)}`);
      return json(res, 200, { ...mv, turn: state.position.turn, ply: state.ply, opponent: opp.id });
    }
    if (req.method === 'GET' && route === '/api/health') {
      try {
        const network = await networkHealth(pickOpponent(ROSTER));
        return json(res, 200, { ok: true, wasm: wasmBits.build, network });
      } catch (error) {
        return json(res, 503, { ok: false, wasm: wasmBits.build, error: error.message });
      }
    }
    if (req.method === 'POST' && route === '/api/new') {
      const b = await readBody(req);
      const opponent = pickOpponent(ROSTER, b.opponent);
      await networkHealth(opponent);
      const g = freshGame(b.humanSide === 'B' ? 'B' : 'A', Number(b.sims) || 128,
                          opponent.id);
      // If the human is B, A moves first and A is the machine.
      if (g.state.position.turn !== g.humanSide) {
        const mv = await aiMove(wasmBits, g.state, g.sims, g.state.ply + 1,
                                opponent.url);
        g.state = applyAction(CONFIG, g.state, mv.action);
        g.history.push({ by: 'ai', ...mv });
        return json(res, 200, view(g, { ai: mv }));
      }
      return json(res, 200, view(g));
    }
    if (req.method === 'POST' && route === '/api/move') {
      const b = await readBody(req);
      const g = games.get(String(b.id));
      if (!g) return json(res, 404, { error: 'no such game' });
      if (g.state.outcome.kind !== 'ongoing') return json(res, 400, { error: 'game over' });
      if (g.state.position.turn !== g.humanSide) return json(res, 400, { error: 'not your turn' });
      if (g.pending) return json(res, 409, { error: 'move already in progress' });
      g.pending = true;
      try {
        const sims = Number(b.sims) || g.sims;
        let next;
        try {
          next = applyAction(CONFIG, g.state, b.action);
        } catch (error) {
          return json(res, 400, { error: error.message });
        }
        const history = [{ by: 'human', action: b.action }];
        let ai;
        if (next.outcome.kind === 'ongoing') {
          const opponent = pickOpponent(ROSTER, g.opponent);
          await networkHealth(opponent);
          ai = await aiMove(wasmBits, next, sims, next.ply + 1, opponent.url);
          next = applyAction(CONFIG, next, ai.action);
          history.push({ by: 'ai', ...ai });
        }
        g.state = next;
        g.sims = sims;
        g.history.push(...history);
        return json(res, 200, view(g, ai ? { ai } : {}));
      } finally {
        g.pending = false;
      }
    }
    res.writeHead(404); res.end('not found');
  } catch (err) {
    console.error('[play]', err);
    json(res, err.code === 400 ? 400 : 500, { error: String(err && err.message || err) });
  }
}).listen(PORT, HOST, () => {
  console.log(`[play] listening on http://${HOST}:${PORT}`
    + (HOST === '127.0.0.1' ? '' : '  (published beyond loopback)'));
});
