// The page's dealings with a board of results, kept apart from the page so that they can be run without a
// browser (../../tests/web-results.test.mjs): the address, the one way a request is made, and what is taken
// from an answer and from a saved game. Nothing here touches the document, and the build uses the first
// of them too (../page.mjs), so the build and the page keep one rule for the address.
//
// The rule for everything read here is the same: it is what it should be, whole, or it is nothing. A field
// of the wrong type, a word that is not one of the known words, or numbers that cannot be true together
// are not mended: the answer is dropped. Fields this page does not know are passed over.

export const BAND = Object.freeze({ '8-32': '8 to 32', '64-128': '64 to 128', '256+': '256 and over' });
export const RESULTS = Object.freeze(['win', 'loss', 'draw', 'gave-up']);
const WHEN = ['today', 'yesterday', 'this week', 'earlier'];
const ID = /^[A-Za-z0-9_-]{1,32}$/, COUNTRY = /^[A-Z]{2}$/;
export const ROWS = 10, COUNTRIES = 12;       // no more than these are shown
export const DEADLINE_MS = 20000, MOST_BYTES = 65536;

// ---- the address
// https, or http on this machine alone (localhost, for trying things); no name or password in it; no query
// and no fragment; a path ending in "/"; and written as a browser writes it, so that what is checked is
// what is used. Returns the two addresses the page asks, or null.
export function resultsAddresses(text) {
  let u;
  try { u = new URL(String(text)); } catch { return null; }
  const here = ['localhost', '127.0.0.1', '[::1]'].includes(u.hostname);
  if (u.protocol !== 'https:' && !(u.protocol === 'http:' && here)) return null;
  if (u.username || u.password || /[?#]/.test(u.href) || !u.pathname.endsWith('/') || u.href !== text) return null;
  return { board: new URL('board', u).href, games: new URL('games', u).href };
}

// ---- one request
// The answer as JSON, with a deadline that covers the reading of the body and a limit on its size: an
// address that never finishes answering, or answers without end, costs the page a wait and no more.
// Nothing of the visitor goes with it but the request itself: no cookies, no referrer.
// Returns { ok, status, data }; throws if there is no answer in time, if it is too long, or if it is not JSON.
export async function askJson(address, init = {}, { ms = DEADLINE_MS, bytes = MOST_BYTES, fetchFn = fetch } = {}) {
  const stop = new AbortController();
  let timer;
  const late = new Promise((_, no) => { timer = setTimeout(() => { stop.abort(); no(new Error('no answer in time')); }, ms); });
  late.catch(() => {});                       // it may lose the race below; that is not an error left unhandled
  const work = (async () => {
    const r = await fetchFn(address, { ...init, credentials: 'omit', referrerPolicy: 'no-referrer', signal: stop.signal });
    if (Number(r.headers.get('content-length')) > bytes) throw new Error('too long');
    const parts = []; let got = 0;
    const take = (part) => { got += part.byteLength; if (got > bytes) throw new Error('too long'); parts.push(part); };
    if (r.body && r.body.getReader) {
      const reader = r.body.getReader();
      for (;;) { const { done, value } = await reader.read(); if (done) break; take(value); }
    } else take(new Uint8Array(await r.arrayBuffer()));
    const all = new Uint8Array(got); let at = 0;
    for (const part of parts) { all.set(part, at); at += part.byteLength; }
    return { ok: r.ok, status: r.status, data: JSON.parse(new TextDecoder().decode(all)) };
  })();
  work.catch(() => {});
  try { return await Promise.race([work, late]); } catch (err) { stop.abort(); throw err; } finally { clearTimeout(timer); }
}

// ---- what is taken from an answer
const plain = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);
const whole = (v) => Number.isInteger(v) && v >= 0 && v <= 1e9;
const text = (v, most) => typeof v === 'string' && v.length <= most;
const sum = (list, key) => list.reduce((a, x) => a + x[key], 0);

// A board: { v: 1, network, games, bands: [{ band, games, wins, draws, gaveUp }], recent: [{ id, country,
// region, sims, result, when }], countries: [{ country, games, wins }] }, with "closed": true if it is taking
// no games and "dev": true if it is a trial run. strengths: the numbers of simulations this page can play at.
// Returns the board as the page shows it, or null if any of it is not as it should be.
export function readBoard(d, strengths) {
  if (!plain(d) || d.v !== 1 || !text(d.network, 64) || !d.network || !whole(d.games)) return null;
  for (const flag of ['closed', 'dev']) if (Object.hasOwn(d, flag) && d[flag] !== true) return null;
  if (!Array.isArray(d.bands) || !Array.isArray(d.recent) || !Array.isArray(d.countries)) return null;

  const bands = [];
  for (const b of d.bands) {
    if (!plain(b) || typeof b.band !== 'string' || !Object.hasOwn(BAND, b.band) || bands.some((x) => x.band === b.band)) return null;
    if (![b.games, b.wins, b.draws, b.gaveUp].every(whole) || b.wins + b.draws + b.gaveUp > b.games) return null;
    bands.push({ band: b.band, label: BAND[b.band], games: b.games, wins: b.wins, draws: b.draws, gaveUp: b.gaveUp });
  }
  if (sum(bands, 'games') !== d.games) return null;               // the board's games are its bands' games

  const recent = [];
  for (const r of d.recent) {
    if (!plain(r) || typeof r.id !== 'string' || !ID.test(r.id)) return null;
    if (typeof r.country !== 'string' || (r.country !== '' && !COUNTRY.test(r.country))) return null;
    if (!text(r.region, 60) || (r.country === '' && r.region !== '')) return null;
    if (typeof r.sims !== 'number' || !strengths.includes(r.sims)) return null;
    if (typeof r.result !== 'string' || !RESULTS.includes(r.result) || typeof r.when !== 'string' || !WHEN.includes(r.when)) return null;
    recent.push({ id: r.id, country: r.country, region: r.region, sims: r.sims, result: r.result, when: r.when });
  }
  if (recent.length > d.games) return null;

  const countries = [];
  for (const c of d.countries) {
    if (!plain(c) || typeof c.country !== 'string' || !COUNTRY.test(c.country) || countries.some((x) => x.country === c.country)) return null;
    if (!whole(c.games) || c.games < 1 || !whole(c.wins) || c.wins > c.games) return null;
    countries.push({ country: c.country, games: c.games, wins: c.wins });
  }
  if (sum(countries, 'games') > d.games || sum(countries, 'wins') > sum(bands, 'wins')) return null;   // countries' games and wins are among the board's

  return { trial: d.dev === true, closed: d.closed === true, network: d.network, games: d.games, bands, recent: recent.slice(0, ROWS), countries: countries.slice(0, COUNTRIES) };
}

// The answer to a game sent: { recorded: true, id, network, band, games, wins } for one that was kept (the
// row's id; the network it was counted for; that strength's games and players' wins, this one among them),
// or { recorded: false, why }. Either may carry "board": the board as it now is.
// Returns it with the board read as above, or null if any of it is not as it should be. A receipt's numbers are
// checked for themselves (wins no more than games); they are not checked against the board it carries.
export function readReceipt(a, strengths) {
  if (!plain(a) || typeof a.recorded !== 'boolean') return null;
  let board = null;
  if (Object.hasOwn(a, 'board')) { board = readBoard(a.board, strengths); if (!board) return null; }
  if (!a.recorded) return { recorded: false, why: typeof a.why === 'string' ? a.why.slice(0, 24) : '', board };
  if (typeof a.id !== 'string' || !ID.test(a.id) || !text(a.network, 64) || !a.network) return null;
  if (typeof a.band !== 'string' || !Object.hasOwn(BAND, a.band) || !whole(a.games) || a.games < 1 || !whole(a.wins) || a.wins > a.games) return null;
  return { recorded: true, id: a.id, network: a.network, band: a.band, games: a.games, wins: a.wins, board };
}

// ---- what is taken from a saved game
// A game in progress is kept in the browser with three things about the board: whether Undo was used in it,
// whether it has been sent, and the weakest strength the network played it at (0: none yet). A saved game
// that does not say all three, as this page writes them, is one this page cannot vouch for: an older
// version's, or one that was altered. It is played on, and it is never sent: it comes back as dealt with.
export function savedReport(d, strengths) {
  const whole3 = plain(d) && typeof d.undone === 'boolean' && typeof d.sent === 'boolean' && (d.low === 0 || (typeof d.low === 'number' && strengths.includes(d.low)));
  return whole3 ? { undone: d.undone, sent: d.sent, low: d.low } : { undone: false, sent: true, low: 0 };
}

// The whole of a saved game, or null: all of it is read and checked here, into a value of its own, before the
// page takes any of it. So a saved game that fails at any point leaves the page with nothing of it, and the
// page starts a new game. replay(moves) plays the moves from the start by the rules and returns the positions,
// or null if the game is over; it throws if a move is not a legal one.
//   { v: 1, human: 'A' | 'B', moves: [codes], salt: whole number, chances: [[moves played, 0..1], ...], undone, sent, low }
export function readSaved(d, strengths, mostMoves, replay) {
  try {
    if (!plain(d) || d.v !== 1 || (d.human !== 'A' && d.human !== 'B')) return null;
    if (!Array.isArray(d.moves) || d.moves.length > mostMoves || !d.moves.every((c) => Number.isInteger(c) && c >= 0)) return null;
    if (!Number.isInteger(d.salt) || d.salt < 0 || d.salt > 0x7fffffff) return null;
    const moves = d.moves.slice(), states = replay(moves);
    if (!Array.isArray(states) || states.length !== moves.length + 1) return null;
    // the chances kept with it: only marks this page could have written, in order and within the game; else none
    let chances = [];
    if (Array.isArray(d.chances)) for (const c of d.chances) {
      const mark = Array.isArray(c) && c.length === 2 && Number.isInteger(c[0]) && typeof c[1] === 'number' && Number.isFinite(c[1]);
      if (!mark || c[0] < 1 || c[0] > moves.length || c[1] < 0 || c[1] > 1 || (chances.length && c[0] <= chances[chances.length - 1][0])) { chances = []; break; }
      chances.push([c[0], c[1]]);
    }
    return { human: d.human, moves, salt: d.salt, states, chances, ...savedReport(d, strengths) };
  } catch { return null; }
}
