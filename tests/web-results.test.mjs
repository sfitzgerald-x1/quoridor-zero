// The play page's dealings with a board of results (web/src/results.mjs), run without a browser: the address,
// the one way a request is made, and what is taken from an answer and from a saved game.
import assert from 'node:assert/strict';
import test from 'node:test';
import { applyAction, createInitialState, decodeAction } from '../js/normal-duel-engine.mjs';
import { askJson, readBoard, readReceipt, readSaved, resultsAddresses, savedReport } from '../web/src/results.mjs';

// the page's own configuration of the rules (web/src/play.js), and its way of playing a saved game's moves again
const CONFIG = Object.freeze({
  ruleset: 'normal-duel-v1', rows: 9, columns: 9, start: { A: { r: 8, c: 4 }, B: { r: 0, c: 4 } }, goalRows: { A: 0, B: 8 }, initialStock: { A: 10, B: 10 },
  jumpRule: 'permissive-adjacent-exit-v1', repetitionThreshold: 3, plyCap: 200, firstPlayer: 'A'
});
const replay = (codes) => {
  const st = [createInitialState(CONFIG)];
  for (const code of codes) st.push(applyAction(CONFIG, st[st.length - 1], decodeAction(CONFIG, code)));
  return st[st.length - 1].outcome.kind === 'ongoing' ? st : null;
};

const STRENGTHS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192];
const board = () => ({
  v: 1, network: 'quoridor-zero-v1', games: 7,
  bands: [{ band: '8-32', games: 4, wins: 1, draws: 1, gaveUp: 1 }, { band: '64-128', games: 3, wins: 0, draws: 0, gaveUp: 0 }, { band: '256+', games: 0, wins: 0, draws: 0, gaveUp: 0 }],
  recent: [{ id: '0123456789abcdef', country: 'US', region: 'California', sims: 64, result: 'loss', when: 'today' }, { id: 'ffff', country: '', region: '', sims: 16, result: 'gave-up', when: 'earlier' }],
  countries: [{ country: 'US', games: 5, wins: 1 }, { country: 'DE', games: 1, wins: 0 }]
});
const changed = (edit) => { const b = board(); edit(b); return b; };

test('the two addresses are made from a plain address, and from nothing else', () => {
  assert.deepEqual(resultsAddresses('https://example.org/results/'), { board: 'https://example.org/results/board', games: 'https://example.org/results/games' });
  assert.deepEqual(resultsAddresses('http://localhost:8787/'), { board: 'http://localhost:8787/board', games: 'http://localhost:8787/games' });
  for (const bad of ['', 'https://user:secret@example.org/results/', 'https://example.org/results/?a=1', 'https://example.org/results/#a', 'https://example.org/results', 'http://example.org/results/', 'javascript:alert(1)', 'results/'])
    assert.equal(resultsAddresses(bad), null, bad);
});

test('a board as it should be is taken, and only the rows that are shown are kept', () => {
  const b = readBoard(board(), STRENGTHS);
  assert.equal(b.network, 'quoridor-zero-v1'); assert.equal(b.games, 7); assert.equal(b.closed, false); assert.equal(b.trial, false);
  assert.deepEqual(b.bands[0], { band: '8-32', label: '8 to 32', games: 4, wins: 1, draws: 1, gaveUp: 1 });
  assert.equal(b.recent.length, 2); assert.equal(b.countries.length, 2);
  assert.equal(readBoard(changed((x) => { x.closed = true; x.dev = true; }), STRENGTHS).closed, true);
  assert.equal(readBoard(changed((x) => { x.closed = true; x.dev = true; }), STRENGTHS).trial, true);
  // a field the page does not know is passed over
  assert.ok(readBoard(changed((x) => { x.motto = 'hello'; x.bands[0].colour = 'red'; }), STRENGTHS));
  // an empty board
  assert.ok(readBoard({ v: 1, network: 'n', games: 0, bands: [], recent: [], countries: [] }, STRENGTHS));
  // more rows than are shown: all must be right, the first ten are kept
  const many = changed((x) => { x.games = 40; x.bands[2].games = 33; x.recent = Array.from({ length: 30 }, (_, i) => ({ id: `row${i}`, country: 'US', region: '', sims: 8, result: 'win', when: 'today' })); });
  assert.equal(readBoard(many, STRENGTHS).recent.length, 10);
});

test('a board that is not wholly as it should be is no board', () => {
  const no = (what, value) => assert.equal(readBoard(value, STRENGTHS), null, what);
  no('the envelope alone', { v: 1 });
  no('not an object', [board()]); no('null', null); no('a string', JSON.stringify(board()));
  no('another version', changed((x) => { x.v = 2; }));
  no('no network', changed((x) => { x.network = ''; })); no('a network that is a list', changed((x) => { x.network = ['quoridor-zero-v1']; }));
  // "closed" as a word would be read as open, and a game sent to a board that said it was closed
  no('closed as a word', changed((x) => { x.closed = 'true'; })); no('closed as false', changed((x) => { x.closed = false; })); no('closed as a number', changed((x) => { x.closed = 1; }));
  no('dev as a word', changed((x) => { x.dev = 'true'; }));
  no('no bands', changed((x) => { delete x.bands; })); no('bands not a list', changed((x) => { x.bands = {}; }));
  no('a band nobody knows', changed((x) => { x.bands[0].band = '1-2'; }));
  no('a band given as a list', changed((x) => { x.bands[0].band = ['8-32']; }));
  no('a band twice', changed((x) => { x.bands[1].band = '8-32'; }));
  no('more wins than games', changed((x) => { x.bands[0].wins = 50; }));
  no('wins, draws and games given up that are more than the games', changed((x) => { x.bands[0].draws = 3; }));
  no('a count that is not whole', changed((x) => { x.bands[0].wins = 0.5; })); no('a count below nothing', changed((x) => { x.bands[0].wins = -1; }));
  no('a count as a word', changed((x) => { x.bands[0].games = '4'; })); no('no count of games given up', changed((x) => { delete x.bands[0].gaveUp; }));
  no('games that are not the bands\' games', changed((x) => { x.games = 8; }));
  no('a result nobody knows', changed((x) => { x.recent[0].result = 'won'; })); no('a result given as a list', changed((x) => { x.recent[0].result = ['win']; }));
  no('a strength the page cannot play at', changed((x) => { x.recent[0].sims = 100; })); no('a strength as a word', changed((x) => { x.recent[0].sims = '64'; }));
  no('a country that is not a code', changed((x) => { x.recent[0].country = 'usa'; })); no('a country given as a list', changed((x) => { x.recent[0].country = ['US']; }));
  no('a region without a country', changed((x) => { x.recent[1].region = 'Bavaria'; })); no('a region too long', changed((x) => { x.recent[0].region = 'x'.repeat(61); }));
  no('a "when" nobody knows', changed((x) => { x.recent[0].when = 'just now'; }));
  no('an id that is not one', changed((x) => { x.recent[0].id = '<b>'; })); no('an id given as a list', changed((x) => { x.recent[0].id = ['abc']; }));
  no('a row that is not an object', changed((x) => { x.recent[0] = 'row'; }));
  no('more rows than games', changed((x) => { x.games = 1; x.bands = [{ band: '8-32', games: 1, wins: 0, draws: 0, gaveUp: 0 }]; x.countries = []; }));
  no('a country with more wins than games', changed((x) => { x.countries[0].wins = 6; })); no('a country with no games', changed((x) => { x.countries[1].games = 0; }));
  no('a country twice', changed((x) => { x.countries[1].country = 'US'; })); no('countries with more games than the board', changed((x) => { x.countries[0].games = 7; }));
  // a country cannot have won what no band has: the bands here hold one win between them
  no('countries with more wins than the bands', changed((x) => { x.countries[0].wins = 1; x.countries[1].wins = 1; }));
});

test('a receipt is taken whole or not at all', () => {
  const kept = { recorded: true, id: '0123456789abcdef', network: 'quoridor-zero-v1', band: '64-128', games: 3, wins: 1 };
  assert.deepEqual(readReceipt(kept, STRENGTHS), { ...kept, board: null });
  assert.equal(readReceipt({ ...kept, board: board() }, STRENGTHS).board.games, 7);
  assert.deepEqual(readReceipt({ recorded: false, why: 'seen' }, STRENGTHS), { recorded: false, why: 'seen', board: null });
  assert.deepEqual(readReceipt({ recorded: false }, STRENGTHS), { recorded: false, why: '', board: null });
  for (const [what, bad] of [
    ['recorded as a word', { ...kept, recorded: 'true' }], ['no id', { ...kept, id: undefined }], ['an id given as a list', { ...kept, id: ['abc'] }],
    ['a band nobody knows', { ...kept, band: 'all' }], ['a band given as a list', { ...kept, band: ['64-128'] }],
    ['more wins than games', { ...kept, wins: 50, games: 1 }], ['no games', { ...kept, games: 0, wins: 0 }], ['wins as a word', { ...kept, wins: '1' }],
    ['a network given as a list', { ...kept, network: ['quoridor-zero-v1'] }],
    ['a board in it that is not one', { ...kept, board: { v: 1 } }], ['a board in a refusal that is not one', { recorded: false, why: 'seen', board: { v: 1 } }],
    ['not an object', 'recorded'], ['null', null]
  ]) assert.equal(readReceipt(bad, STRENGTHS), null, what);
});

test('a saved game that does not say, whole, how it stands with the board is never sent', () => {
  // as this page writes it
  assert.deepEqual(savedReport({ undone: false, sent: false, low: 0 }, STRENGTHS), { undone: false, sent: false, low: 0 });
  assert.deepEqual(savedReport({ undone: true, sent: false, low: 64 }, STRENGTHS), { undone: true, sent: false, low: 64 });
  assert.deepEqual(savedReport({ undone: false, sent: true, low: 8192 }, STRENGTHS), { undone: false, sent: true, low: 8192 });
  // anything else comes back as dealt with (sent), so nothing can be sent for it; it is still played
  const barred = { undone: false, sent: true, low: 0 };
  for (const [what, saved] of [
    ['an older version, which kept neither', { v: 1, moves: [76], human: 'A' }],
    ['Undo as a word', { undone: 'true', sent: false, low: 0 }], ['sent as a word', { undone: false, sent: 'true', low: 0 }], ['sent as a word that reads as no', { undone: false, sent: 'false', low: 0 }],
    ['sent missing', { undone: false, low: 0 }], ['Undo missing', { sent: false, low: 0 }], ['Undo as a number', { undone: 0, sent: false, low: 0 }],
    ['a strength the page cannot play at', { undone: false, sent: false, low: 100 }], ['a strength as a word', { undone: false, sent: false, low: '64' }], ['no strength', { undone: false, sent: false }],
    ['nothing', null]
  ]) assert.deepEqual(savedReport(saved, STRENGTHS), barred, what);
});

test('a saved game is taken back whole or not at all', () => {
  const PREFIX = [67, 13, 58, 22, 49, 31, 48, 30];                // eight legal moves, four a side
  const saved = (more) => ({ v: 1, human: 'A', moves: PREFIX.slice(), salt: 12345, chances: [[2, 0.5], [4, 0.45]], undone: false, sent: false, low: 16, ...more });
  const read = (d) => readSaved(d, STRENGTHS, CONFIG.plyCap, replay);
  const g = read(saved());
  assert.deepEqual(g.moves, PREFIX); assert.equal(g.states.length, 9); assert.equal(g.human, 'A'); assert.equal(g.salt, 12345);
  assert.deepEqual(g.chances, [[2, 0.5], [4, 0.45]]); assert.deepEqual([g.undone, g.sent, g.low], [false, false, 16]);
  // an older version's game, with no word on Undo or sending: taken back to be played, and never to be sent
  const old = read({ v: 1, human: 'B', moves: PREFIX.slice(), salt: 7 });
  assert.deepEqual([old.moves.length, old.undone, old.sent, old.low], [8, false, true, 0]);
  // A salt that is JSON and is not a number. With each way the flags can stand, the answer is the same: nothing.
  // (Read part by part, such a game once came back "not restored" with its eight moves kept and free to be sent.)
  for (const salt of [{ toString: null }, { valueOf: null }, '12345', 1.5, -1, 2 ** 31, null, [1], true])
    for (const flags of [{ undone: undefined, sent: undefined, low: undefined }, { undone: true }, { sent: true }, {}])
      assert.equal(read(JSON.parse(JSON.stringify(saved({ salt, ...flags })))), null, `salt ${JSON.stringify(salt)} with ${JSON.stringify(flags)}`);
  assert.equal(read(JSON.parse('{"v":1,"human":"A","moves":[67,13,58,22,49,31,48,30],"undone":false,"sent":false,"low":0}')), null, 'no salt at all');
  // and every other way it can be wrong
  for (const [what, d] of [
    ['a move that is not legal', saved({ moves: [67, 13, 67] })], ['a move that is not a code', saved({ moves: [67, '13'] })], ['a code that is no action', saved({ moves: [9999] })],
    ['moves that are not a list', saved({ moves: '67,13' })], ['more moves than a game can have', saved({ moves: Array(201).fill(67) })],
    ['a side that is not one', saved({ human: 'C' })], ['another version', saved({ v: 2 })], ['a list', [saved()]], ['nothing', null], ['a word', 'game']
  ]) assert.equal(read(d), null, what);
  // a replay that fails in some way nobody foresaw is "nothing" too, not an error let out
  assert.equal(readSaved(saved(), STRENGTHS, 200, () => { throw new Error('unforeseen'); }), null);
  assert.equal(readSaved(saved(), STRENGTHS, 200, () => null), null, 'a game that is over is not one in progress');
  // chances that are not marks this page could have written are dropped, and the game is still taken back
  for (const chances of [[[9, 0.5]], [[2, 2]], [[4, 0.5], [2, 0.5]], 'half', [[2, '0.5']]]) assert.deepEqual(read(saved({ chances })).chances, []);
});

// ---- the one way a request is made, against stand-ins for fetch
const answering = (body, { status = 200, headers = {} } = {}) => async () => new Response(body, { status, headers });
const stream = (step) => new ReadableStream({ pull: step });

test('a request carries no cookies and no referrer, and its answer is read as JSON', async () => {
  let asked = null;
  const r = await askJson('https://example.org/results/board', { cache: 'no-store' }, { fetchFn: async (address, init) => { asked = { address, init }; return new Response('{"v":1}'); } });
  assert.deepEqual(r, { ok: true, status: 200, data: { v: 1 } });
  assert.equal(asked.address, 'https://example.org/results/board');
  assert.equal(asked.init.credentials, 'omit'); assert.equal(asked.init.referrerPolicy, 'no-referrer'); assert.equal(asked.init.cache, 'no-store');
  assert.ok(asked.init.signal instanceof AbortSignal);
  // a caller cannot turn them back on
  await askJson('https://example.org/', { credentials: 'include', referrerPolicy: 'unsafe-url' }, { fetchFn: async (address, init) => { asked = { address, init }; return new Response('{}'); } });
  assert.equal(asked.init.credentials, 'omit'); assert.equal(asked.init.referrerPolicy, 'no-referrer');
});

test('a status that is not a success is told apart, so that a game refused is not taken as recorded', async () => {
  const r = await askJson('https://example.org/results/games', { method: 'POST' }, { fetchFn: answering('{"recorded":true}', { status: 429 }) });
  assert.equal(r.ok, false); assert.equal(r.status, 429);
});

test('an answer that is too long is dropped: by what it says of its length, and by what arrives', async () => {
  await assert.rejects(askJson('https://example.org/', {}, { bytes: 100, fetchFn: answering('{}', { headers: { 'content-length': '5000' } }) }), /too long/);
  // a body that never ends: the reading stops at the limit, long before the deadline
  let sent = 0;
  const endless = async () => new Response(stream((c) => { sent += 1; c.enqueue(new Uint8Array(1024).fill(32)); }));
  await assert.rejects(askJson('https://example.org/', {}, { bytes: 64 * 1024, ms: 60000, fetchFn: endless }), /too long/);
  assert.ok(sent <= 80, `the body was read ${sent} KB in, not to its end`);
  // just under the limit is read
  const just = `{"pad":"${'x'.repeat(900)}"}`;
  assert.equal((await askJson('https://example.org/', {}, { bytes: 1000, fetchFn: answering(just) })).data.pad.length, 900);
});

test('an answer that does not come in time is dropped: before its headers, or in the middle of its body', async () => {
  let stopped = false;
  const never = (address, init) => new Promise((_, no) => { init.signal.addEventListener('abort', () => { stopped = true; no(new Error('stopped')); }); });
  await assert.rejects(askJson('https://example.org/', {}, { ms: 30, fetchFn: never }), /no answer in time/);
  assert.equal(stopped, true, 'the request was told to stop');
  // headers at once, then a body that sends a little and stalls for ever
  let first = true;
  const stalls = async () => new Response(stream((c) => { if (first) { first = false; c.enqueue(new TextEncoder().encode('{"v":')); } else return new Promise(() => {}); }));
  const t0 = Date.now();
  await assert.rejects(askJson('https://example.org/', {}, { ms: 50, fetchFn: stalls }), /no answer in time/);
  assert.ok(Date.now() - t0 < 2000);
});

test('an answer that is not JSON is dropped', async () => {
  await assert.rejects(askJson('https://example.org/', {}, { fetchFn: answering('<html>not found</html>') }));
  await assert.rejects(askJson('https://example.org/', {}, { fetchFn: answering('') }));
});
