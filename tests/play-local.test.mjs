import assert from 'node:assert/strict';
import { appendFileSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { defaultRoster, publicView } from '../play/play-roster.mjs';
import { createStore } from '../play/play-store.mjs';

test('the local roster pins the served weights and qualifies the pool rating', () => {
  const roster = defaultRoster();
  assert.equal(roster.opponents.length, 1);
  const [opponent] = roster.opponents;
  assert.equal(roster.defaultId, 'quoridor-zero-v1');
  assert.equal(opponent.require, roster.defaultId);
  assert.equal(opponent.url, 'http://127.0.0.1:8099');
  assert.equal(opponent.sha256, '5045033cfc2c2526a5b256da3e756ce4457e8de90cbec0dd99b0b664e5a1f336');
  const [display] = publicView(roster).opponents;
  assert.equal(display.elo, 588);
  assert.equal(display.measuredAt, 'a nominal 128 simulations using the historical depth-one Gumbel root search. Bradley–Terry pool member 000 (b1-iter-252) anchors 0 Elo. The local board uses full-tree search');
});

test('finished local games survive reopening the store, including draws and forfeits', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'qz-games-'));
  t.after(() => rmSync(dir, { force: true, recursive: true }));
  const store = createStore({ dir });
  for (const result of ['win', 'loss', 'draw', 'forfeit']) {
    store.recordGame({ result, side: 'B', checkpoint: 'quoridor-zero-v1', plies: 45, sims: 128 });
  }
  assert.throws(() => store.recordGame({ result: 'unfinished' }), /bad_result/);
  const saved = createStore({ dir }).leaderboard();
  assert.deepEqual(saved.totals, { games: 4, humanWins: 1, botWins: 2, draws: 1 });
  assert.equal(saved.players_count, 1);
  assert.deepEqual(saved.recent.map(g => g.result), ['forfeit', 'draw', 'loss', 'win']);
  assert.equal(saved.recent[0].checkpoint, 'quoridor-zero-v1');
  assert.equal(saved.recent[0].sims, 128);
  assert.equal(readFileSync(join(dir, 'games.jsonl'), 'utf8').trim().split('\n').length, 4);
});


test('a partial final line leaves earlier and later games readable', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'qz-interrupted-'));
  t.after(() => rmSync(dir, { force: true, recursive: true }));
  createStore({ dir }).recordGame({ result: 'win' });
  appendFileSync(join(dir, 'games.jsonl'), '{"result":');
  createStore({ dir }).recordGame({ result: 'draw' });
  assert.deepEqual(createStore({ dir }).leaderboard().recent.map(g => g.result), ['draw', 'win']);
});
