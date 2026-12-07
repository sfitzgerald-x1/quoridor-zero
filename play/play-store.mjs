import { appendFileSync, mkdirSync, readFileSync } from 'node:fs';
import path from 'node:path';

export const localPlayer = Object.freeze({ id: 'local', name: 'Local player' });
const results = new Set(['win', 'loss', 'draw', 'forfeit']);

export function createStore({ dir }) {
  const gamesPath = path.join(dir, 'games.jsonl');
  const games = [];
  let pendingNewline = false;
  try {
    const previous = readFileSync(gamesPath, 'utf8');
    pendingNewline = previous.length > 0 && !previous.endsWith('\n');
    for (const line of previous.split('\n')) {
      if (!line.trim()) continue;
      try {
        games.push(JSON.parse(line));
      } catch (error) {
        // An interrupted append can leave a partial record. Keep all readable games.
        console.warn(`Skipping an unreadable game record: ${error.name}`);
      }
    }
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }

  function recordGame(g) {
    if (!results.has(g.result)) throw Object.assign(new Error('bad_result'), { code: 400 });
    const row = {
      ts: new Date().toISOString(), userId: localPlayer.id, name: localPlayer.name,
      result: g.result, side: g.side === 'B' ? 'B' : 'A',
      plies: Number.isSafeInteger(g.plies) && g.plies >= 0 ? g.plies : null,
      checkpoint: String(g.checkpoint || '').slice(0, 80) || null,
      sims: Number.isSafeInteger(g.sims) ? g.sims : null
    };
    mkdirSync(dir, { recursive: true });
    appendFileSync(gamesPath, (pendingNewline ? '\n' : '') + JSON.stringify(row) + '\n');
    pendingNewline = false;
    games.push(row);
    return row;
  }

  function leaderboard(recentLimit = 10) {
    const per = new Map();
    for (const g of games) {
      const e = per.get(g.userId)
        || { userId: g.userId, name: g.name,
             w: 0, l: 0, d: 0, games: 0, last: null };
      // A forfeit is a loss. Counting it separately would let a player farm a
      // clean-looking record by resigning everything they were losing.
      if (g.result === 'win') e.w += 1;
      else if (g.result === 'draw') e.d += 1;
      else e.l += 1;
      e.games += 1;
      e.name = g.name;               // last name used wins, so renames follow through
      e.last = g.ts;
      per.set(g.userId, e);
    }
    const players = [...per.values()].sort((a, b) =>
      b.w - a.w || a.l - b.l || b.games - a.games || String(a.name).localeCompare(b.name));
    const totals = games.reduce((t, g) => {
      if (g.result === 'win') t.humanWins += 1;
      else if (g.result === 'draw') t.draws += 1;
      else t.botWins += 1;
      return t;
    }, { humanWins: 0, botWins: 0, draws: 0, games: games.length });
    return {
      recent: games.slice(-recentLimit).reverse(),
      players, totals,
      players_count: per.size
    };
  }

  return { recordGame, leaderboard };
}
