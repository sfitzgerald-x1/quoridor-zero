// Multi-process milestone evaluation.
//
// WHY THIS EXISTS
//
// In-process game concurrency (`--concurrency`) fixed the network half of the
// evaluation: many games in flight means many positions per GPU batch. It did
// nothing for the opponent half, and could not, because `normalDuelSearchNodes`
// is a SYNCHRONOUS JS->WASM call. A synchronous call cannot yield, so on one JS
// thread every classical search runs to completion before the next one starts, no
// matter how many games are nominally in flight. At 50k nodes that is ~10s of CPU
// per game and an un-overlappable floor of ~30 x 10s = 300s per opponent. More
// cores on the worker cannot touch it; there is only one thread to put them on.
//
// So the games are sharded across PROCESSES. Each child runs milestone-eval.mjs
// with `--shard-index I --shard-count N`, plays the openings where
// `index % N === I` with its OWN WASM instance, keeps in-process concurrency for
// its own subset so its network requests still batch, and writes its raw games to
// a partial file. This coordinator merges the partials and appends the one
// timeline line.
//
// Self-play used the same fan-out pattern (spawn N children of an
// existing worker, one per core, collect their output) with ONE deliberate
// divergence, which is the whole of rule 4 below: multishard tolerates a dead
// shard because a self-play fleet legitimately contributes partial data. A
// milestone cannot. A score over half the games is not a worse measurement, it is
// a different measurement that looks exactly like a valid one, so any shard
// failure here fails the whole run and writes no timeline line.
//
// WHAT MAKES THE RESULT IDENTICAL TO THE SINGLE-PROCESS RESULT
//
//   1. Every game already owns its opening, its match seed and its own sessions,
//      and `matchSeed = f(evaluationSeed, opening.id, side)` is not a function of
//      queue position. Sharding therefore changes execution order and nothing
//      else -- the same property that made in-process concurrency safe.
//   2. Both games of a pair stay in one shard (the shard owns openings, not
//      games). The paired-cluster interval clusters by pairId and demands exactly
//      one contender game per side per cluster, so a pair split across processes
//      would be unmergeable.
//   3. The merge re-scores the union through the harness's own
//      `summarizeEvaluation`, in canonical opening order. Shard totals are never
//      added up and no statistic is re-derived here; the confidence interval comes
//      out of `pairedClusterConfidenceIntervals` over all N shards' games, which
//      is the same call on the same games the single-process run makes.
//
// The `fixed-node-budget-v1` in-process guard is NOT weakened by this. See
// `assertRegressionEnginesAreInProcess` (engine scripts/evaluation/
// normal-duel-strength.mjs:192): it rejects a match whose ENGINE ADAPTER is a
// subprocess proxy -- an engine that answers `getWorkerEngineIsolationProvenance`
// -- because then the node budget is policed across a process boundary the
// harness cannot time or trust. Here every child builds its engines exactly as the
// single-process run does, in-process, and runs COMPLETE matches; the guard runs
// inside each child and sees in-process adapters. The process boundary is between
// GAMES, which are independent by construction, not inside one.
import { openingBook } from './paths.mjs';
import { spawn } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync, rmSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const BOOK_PATH = openingBook;
const CHILD_SCRIPT = process.env.QZ_EVAL_CHILD_SCRIPT
  ? resolve(process.env.QZ_EVAL_CHILD_SCRIPT)
  : join(HERE, 'milestone-eval.mjs');

const { summarizeEvaluation } = await import('../scripts/evaluation/normal-duel-strength.mjs');

const argv = process.argv.slice(2);
const arg = (name, fallback) => {
  const i = argv.indexOf(`--${name}`);
  return i === -1 ? fallback : argv[i + 1];
};
const num = (name, fallback) => Number(arg(name, fallback));

const OPPONENT_KEY = Object.freeze({
  random: 'vsRandom', depth1: 'vsDepth1', selfprev: 'vsSelfPrev', classical: 'vsClassical'
});

const CFG = {
  shards: num('shards', Number(process.env.QZ_EVAL_SHARDS ?? 4)),
  pairs: num('pairs', 12),
  // TOTAL games in flight across all shards, not per shard. The GPU server is
  // shared with training and with other evaluations, so what has to be bounded is
  // the number of concurrent requests reaching it, which is a property of the
  // fleet and not of one process. Each shard gets floor(total/shards) (>=1), so
  // adding shards splits the same budget rather than multiplying it: 4 shards x 8
  // = the same 32 in flight that the single-process run used, and the same shape
  // of batch the server already sees from self-play.
  concurrencyTotal: num('concurrency-total', Number(process.env.QZ_EVAL_CONCURRENCY_TOTAL ?? 32)),
  out: arg('out', join(HERE, 'run', 'timeline.jsonl')),
  partialDir: arg('partial-dir', join(HERE, 'run', 'eval-shards')),
  keepPartials: argv.includes('--keep-partials')
};

if (!Number.isSafeInteger(CFG.shards) || CFG.shards < 1) {
  throw new Error(`--shards must be an integer >= 1, got ${CFG.shards}`);
}
if (!Number.isSafeInteger(CFG.concurrencyTotal) || CFG.concurrencyTotal < 1) {
  throw new Error(`--concurrency-total must be an integer >= 1, got ${CFG.concurrencyTotal}`);
}
const PER_SHARD_CONCURRENCY = Math.max(1, Math.floor(CFG.concurrencyTotal / CFG.shards));

const stamp = () => new Date().toISOString();
const say = (message) => process.stdout.write(`[${stamp().slice(11, 19)}] multishard: ${message}\n`);
const fail = (message) => { throw new Error(message); };

// Arguments that belong to this coordinator and must not reach a child, plus the
// three the coordinator sets itself.
const COORDINATOR_ONLY = new Set(['--shards', '--concurrency-total', '--partial-dir', '--out']);
const CHILD_OWNED = new Set(['--shard-index', '--shard-count', '--shard-out', '--concurrency']);
const passthrough = [];
for (let i = 0; i < argv.length; i += 1) {
  const token = argv[i];
  if (token === '--keep-partials') continue;
  if (COORDINATOR_ONLY.has(token) || CHILD_OWNED.has(token)) { i += 1; continue; }
  passthrough.push(token);
}

const book = JSON.parse(readFileSync(BOOK_PATH, 'utf8'));
const canonicalOpenings = book.openings.slice(0, Math.min(CFG.pairs, book.openings.length));
if (canonicalOpenings.length === 0) fail('empty opening book');
if (CFG.shards > canonicalOpenings.length) {
  fail(`--shards ${CFG.shards} exceeds ${canonicalOpenings.length} openings; every shard must own at least one`);
}
// Canonical rank of an opening. The merge orders by this, never by the order
// partials were read or shards finished.
const openingRank = new Map(canonicalOpenings.map((opening, index) => [opening.id, index]));

mkdirSync(CFG.partialDir, { recursive: true });

const t0 = Date.now();
say(`${CFG.shards} shards x ${PER_SHARD_CONCURRENCY} games in flight (total ${CFG.shards * PER_SHARD_CONCURRENCY}), `
  + `${canonicalOpenings.length} openings`);

const shards = await Promise.all(Array.from({ length: CFG.shards }, (_, shardIndex) => new Promise((resolve_) => {
  const shardOut = join(CFG.partialDir, `shard-${shardIndex}.json`);
  // A stale partial from an earlier run must not be readable as this run's
  // output if the child dies before writing.
  rmSync(shardOut, { force: true });
  const args = [
    CHILD_SCRIPT,
    ...passthrough,
    '--shard-index', String(shardIndex),
    '--shard-count', String(CFG.shards),
    '--shard-out', shardOut,
    '--concurrency', String(PER_SHARD_CONCURRENCY)
  ];
  const child = spawn(process.execPath, args, {
    cwd: HERE,
    stdio: ['ignore', 'pipe', 'pipe'],
    // Each child runs one WASM instance and one JS thread by design; a v8 pool
    // per child would oversubscribe the worker without adding search throughput.
    env: { ...process.env, UV_THREADPOOL_SIZE: '1', QZ_EVAL_GAME_CONCURRENCY: String(PER_SHARD_CONCURRENCY) }
  });
  let err = '';
  child.stdout.on('data', (d) => {
    for (const l of String(d).split('\n').filter(Boolean)) process.stdout.write(`  [s${shardIndex}] ${l}\n`);
  });
  child.stderr.on('data', (d) => { err += d; process.stderr.write(`  [s${shardIndex}!] ${d}`); });
  child.on('exit', (code) => resolve_({ shardIndex, code, shardOut, err: err.trim().slice(-2000) }));
})));

const dead = shards.filter((s) => s.code !== 0);
if (dead.length > 0) {
  // Loud, and with no timeline line: see the divergence from multishard.mjs at
  // the top. Half the games is not a milestone.
  fail(`${dead.length}/${CFG.shards} shard(s) failed: `
    + dead.map((s) => `shard ${s.shardIndex} exit=${s.code}`).join(', ')
    + `\nfirst stderr tail:\n${dead[0].err}`);
}

const partials = shards.map((s) => {
  let parsed;
  try {
    parsed = JSON.parse(readFileSync(s.shardOut, 'utf8'));
  } catch (error) {
    fail(`shard ${s.shardIndex} exited 0 but its partial ${s.shardOut} is missing or unreadable: ${error.message}`);
  }
  if (parsed.format !== 'qz-eval-shard-partial-v1') fail(`shard ${s.shardIndex}: unexpected partial format ${parsed.format}`);
  if (parsed.shardIndex !== s.shardIndex || parsed.shardCount !== CFG.shards) {
    fail(`shard ${s.shardIndex}: partial claims ${parsed.shardIndex}/${parsed.shardCount}`);
  }
  if (parsed.failedOpponents?.length) fail(`shard ${s.shardIndex}: opponents failed: ${parsed.failedOpponents.join(',')}`);
  return parsed;
});

// Every shard must have measured the SAME thing. A partial built from a different
// seed, weight file, budget or opponent set is not a partial of this milestone,
// and merging it would produce a summary describing no single experiment.
const head = partials[0];
for (const key of ['iteration', 'pairs', 'sims', 'considered', 'nodeBudget', 'depth1NodeBudget',
  'evalSeed', 'agentSeed', 'weightsSha256', 'inputPlanes']) {
  for (const p of partials) {
    if (JSON.stringify(p[key]) !== JSON.stringify(head[key])) {
      fail(`shard ${p.shardIndex} disagrees on ${key}: ${JSON.stringify(p[key])} vs ${JSON.stringify(head[key])}`);
    }
  }
}
if (head.pairs !== CFG.pairs) fail(`shards ran --pairs ${head.pairs}, coordinator expected ${CFG.pairs}`);
for (const p of partials) {
  if (p.opponents.join(',') !== head.opponents.join(',')) {
    fail(`shard ${p.shardIndex} played opponents [${p.opponents}] not [${head.opponents}]`);
  }
}
const SELECTED = head.opponents;

// The shards' opening sets must PARTITION the canonical prefix: no gap (a score
// over fewer games) and no overlap (an opening counted twice, which would also
// break the paired-cluster requirement of exactly two games per pairId).
const seenOpenings = new Map();
for (const p of partials) {
  for (const id of p.openingIds) {
    if (!openingRank.has(id)) fail(`shard ${p.shardIndex} played opening ${id}, which is not in the first ${CFG.pairs} of the book`);
    if (seenOpenings.has(id)) fail(`opening ${id} was played by both shard ${seenOpenings.get(id)} and shard ${p.shardIndex}`);
    seenOpenings.set(id, p.shardIndex);
  }
}
const missing = canonicalOpenings.filter((o) => !seenOpenings.has(o.id)).map((o) => o.id);
if (missing.length > 0) fail(`${missing.length} opening(s) were played by no shard: ${missing.slice(0, 5).join(',')}`);

/**
 * Merge one opponent's games across shards and score them through the harness.
 *
 * Ordering is canonical opening rank, then contender-as-A before contender-as-B --
 * exactly the order `evaluateCheckpoint` builds its job list in, so the array
 * handed to `summarizeEvaluation` is the array the single-process run hands it.
 */
const mergeOpponent = (name) => {
  const contributions = partials.map((p) => ({ shardIndex: p.shardIndex, block: p.opponentResults[name] }));
  const absent = contributions.filter((c) => !c.block);
  if (absent.length > 0) {
    fail(`opponent ${name}: shard(s) ${absent.map((c) => c.shardIndex).join(',')} contributed no games`);
  }
  // All shards must have played the same two engines, or "wins" are counted
  // against inconsistent ids.
  for (const c of contributions) {
    if (c.block.contender.id !== contributions[0].block.contender.id
      || c.block.baseline.id !== contributions[0].block.baseline.id) {
      fail(`opponent ${name}: shard ${c.shardIndex} played ${c.block.contender.id} vs ${c.block.baseline.id}, `
        + `shard ${contributions[0].shardIndex} played ${contributions[0].block.contender.id} vs ${contributions[0].block.baseline.id}`);
    }
  }
  const games = contributions.flatMap((c) => c.block.games);
  const expected = canonicalOpenings.length * 2;
  if (games.length !== expected) fail(`opponent ${name}: merged ${games.length} games, expected ${expected}`);
  games.sort((left, right) => {
    const byOpening = openingRank.get(left.openingId) - openingRank.get(right.openingId);
    return byOpening !== 0 ? byOpening : (left.contenderSide === 'A' ? -1 : 1);
  });

  // `summarizeEvaluation` reads only `id` and `version` off the descriptors (it
  // never opens a session), but it asserts the full descriptor shape. These carry
  // the ids the shards actually played under; a `createSession` that throws makes
  // it impossible for this stub to be mistaken for a playable engine.
  const descriptor = (spec) => ({
    id: spec.id,
    version: spec.version,
    createSession: () => { throw new Error('merge-only descriptor: this engine is not playable'); }
  });
  const contender = descriptor(contributions[0].block.contender);
  const baseline = descriptor(contributions[0].block.baseline);
  const summary = summarizeEvaluation(games, {
    contender, baseline, minimumOpeningPairs: canonicalOpenings.length
  });
  const opponentFailures = games.filter((game) =>
    game.resultKind === 'forfeit' && game.engines[game.failedPlayer] !== contender.id).length;

  // Same expressions as milestone-eval.mjs's `tally`, on the same harness summary.
  const score = (summary.wins + summary.draws / 2) / Math.max(1, summary.games);
  return {
    row: {
      games: summary.games,
      wins: summary.wins,
      losses: summary.losses,
      draws: summary.draws,
      score: Number(score.toFixed(4)),
      asA: { w: summary.sideSplits.A.wins, l: summary.sideSplits.A.losses, d: summary.sideSplits.A.draws },
      asB: { w: summary.sideSplits.B.wins, l: summary.sideSplits.B.losses, d: summary.sideSplits.B.draws },
      opponentFailures,
      seconds: Number(Math.max(...partials.map((p) => p.shardTotals[name]?.seconds ?? 0)).toFixed(1))
    },
    summary,
    games
  };
};

const results = {};
const merged = {};
for (const name of SELECTED) {
  const skipped = partials.every((p) => p.shardTotals[name]?.skipped);
  if (skipped) {
    results[OPPONENT_KEY[name]] = { skipped: head.shardTotals[name].skipped };
    continue;
  }
  const m = mergeOpponent(name);
  merged[name] = m;
  results[OPPONENT_KEY[name]] = m.row;
  say(`vs ${name}: ${(m.row.score * 100).toFixed(1)}% (${m.row.wins}-${m.row.draws}-${m.row.losses}) `
    + `over ${m.row.games} games, ${m.summary.openingPairs} pairs, `
    + `score CI [${m.summary.confidenceIntervals.score.lower?.toFixed(4)}, ${m.summary.confidenceIntervals.score.upper?.toFixed(4)}]`);
}

const INFERENCE_URL = process.env.QZ_INFERENCE_URL || '';
const INFERENCE_URL_BASELINE = process.env.QZ_INFERENCE_URL_BASELINE || '';
const REQUIRE_VERSION = process.env.QZ_REQUIRE_MODEL_VERSION || '';
const REQUIRE_VERSION_BASELINE = process.env.QZ_REQUIRE_MODEL_VERSION_BASELINE || '';

const line = {
  ts: stamp(),
  iteration: head.iteration,
  weightsSha256: head.weightsSha256,
  sims: head.sims,
  nodeBudget: head.nodeBudget,
  depth1NodeBudget: head.depth1NodeBudget,
  pairs: head.pairs,
  // Scheduling only, and now two numbers instead of one: games in flight PER
  // SHARD, and how many shards. Their product is what the GPU server sees.
  gameConcurrency: PER_SHARD_CONCURRENCY,
  shards: CFG.shards,
  gameConcurrencyTotal: CFG.shards * PER_SHARD_CONCURRENCY,
  inputPlanes: head.inputPlanes,
  backend: {
    candidate: INFERENCE_URL ? `gpu:${REQUIRE_VERSION || INFERENCE_URL}` : 'scalar',
    selfprevBaseline: SELECTED.includes('selfprev')
      ? (INFERENCE_URL_BASELINE ? `gpu:${REQUIRE_VERSION_BASELINE || INFERENCE_URL_BASELINE}` : 'scalar')
      : null
  },
  opponents: SELECTED,
  ...results,
  wallSeconds: Number(((Date.now() - t0) / 1000).toFixed(1))
};

mkdirSync(dirname(CFG.out), { recursive: true });
writeFileSync(CFG.out, `${JSON.stringify(line)}\n`, { flag: 'a' });
say(`appended to ${CFG.out} (${line.wallSeconds}s wall, slowest shard ${Math.max(...partials.map((p) => p.wallSeconds))}s)`);

// A stable fingerprint of the scored games, printed so a 1-process and an
// N-process run can be compared without diffing two timeline lines by eye.
for (const name of Object.keys(merged)) {
  const digest = createHash('sha256').update(JSON.stringify(merged[name].games.map((g) =>
    [g.openingId, g.contenderSide, g.winner, g.resultKind, g.reason]))).digest('hex').slice(0, 16);
  say(`vs ${name}: per-game digest ${digest}`);
}

if (!CFG.keepPartials) for (const s of shards) rmSync(s.shardOut, { force: true });
