// Parity assertion for process-sharded milestone evaluation: 1 process vs N.
//
// The claim being tested is the one the sharding rests on -- games are
// independent, so distributing them across processes changes execution order and
// NOTHING else. It is tested three ways over the same seeds, weights, node budget
// and opening prefix:
//
//   1. per-game: identical [openingId, side, winner, resultKind, reason] for
//      every game, in canonical order. Not just the same totals -- the same games.
//   2. merged summary: identical wins/losses/draws/winRate/score/sideSplits/
//      openingPairs/failures AND an identical `paired-opening-cluster-normal-95-v1`
//      confidence interval, compared to full float precision.
//   3. timeline line: the vs* block an UNSHARDED milestone-eval.mjs writes is
//      identical to the one eval-multishard.mjs writes. This is what a dashboard
//      reads, and it exercises the coordinator's own merge and not just the data.
//
// Telemetry is deliberately excluded from (2): it carries wall-clock timings and
// per-decision millisecond arrays, which differ between any two runs of anything.
// The milestone summary does not expose it and nothing is scored from it.
//
// usage: node eval-shard-parity.mjs [--weights DIR] [--pairs P] [--shards N]
//                                   [--opponents a,b] [--node-budget B] [--sims S]
import { openingBook } from './paths.mjs';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const BOOK_PATH = openingBook;
const { summarizeEvaluation } = await import('../scripts/evaluation/normal-duel-strength.mjs');

const argv = process.argv.slice(2);
const arg = (name, fallback) => {
  const i = argv.indexOf(`--${name}`);
  return i === -1 ? fallback : argv[i + 1];
};

const CFG = {
  weights: arg('weights', join(HERE, 'run', 'weights', 'iter-000')),
  pairs: Number(arg('pairs', 4)),
  shards: Number(arg('shards', 4)),
  sims: Number(arg('sims', 8)),
  nodeBudget: Number(arg('node-budget', 200)),
  opponents: arg('opponents', 'depth1'),
  iteration: Number(arg('iteration', 7))
};

const work = mkdtempSync(join(tmpdir(), 'qz-shard-parity-'));
const say = (m) => process.stdout.write(`parity: ${m}\n`);
let failures = 0;
const check = (ok, what, detail = '') => {
  if (ok) { say(`OK    ${what}`); return true; }
  failures += 1;
  say(`FAIL  ${what}${detail ? `\n        ${detail}` : ''}`);
  return false;
};

const COMMON = [
  '--weights', CFG.weights,
  '--iteration', String(CFG.iteration),
  '--pairs', String(CFG.pairs),
  '--sims', String(CFG.sims),
  '--node-budget', String(CFG.nodeBudget),
  '--opponents', CFG.opponents
];

const run = (label, script, args) => {
  const started = Date.now();
  const proc = spawnSync(process.execPath, [join(HERE, script), ...args], {
    cwd: HERE, encoding: 'utf8', env: { ...process.env }, maxBuffer: 256 * 1024 * 1024
  });
  const seconds = ((Date.now() - started) / 1000).toFixed(1);
  if (proc.status !== 0) {
    process.stderr.write(`${proc.stdout ?? ''}\n${proc.stderr ?? ''}\n`);
    throw new Error(`${label} exited ${proc.status}`);
  }
  say(`${label}: ${seconds}s`);
  return { seconds: Number(seconds), stdout: proc.stdout };
};

// Canonical opening order: the merge and the comparison must both use it.
const book = JSON.parse(readFileSync(BOOK_PATH, 'utf8'));
const rank = new Map(book.openings.slice(0, CFG.pairs).map((o, i) => [o.id, i]));
const order = (games) => [...games].sort((l, r) => {
  const byOpening = rank.get(l.openingId) - rank.get(r.openingId);
  return byOpening !== 0 ? byOpening : (l.contenderSide === 'A' ? -1 : 1);
});

const descriptor = (spec) => ({
  id: spec.id, version: spec.version, createSession: () => { throw new Error('merge-only'); }
});

/** Score an ordered game list exactly as the coordinator does. */
const summarize = (games, block) => summarizeEvaluation(order(games), {
  contender: descriptor(block.contender),
  baseline: descriptor(block.baseline),
  minimumOpeningPairs: CFG.pairs
});

const gameKey = (g) => [g.openingId, g.contenderSide, g.winner, g.resultKind, g.reason].join('|');

// ---- run 1: one process, whole opening prefix -------------------------------
// `--shard-count 1` is the single-process run: one process plays every opening,
// with the same in-process concurrency, and additionally dumps its raw games so
// they can be compared game by game. Nothing about how it plays differs.
const onePartial = join(work, 'single.json');
const single = run(`1 process  x ${CFG.shards * 8} in flight`, 'milestone-eval.mjs',
  [...COMMON, '--shard-count', '1', '--shard-index', '0', '--shard-out', onePartial,
    '--concurrency', String(CFG.shards * 8)]);
const one = JSON.parse(readFileSync(onePartial, 'utf8'));

// ---- run 2: N processes -----------------------------------------------------
const partialDir = join(work, 'shards');
const multi = run(`${CFG.shards} processes x 8 in flight`, 'eval-multishard.mjs',
  [...COMMON, '--shards', String(CFG.shards), '--concurrency-total', String(CFG.shards * 8),
    '--partial-dir', partialDir, '--out', join(work, 'timeline-multi.jsonl'), '--keep-partials']);
const shardPartials = readdirSync(partialDir).sort()
  .map((f) => JSON.parse(readFileSync(join(partialDir, f), 'utf8')));
check(shardPartials.length === CFG.shards, `${CFG.shards} partials written`);

// ---- run 3: the untouched single-process path, writing a timeline line -------
const singleTimeline = join(work, 'timeline-single.jsonl');
run('1 process (unsharded, timeline)', 'milestone-eval.mjs',
  [...COMMON, '--concurrency', String(CFG.shards * 8), '--out', singleTimeline]);

const opponents = one.opponents;
for (const name of opponents) {
  const oneBlock = one.opponentResults[name];
  const shardBlocks = shardPartials.map((p) => p.opponentResults[name]);
  if (!oneBlock || shardBlocks.some((b) => !b)) { check(false, `${name}: both runs produced games`); continue; }

  const oneGames = order(oneBlock.games);
  const manyGames = order(shardBlocks.flatMap((b) => b.games));

  check(oneGames.length === CFG.pairs * 2 && manyGames.length === CFG.pairs * 2,
    `${name}: both runs played ${CFG.pairs * 2} games`,
    `1-process ${oneGames.length}, ${CFG.shards}-process ${manyGames.length}`);

  // (1) per-game identity, in canonical order.
  const mismatches = [];
  for (let i = 0; i < Math.max(oneGames.length, manyGames.length); i += 1) {
    const a = oneGames[i] ? gameKey(oneGames[i]) : '<missing>';
    const b = manyGames[i] ? gameKey(manyGames[i]) : '<missing>';
    if (a !== b) mismatches.push(`#${i}: 1-process ${a} != ${CFG.shards}-process ${b}`);
  }
  check(mismatches.length === 0, `${name}: identical per-game W/D/L for all ${oneGames.length} games`,
    mismatches.slice(0, 5).join('\n        '));

  // Each shard's games must be exactly the games the single run played for that
  // shard's openings -- i.e. the partition is by opening and not a re-play.
  for (const p of shardPartials) {
    const expected = oneGames.filter((g) => p.openingIds.includes(g.openingId)).map(gameKey);
    const got = order(p.opponentResults[name].games).map(gameKey);
    check(JSON.stringify(expected) === JSON.stringify(got),
      `${name}: shard ${p.shardIndex} reproduced its ${p.openingIds.length} openings exactly`);
  }

  // (2) merged summary, including the confidence interval, at full precision.
  const oneSummary = summarize(oneGames, oneBlock);
  const manySummary = summarize(manyGames, shardBlocks[0]);
  const scored = ({ games, wins, losses, draws, winRate, score, openingPairs, sideSplits, failures: f, confidenceIntervals }) =>
    ({ games, wins, losses, draws, winRate, score, openingPairs, sideSplits, failures: f, confidenceIntervals });
  const a = JSON.stringify(scored(oneSummary));
  const b = JSON.stringify(scored(manySummary));
  check(a === b, `${name}: identical merged summary incl. ${oneSummary.confidenceIntervals.method}`,
    a === b ? '' : `1-process ${a}\n        ${CFG.shards}-process ${b}`);
  say(`      ${name}: ${oneSummary.wins}-${oneSummary.draws}-${oneSummary.losses}, `
    + `score ${oneSummary.score}, CI [${oneSummary.confidenceIntervals.score.lower}, ${oneSummary.confidenceIntervals.score.upper}]`);
}

// (3) the timeline line a dashboard actually reads.
const lineOf = (path) => JSON.parse(readFileSync(path, 'utf8').trim().split('\n').pop());
const singleLine = lineOf(singleTimeline);
const multiLine = lineOf(join(work, 'timeline-multi.jsonl'));
const KEY = { random: 'vsRandom', depth1: 'vsDepth1', selfprev: 'vsSelfPrev', classical: 'vsClassical' };
for (const name of opponents) {
  // `seconds` is wall clock and is expected to differ -- that is the point of the
  // change. Everything scored must not.
  const strip = ({ seconds, ...rest }) => rest;
  const a = JSON.stringify(strip(singleLine[KEY[name]] ?? {}));
  const b = JSON.stringify(strip(multiLine[KEY[name]] ?? {}));
  check(a === b, `${name}: timeline ${KEY[name]} block identical (1 process vs ${CFG.shards})`,
    a === b ? '' : `1-process ${a}\n        ${CFG.shards}-process ${b}`);
}
for (const key of ['iteration', 'weightsSha256', 'sims', 'nodeBudget', 'depth1NodeBudget', 'pairs', 'inputPlanes', 'opponents']) {
  check(JSON.stringify(singleLine[key]) === JSON.stringify(multiLine[key]), `timeline ${key} identical`);
}

say('');
say(`1 process ${single.seconds}s  ->  ${CFG.shards} processes ${multi.seconds}s  `
  + `(${(single.seconds / Math.max(0.1, multi.seconds)).toFixed(2)}x)`);
rmSync(work, { recursive: true, force: true });
if (failures > 0) { say(`${failures} check(s) FAILED`); process.exit(1); }
say('all checks passed');
