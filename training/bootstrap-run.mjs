// Fan the supervised bootstrap out across cores. Each worker owns a disjoint
// seed range and a disjoint slice of the 200-opening corpus, so the whole run is
// reproducible from (seed, games, workers, epsilon, nodeBudget).
import { trainingDir } from './paths.mjs';
import { fileURLToPath } from 'node:url';
import { execFile } from 'node:child_process';
import { cpus } from 'node:os';
import { mkdirSync } from 'node:fs';
import { promisify } from 'node:util';

const run = promisify(execFile);
const arg = (name, fallback) => {
  const i = process.argv.indexOf(`--${name}`);
  return i === -1 ? fallback : process.argv[i + 1];
};

const outDir = arg('out', `${trainingDir}/data/bootstrap`);
const totalGames = Number(arg('games', 512));
const workers = Number(arg('workers', Math.max(1, cpus().length - 2)));
const nodeBudget = Number(arg('node-budget', 50000));
const epsilon = Number(arg('epsilon', 0.15));
const plyCap = Number(arg('ply-cap', 200));
const seedBase = Number(arg('seed', 1));

mkdirSync(outDir, { recursive: true });
const per = Math.ceil(totalGames / workers);
console.log(`bootstrap: ${totalGames} games over ${workers} workers (${per} each), nodeBudget=${nodeBudget} epsilon=${epsilon} seed=${seedBase}`);

const started = Date.now();
const jobs = [];
for (let w = 0; w < workers; w += 1) {
  const games = Math.min(per, totalGames - w * per);
  if (games <= 0) break;
  jobs.push(run('node', [
    fileURLToPath(new URL('./bootstrap-worker.mjs', import.meta.url)),
    `${outDir}/shard-${String(w).padStart(3, '0')}.jsonl`,
    String(seedBase + w * per),
    String(games),
    String(w * per),
    String(nodeBudget), String(epsilon), String(plyCap)
  ], { maxBuffer: 1 << 26 }));
}

const results = await Promise.allSettled(jobs);
const ok = results.filter((r) => r.status === 'fulfilled').map((r) => JSON.parse(r.value.stdout));
const failed = results.filter((r) => r.status === 'rejected');
const sum = (key) => ok.reduce((a, r) => a + r[key], 0);
const merge = (key) => ok.reduce((a, r) => {
  for (const [k, v] of Object.entries(r[key])) a[k] = (a[k] ?? 0) + v;
  return a;
}, {});

const positions = sum('positions');
const games = sum('games');
const plies = sum('plyTotal');
const outcomes = merge('outcomes');
const reasons = merge('reasons');
const zCounts = merge('zCounts');
const secs = (Date.now() - started) / 1000;
const pct = (n) => `${((100 * n) / Math.max(1, positions)).toFixed(1)}%`;
const zeros = zCounts['0'] ?? 0;

console.log(`\ndone in ${secs.toFixed(1)}s  (release: ${ok[0]?.releaseDir ?? 'n/a'})`);
console.log(`  games      : ${games}${failed.length ? `  (${failed.length} WORKERS FAILED)` : ''}`);
console.log(`  positions  : ${positions.toLocaleString()}`);
console.log(`  mean plies : ${(plies / Math.max(1, games)).toFixed(1)}`);
console.log(`  outcomes   : ${JSON.stringify(outcomes)}  ${JSON.stringify(reasons)}`);
console.log(`  draw rate  : ${((100 * (outcomes.draw ?? 0)) / Math.max(1, games)).toFixed(1)}% of games`);
console.log(`  z dist     : -1 ${zCounts['-1'] ?? 0} (${pct(zCounts['-1'] ?? 0)})  0 ${zeros} (${pct(zeros)})  +1 ${zCounts['1'] ?? 0} (${pct(zCounts['1'] ?? 0)})`);
console.log(`  eps plies  : ${sum('randomPlies').toLocaleString()} of ${sum('searchedPlies').toLocaleString()} played`);
console.log(`  throughput : ${(games / secs).toFixed(2)} games/s  -> ${Math.round((games / secs) * 3600).toLocaleString()} games/hour`);

// The z distribution is the whole point of the bootstrap. Say so plainly if it
// failed rather than reporting a successful-looking run.
if (positions > 0 && zeros / positions > 0.7) {
  console.log(`\nBOOTSTRAP FAILED: ${pct(zeros)} of positions are z=0. This is the same`);
  console.log('degenerate draw regime as untrained Gumbel self-play; there is no usable value signal.');
  process.exitCode = 2;
}
if (failed.length) {
  console.log(`\nFIRST FAILURE:\n${String(failed[0].reason?.stderr ?? failed[0].reason).slice(0, 800)}`);
  process.exitCode = 1;
}
