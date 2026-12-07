// Fan self-play out across cores. Each worker owns a disjoint seed range, so the
// whole run is reproducible from (seedBase, games, workers).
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

const weightsDir = arg('weights', trainingDir);
const outDir = arg('out', `${trainingDir}/data/iter0`);
const totalGames = Number(arg('games', 512));
const workers = Number(arg('workers', Math.max(1, cpus().length - 2)));
const sims = Number(arg('sims', 16));
const considered = Number(arg('considered', 8));
const seedBase = Number(arg('seed', 1));

mkdirSync(outDir, { recursive: true });
const per = Math.ceil(totalGames / workers);
console.log(`self-play: ${totalGames} games over ${workers} workers (${per} each), sims=${sims} considered=${considered}`);

const started = Date.now();
const jobs = [];
for (let w = 0; w < workers; w += 1) {
  const games = Math.min(per, totalGames - w * per);
  if (games <= 0) break;
  jobs.push(run('node', [
    fileURLToPath(new URL('./selfplay-worker.mjs', import.meta.url)),
    weightsDir,
    `${outDir}/shard-${String(w).padStart(3, '0')}.jsonl`,
    String(seedBase + w * per),
    String(games), String(sims), String(considered)
  ], { maxBuffer: 1 << 24 }));
}

const results = await Promise.allSettled(jobs);
const ok = results.filter((r) => r.status === 'fulfilled').map((r) => JSON.parse(r.value.stdout));
const failed = results.filter((r) => r.status === 'rejected');
const positions = ok.reduce((a, r) => a + r.positions, 0);
const games = ok.reduce((a, r) => a + r.games, 0);
const plies = ok.reduce((a, r) => a + r.plyTotal, 0);
const outcomes = ok.reduce((a, r) => {
  for (const [k, v] of Object.entries(r.outcomes)) a[k] = (a[k] ?? 0) + v;
  return a;
}, {});
const secs = (Date.now() - started) / 1000;

console.log(`\ndone in ${secs.toFixed(1)}s`);
console.log(`  games      : ${games}${failed.length ? `  (${failed.length} WORKERS FAILED)` : ''}`);
console.log(`  positions  : ${positions.toLocaleString()}`);
console.log(`  mean plies : ${(plies / Math.max(1, games)).toFixed(1)}`);
console.log(`  outcomes   : ${JSON.stringify(outcomes)}`);
console.log(`  throughput : ${(games / secs).toFixed(1)} games/s  -> ${Math.round(games / secs * 3600).toLocaleString()} games/hour`);
if (failed.length) {
  console.log(`\nFIRST FAILURE:\n${String(failed[0].reason?.stderr ?? failed[0].reason).slice(0, 600)}`);
  process.exitCode = 1;
}
