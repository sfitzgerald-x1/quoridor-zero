#!/usr/bin/env node
// Unattended AlphaZero-style training orchestrator for Quoridor Zero.
//
// One iteration = generate -> collapse guard -> train on a replay buffer ->
// export -> gate the candidate against the incumbent -> (periodically) measure
// the incumbent against the classical engine -> prune -> checkpoint state.
//
// Everything heavy is reused, not reinvented:
//   bootstrap-worker.mjs      classical-engine distillation shards
//   selfplay-puct-worker.mjs  self-play shards driven by puctSearch (real tree)
//   eval-worker.mjs           paired-opening matches (net-vs-net, net-vs-engine)
//   train.py / export_weights.py
//
// Design notes that matter for an overnight run:
//  * Untrained self-play collapsed to 94% draws once already. Iteration 0 is
//    therefore pure classical bootstrap, later iterations always mix bootstrap
//    in, and the z=0 fraction is checked after every generation: if it crosses
//    the threshold the bootstrap fraction is raised for the next iteration
//    instead of training on signal-free data.
//  * Every stage is wrapped: a dead shard, a training crash or an eval error is
//    logged and the loop continues. `--max-consecutive-failures` in a row stops
//    the run loudly.
//  * All randomness is seeded from the iteration number. No Math.random here or
//    in any worker; game generation uses the engine's createLcg32 streams.
import { execFile } from 'node:child_process';
import { createReadStream, existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync, appendFileSync, readdirSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { cpus } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);
const HERE = dirname(fileURLToPath(import.meta.url));

/* ------------------------------------------------------------------ *
 * CLI
 * ------------------------------------------------------------------ */
const argv = process.argv.slice(2);
const arg = (name, fallback) => {
  const i = argv.indexOf(`--${name}`);
  return i === -1 ? fallback : argv[i + 1];
};
const flag = (name) => argv.includes(`--${name}`);
const num = (name, fallback) => Number(arg(name, fallback));

const CFG = {
  iterations: arg('iterations', 'inf') === 'inf' ? Infinity : num('iterations', Infinity),
  gamesPerIter: num('games-per-iter', 1500),
  workers: num('workers', Math.max(1, Math.min(28, cpus().length - 4))),
  sims: num('sims', 32),
  considered: num('considered', 8),
  cPuct: arg('c-puct', '') === '' ? '' : num('c-puct', 1.25),
  steps: num('steps', 3000),
  batchSize: num('batch-size', 256),
  lr: num('lr', 2e-3),
  device: arg('device', 'cpu'),
  plyCap: num('ply-cap', 200),
  bootstrapFraction: num('bootstrap-fraction', 0.25),
  bootstrapNodes: num('bootstrap-nodes', 50000),
  bootstrapEpsilon: num('bootstrap-epsilon', 0.15),
  zeroThreshold: num('zero-threshold', 0.60),
  bufferIters: num('buffer-iters', 5),
  bufferMaxPositions: num('buffer-max-positions', 150000),
  evalPairs: num('eval-pairs', 6),
  evalSims: num('eval-sims', 32),
  gateEvery: num('gate-every', 5),
  gatePairs: num('gate-pairs', 6),
  gateNodes: num('gate-nodes', 50000),
  milestoneEvery: num('milestone-every', 5),
  maxFailures: num('max-consecutive-failures', 3),
  runDir: arg('run-dir', join(HERE, 'run')),
  python: arg('python', 'python3'),
  keepShards: flag('keep-shards'),
  fresh: flag('fresh')
};

const DATA_DIR = join(CFG.runDir, 'data');
const WEIGHTS_DIR = join(CFG.runDir, 'weights');
const STATE_PATH = join(CFG.runDir, 'state.json');
const RUNLOG_PATH = join(CFG.runDir, 'runlog.jsonl');
const BUFFER_PATH = join(CFG.runDir, 'buffer.jsonl');

/* ------------------------------------------------------------------ *
 * small helpers
 * ------------------------------------------------------------------ */
const stamp = () => new Date().toISOString();
const say = (msg) => process.stdout.write(`[${stamp().slice(11, 19)}] ${msg}\n`);
const pct = (x) => `${(100 * x).toFixed(1)}%`;
const pad = (n) => String(n).padStart(3, '0');

// Atomic JSON write: a kill between truncate and write must never leave an
// unreadable state file behind.
const writeJsonAtomic = (path, value) => {
  const tmp = `${path}.tmp`;
  writeFileSync(tmp, `${JSON.stringify(value, null, 2)}\n`);
  renameSync(tmp, path);
};

const readJsonSafe = (path) => {
  try { return JSON.parse(readFileSync(path, 'utf8')); } catch { return null; }
};

/** Run N worker processes in parallel; each prints one JSON object on stdout. */
const fanout = async (script, jobs, maxBuffer = 1 << 26) => {
  const path = join(HERE, script);
  const settled = await Promise.allSettled(
    jobs.map((args) => execFileAsync('node', [path, ...args.map(String)], { maxBuffer }))
  );
  const ok = [];
  const failures = [];
  for (const result of settled) {
    if (result.status === 'fulfilled') {
      try { ok.push(JSON.parse(result.value.stdout)); } catch (error) { failures.push(String(error)); }
    } else {
      failures.push(String(result.reason?.stderr || result.reason?.message || result.reason).slice(0, 400));
    }
  }
  return { ok, failures };
};

const mergeCounts = (rows, key) => rows.reduce((acc, row) => {
  for (const [k, v] of Object.entries(row[key] ?? {})) acc[k] = (acc[k] ?? 0) + v;
  return acc;
}, {});
const sumOf = (rows, key) => rows.reduce((acc, row) => acc + (row[key] ?? 0), 0);

/* ------------------------------------------------------------------ *
 * state
 * ------------------------------------------------------------------ */
mkdirSync(DATA_DIR, { recursive: true });
mkdirSync(WEIGHTS_DIR, { recursive: true });

const freshState = () => ({
  iteration: 0,
  bestWeightsDir: null,
  bestIteration: null,
  bootstrapFraction: CFG.bootstrapFraction,
  consecutiveFailures: 0,
  // Replay buffer contents: one entry per completed generation.
  buffer: [],
  lastGateScore: null,
  startedAt: stamp()
});

let state = CFG.fresh ? freshState() : (readJsonSafe(STATE_PATH) ?? freshState());
if (CFG.fresh && existsSync(STATE_PATH)) say('--fresh: ignoring existing state.json');
const saveState = () => writeJsonAtomic(STATE_PATH, state);
saveState();

if (state.iteration > 0) {
  say(`resumed at iteration ${state.iteration}; best=${state.bestWeightsDir ?? 'none'}; buffer=${state.buffer.length} shard sets`);
} else {
  say(`starting fresh run in ${CFG.runDir}`);
}
say(`config: games/iter=${CFG.gamesPerIter} workers=${CFG.workers} sims=${CFG.sims} steps=${CFG.steps} bufferIters=${CFG.bufferIters}`);

/* ------------------------------------------------------------------ *
 * stages
 * ------------------------------------------------------------------ */

/** Deterministic seed base for an iteration; distinct per stage. */
const seedFor = (iter, stage) => (1_000_003 + iter * 100_003 + stage * 7_919) >>> 0;

const splitJobs = (total, workers) => {
  const per = Math.ceil(total / workers);
  const out = [];
  for (let w = 0; w < workers; w += 1) {
    const games = Math.min(per, total - w * per);
    if (games <= 0) break;
    out.push({ index: w, offset: w * per, games });
  }
  return out;
};

async function generate(iter, iterDir) {
  mkdirSync(iterDir, { recursive: true });
  const total = CFG.gamesPerIter;
  const useSelfPlay = iter > 0 && state.bestWeightsDir !== null;
  const bootFraction = useSelfPlay ? Math.min(1, Math.max(0, state.bootstrapFraction)) : 1;
  const bootGames = Math.round(total * bootFraction);
  const selfGames = total - bootGames;

  say(`iter ${iter}: generating ${total} games (bootstrap ${bootGames}, self-play/puct ${selfGames})`);

  const rows = [];
  const failures = [];

  if (bootGames > 0) {
    const seed = seedFor(iter, 1);
    const jobs = splitJobs(bootGames, CFG.workers).map((j) => ([
      join(iterDir, `boot-${pad(j.index)}.jsonl`),
      seed + j.offset,
      j.games,
      // Walk the opening book forward across iterations so successive
      // bootstrap batches are not the same 200 games over and over.
      iter * total + j.offset,
      CFG.bootstrapNodes,
      CFG.bootstrapEpsilon,
      CFG.plyCap
    ]));
    const res = await fanout('bootstrap-worker.mjs', jobs);
    rows.push(...res.ok);
    failures.push(...res.failures);
  }

  if (selfGames > 0) {
    const seed = seedFor(iter, 2);
    const jobs = splitJobs(selfGames, CFG.workers).map((j) => ([
      state.bestWeightsDir,
      join(iterDir, `self-${pad(j.index)}.jsonl`),
      seed + j.offset,
      j.games,
      CFG.sims,
      CFG.considered,
      CFG.plyCap,
      CFG.cPuct
    ]));
    const res = await fanout('selfplay-puct-worker.mjs', jobs);
    rows.push(...res.ok);
    failures.push(...res.failures);
  }

  const positions = sumOf(rows, 'positions');
  if (positions === 0) throw new Error(`generation produced no positions (${failures.length} worker failures: ${failures[0] ?? 'none'})`);
  if (failures.length) say(`  WARNING: ${failures.length} generation worker(s) failed; continuing with ${rows.length} good shards. First: ${failures[0]}`);

  const outcomes = mergeCounts(rows, 'outcomes');
  const zCounts = mergeCounts(rows, 'zCounts');
  const games = sumOf(rows, 'games');
  const shards = rows.map((r) => r.outPath);
  const drawRate = (outcomes.draw ?? 0) / Math.max(1, games);
  const zeroFraction = (zCounts['0'] ?? 0) / Math.max(1, positions);

  return {
    games, positions, shards, outcomes, zCounts, drawRate, zeroFraction,
    bootGames, selfGames, workerFailures: failures.length
  };
}

/**
 * The failure mode that already happened: self-play collapses to draws, z is
 * ~all zeros, and the value head learns nothing. Say so loudly and lean harder
 * on the classical engine next iteration.
 */
function collapseGuard(iter, gen) {
  const before = state.bootstrapFraction;
  let collapsed = false;
  if (gen.zeroFraction > CFG.zeroThreshold) {
    collapsed = true;
    state.bootstrapFraction = Math.min(1, Number((before + 0.25).toFixed(3)));
    say('');
    say(`  !!!! DRAW COLLAPSE WARNING (iteration ${iter}) !!!!`);
    say(`  z=0 is ${pct(gen.zeroFraction)} of positions (threshold ${pct(CFG.zeroThreshold)}), draw rate ${pct(gen.drawRate)}.`);
    say('  There is little or no value signal in this batch. Raising the bootstrap');
    say(`  fraction ${before} -> ${state.bootstrapFraction} for the next iteration.`);
    say('');
  } else if (state.bootstrapFraction > CFG.bootstrapFraction) {
    // Healthy again: walk back toward the configured mix rather than snapping.
    state.bootstrapFraction = Math.max(CFG.bootstrapFraction, Number((before - 0.05).toFixed(3)));
    say(`  z=0 healthy at ${pct(gen.zeroFraction)}; relaxing bootstrap fraction ${before} -> ${state.bootstrapFraction}`);
  }
  return { collapsed, bootstrapFractionBefore: before, bootstrapFractionAfter: state.bootstrapFraction };
}

/**
 * Concatenate the replay-buffer shards into the single file train.py consumes.
 * Deterministic stride subsample keeps the buffer (and therefore trainer RSS)
 * bounded no matter how long the run goes.
 */
async function buildBuffer() {
  const entries = state.buffer.slice(-CFG.bufferIters);
  const shards = entries.flatMap((e) => e.shards).filter((p) => existsSync(p));
  const totalPositions = entries.reduce((a, e) => a + e.positions, 0);
  const stride = Math.max(1, Math.ceil(totalPositions / CFG.bufferMaxPositions));

  const tmp = `${BUFFER_PATH}.tmp`;
  writeFileSync(tmp, '');
  let kept = 0;
  let seen = 0;
  let chunk = [];
  for (const shard of shards) {
    const reader = createInterface({ input: createReadStream(shard), crlfDelay: Infinity });
    for await (const line of reader) {
      if (line.length === 0) continue;
      if (seen % stride === 0) { chunk.push(line); kept += 1; }
      seen += 1;
      if (chunk.length >= 4096) { appendFileSync(tmp, `${chunk.join('\n')}\n`); chunk = []; }
    }
  }
  if (chunk.length) appendFileSync(tmp, `${chunk.join('\n')}\n`);
  renameSync(tmp, BUFFER_PATH);
  say(`  buffer: ${kept.toLocaleString()} positions from ${shards.length} shards over ${entries.length} iteration(s) (stride ${stride})`);
  return { bufferPositions: kept, bufferShards: shards.length, bufferIters: entries.length, stride };
}

async function train(iter, ckptPath) {
  const { stdout } = await execFileAsync(CFG.python, [
    join(HERE, 'train.py'),
    '--data', BUFFER_PATH,
    // Architecture supported by the local scalar JS evaluator.
    '--channels', '64', '--blocks', '6',
    '--steps', String(CFG.steps),
    '--batch-size', String(CFG.batchSize),
    '--lr', String(CFG.lr),
    '--device', CFG.device,
    '--seed', String(iter),
    '--checkpoint', ckptPath
  ], { maxBuffer: 1 << 24 });

  const steps = [...stdout.matchAll(/step\s+(\d+)\s+policy\s+([\d.]+)\s+value\s+([\d.]+)/g)]
    .map((m) => ({ step: Number(m[1]), policy: Number(m[2]), value: Number(m[3]) }));
  if (steps.length === 0) throw new Error(`train.py produced no step lines:\n${stdout.slice(-600)}`);
  if (!existsSync(ckptPath)) throw new Error('train.py did not write the checkpoint');
  return { first: steps[0], last: steps[steps.length - 1], stepLines: steps.length };
}

async function exportWeights(ckptPath, outDir) {
  mkdirSync(outDir, { recursive: true });
  await execFileAsync(CFG.python, [
    join(HERE, 'export_weights.py'),
    '--checkpoint', ckptPath,
    '--out', join(outDir, 'weights.bin')
  ], { maxBuffer: 1 << 22 });
  for (const f of ['weights.bin', 'weights.manifest.json']) {
    if (!existsSync(join(outDir, f))) throw new Error(`export_weights.py did not write ${f}`);
  }
  return outDir;
}

/** Paired-opening match, fanned out over workers. Returns A's score in [0,1]. */
async function match(a, b, pairs, seed, openingOffset) {
  const indices = Array.from({ length: pairs }, (_, i) => openingOffset + i);
  const perWorker = Math.max(1, Math.ceil(pairs / CFG.workers));
  const jobs = [];
  for (let i = 0; i < indices.length; i += perWorker) {
    jobs.push([JSON.stringify({
      a, b, openings: indices.slice(i, i + perWorker), seed, plyCap: CFG.plyCap
    })]);
  }
  const { ok, failures } = await fanout('eval-worker.mjs', jobs, 1 << 22);
  if (ok.length === 0) throw new Error(`all match workers failed: ${failures[0] ?? 'unknown'}`);
  const games = sumOf(ok, 'games');
  const aPoints = sumOf(ok, 'aPoints');
  return {
    games,
    aPoints,
    score: aPoints / Math.max(1, games),
    wins: sumOf(ok, 'wins'),
    draws: sumOf(ok, 'draws'),
    losses: sumOf(ok, 'losses'),
    workerFailures: failures.length
  };
}

const netAgent = (dir, sims) => ({
  kind: 'net', dir, sims, considered: CFG.considered,
  cPuct: CFG.cPuct === '' ? undefined : CFG.cPuct
});

/* ------------------------------------------------------------------ *
 * the loop
 * ------------------------------------------------------------------ */
let stopping = false;
for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => {
    if (stopping) process.exit(130);
    stopping = true;
    say(`${signal} received: finishing the current stage, then exiting. State is checkpointed on disk; rerun without --fresh to resume.`);
  });
}

const started = state.iteration;
while (state.iteration - started < CFG.iterations && !stopping) {
  const iter = state.iteration;
  const t0 = Date.now();
  const iterDir = join(DATA_DIR, `iter-${pad(iter)}`);
  const record = { iteration: iter, timestamp: stamp(), ok: false };

  try {
    // 1. generate
    const gen = await generate(iter, iterDir);
    Object.assign(record, {
      games: gen.games,
      positions: gen.positions,
      bootstrapGames: gen.bootGames,
      selfplayGames: gen.selfGames,
      drawRate: Number(gen.drawRate.toFixed(4)),
      zCounts: gen.zCounts,
      zeroFraction: Number(gen.zeroFraction.toFixed(4)),
      outcomes: gen.outcomes,
      generationWorkerFailures: gen.workerFailures
    });

    // 2. collapse guard
    record.collapseGuard = collapseGuard(iter, gen);

    // 3. replay buffer + train
    state.buffer.push({ iteration: iter, dir: iterDir, shards: gen.shards, positions: gen.positions });
    saveState();
    Object.assign(record, await buildBuffer());

    const ckptPath = join(WEIGHTS_DIR, `iter-${pad(iter)}.pt`);
    say(`  training ${CFG.steps} steps on ${CFG.device}...`);
    const losses = await train(iter, ckptPath);
    record.trainPolicyStart = losses.first.policy;
    record.trainPolicyEnd = losses.last.policy;
    record.trainValueStart = losses.first.value;
    record.trainValueEnd = losses.last.value;

    // 4. export + gate against the incumbent
    const candidateDir = await exportWeights(ckptPath, join(WEIGHTS_DIR, `iter-${pad(iter)}`));
    if (state.bestWeightsDir === null) {
      state.bestWeightsDir = candidateDir;
      state.bestIteration = iter;
      record.promoted = true;
      record.promoteReason = 'first-network';
      say('  promoted: first network, nothing to compare against');
    } else {
      try {
        const evalSeed = seedFor(iter, 3);
        const res = await match(
          netAgent(candidateDir, CFG.evalSims),
          netAgent(state.bestWeightsDir, CFG.evalSims),
          CFG.evalPairs, evalSeed, iter * CFG.evalPairs
        );
        record.evalGames = res.games;
        record.evalScore = Number(res.score.toFixed(4));
        record.evalWDL = `${res.wins}-${res.draws}-${res.losses}`;
        if (res.score > 0.5) {
          state.bestWeightsDir = candidateDir;
          state.bestIteration = iter;
          record.promoted = true;
          record.promoteReason = 'beat-incumbent';
          say(`  promoted: candidate scored ${pct(res.score)} (${record.evalWDL}) over ${res.games} games`);
        } else {
          record.promoted = false;
          record.promoteReason = 'did-not-beat-incumbent';
          say(`  kept incumbent (iter ${state.bestIteration}): candidate scored ${pct(res.score)} (${record.evalWDL}), not strictly better`);
        }
      } catch (error) {
        record.promoted = false;
        record.promoteReason = 'eval-error';
        record.evalError = String(error.message ?? error).slice(0, 300);
        say(`  EVAL FAILED (keeping incumbent): ${record.evalError}`);
      }
    }
    saveState();

    // 4b. milestone: track the best network against the reference opponents
    // and append to the timeline. Failure
    // here is logged and never stops the loop.
    if (CFG.milestoneEvery > 0 && state.bestWeightsDir !== null
      && (iter === 0 || iter % CFG.milestoneEvery === 0)) {
      try {
        say(`  milestone: best (iter ${state.bestIteration}) vs the reference opponents, ${CFG.gatePairs} pairs...`);
        const { stdout } = await execFileAsync('node', [
          join(HERE, 'milestone-eval.mjs'),
          '--weights', state.bestWeightsDir,
          '--iteration', String(iter),
          '--pairs', String(CFG.gatePairs),
          '--sims', String(CFG.evalSims),
          '--node-budget', String(CFG.gateNodes),
          '--out', join(CFG.runDir, 'timeline.jsonl')
        ], { maxBuffer: 1 << 22 });
        record.milestone = true;
        for (const l of stdout.trim().split('\n')) say(`    ${l}`);
      } catch (error) {
        record.milestone = false;
        record.milestoneError = String(error.stderr || error.message || error).slice(0, 300);
        say(`  MILESTONE EVAL FAILED (continuing): ${record.milestoneError}`);
      }
    }

    // 5. periodic yardstick against the classical engine
    if (CFG.gateEvery > 0 && iter % CFG.gateEvery === 0) {
      try {
        say(`  gate: best (iter ${state.bestIteration}) vs classical engine @ ${CFG.gateNodes} nodes, ${CFG.gatePairs} pairs...`);
        const res = await match(
          netAgent(state.bestWeightsDir, CFG.evalSims),
          { kind: 'engine', nodes: CFG.gateNodes },
          CFG.gatePairs, seedFor(iter, 4), (iter * CFG.gatePairs) % 200
        );
        record.gateGames = res.games;
        record.gateScore = Number(res.score.toFixed(4));
        record.gateWDL = `${res.wins}-${res.draws}-${res.losses}`;
        state.lastGateScore = record.gateScore;
        say(`  gate: ${pct(res.score)} vs classical (${record.gateWDL}) over ${res.games} games`);
      } catch (error) {
        record.gateError = String(error.message ?? error).slice(0, 300);
        say(`  GATE EVAL FAILED: ${record.gateError}`);
      }
    }

    // 6. prune shards that have fallen out of the replay window
    if (!CFG.keepShards) {
      const keep = new Set(state.buffer.slice(-CFG.bufferIters).map((e) => e.dir));
      const dropped = state.buffer.slice(0, Math.max(0, state.buffer.length - CFG.bufferIters));
      for (const entry of dropped) {
        if (keep.has(entry.dir)) continue;
        if (!entry.dir.startsWith(DATA_DIR)) continue; // never delete outside our own run dir
        if (existsSync(entry.dir)) {
          rmSync(entry.dir, { recursive: true, force: true });
          say(`  pruned ${entry.dir}`);
        }
      }
      state.buffer = state.buffer.slice(-CFG.bufferIters);
    }

    record.ok = true;
    record.promoted = record.promoted ?? false;
    record.bestIteration = state.bestIteration;
    record.bestWeightsDir = state.bestWeightsDir;
    record.bootstrapFraction = state.bootstrapFraction;
    record.seconds = Number(((Date.now() - t0) / 1000).toFixed(1));
    state.consecutiveFailures = 0;
  } catch (error) {
    record.ok = false;
    record.error = String(error.stack ?? error.message ?? error).slice(0, 800);
    record.seconds = Number(((Date.now() - t0) / 1000).toFixed(1));
    state.consecutiveFailures += 1;
    say(`  ITERATION ${iter} FAILED (${state.consecutiveFailures}/${CFG.maxFailures} consecutive): ${String(error.message ?? error).slice(0, 300)}`);
  }

  appendFileSync(RUNLOG_PATH, `${JSON.stringify(record)}\n`);

  // The one line a human scans to tell improving from stuck.
  const bits = [
    `iter ${iter}`,
    record.ok ? 'ok' : 'FAILED',
    `${record.games ?? 0}g/${(record.positions ?? 0).toLocaleString()}pos`,
    `draw ${record.drawRate === undefined ? 'n/a' : pct(record.drawRate)}`,
    `z0 ${record.zeroFraction === undefined ? 'n/a' : pct(record.zeroFraction)}`,
    `loss p ${record.trainPolicyStart?.toFixed(3) ?? 'n/a'}->${record.trainPolicyEnd?.toFixed(3) ?? 'n/a'}`,
    `v ${record.trainValueStart?.toFixed(3) ?? 'n/a'}->${record.trainValueEnd?.toFixed(3) ?? 'n/a'}`,
    `eval ${record.evalScore === undefined ? 'n/a' : pct(record.evalScore)}`,
    record.promoted ? `PROMOTED(best=${state.bestIteration})` : `kept best=${state.bestIteration ?? 'none'}`,
    record.gateScore === undefined ? `gate ${state.lastGateScore === null ? 'n/a' : `${pct(state.lastGateScore)} (stale)`}` : `GATE ${pct(record.gateScore)}`,
    `${record.seconds}s`
  ];
  say(bits.join(' | '));

  state.iteration = iter + 1;
  saveState();

  if (state.consecutiveFailures >= CFG.maxFailures) {
    say('');
    say('==========================================================');
    say(`STOPPING: ${state.consecutiveFailures} consecutive iterations failed.`);
    say(`Last error: ${(readJsonSafe(STATE_PATH), record.error ?? 'unknown').slice(0, 400)}`);
    say(`State is intact at ${STATE_PATH}; fix the cause and rerun to resume.`);
    say('==========================================================');
    process.exitCode = 1;
    break;
  }
}

if (!process.exitCode) {
  say(`done. iterations completed: ${state.iteration - started}. best=${state.bestWeightsDir ?? 'none'} (iter ${state.bestIteration ?? 'n/a'})`);
}
