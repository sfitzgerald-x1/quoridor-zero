// Policy-target shape diagnostic for a self-play shard.
//
// Why this exists
// ---------------
// The training plateau documented in APPROACH.md was invisible in every metric
// the loop already collected. Policy cross-entropy decomposes as
//
//     CE = H(target) + KL(target || prediction)
//
// and the recorded target was the normalised visit distribution of Gumbel
// sequential halving. Those visit counts are set by the halving SCHEDULE, not by
// move quality: at sims=128 / maxConsidered=16 the rounds spend 16x2, 8x4, 4x8,
// 2x16, so both finalists end on exactly 30 visits no matter which one the
// search actually preferred. The target therefore carried a near-constant H and
// almost no learnable KL, and raw CE -- which is what the runlog plotted -- sat
// at that floor looking perfectly healthy for six runs.
//
// Measured here on qz6 iter-013 before the fix: 40.4 legal moves per position
// but only 8.2 nonzero target entries, and the top two entries EXACTLY equal in
// 75.5% of positions.
//
// This tool reports the shape of the target directly, so that failure mode is
// one command away rather than six runs away. It is the acceptance instrument
// for the completed-Q target change (NEXT-RUN-PLAN.md, W1).
//
// Usage:
//   node distributed/shardstat.mjs <shard.bin | directory> [--sample N] [--json]
//
// A directory is scanned for shard-*.bin and every shard is read, which is the
// normal case: per-shard variation matters, since one pathological shard is
// diluted to invisibility in a whole-iteration mean.

import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';

// Mirrors distributed/shard-format.mjs. A header field read at the wrong offset
// would silently reinterpret the whole file, so the magic is checked first and
// the record count is cross-checked against the file length.
const SHARD_MAGIC = 'QZSHARD\0';
const HEADER_BYTES = 64;

// Acceptance thresholds from NEXT-RUN-PLAN.md W1. A visit-count target fails
// all three; a completed-Q target should pass all three.
const TIE_FRACTION_MAX = 0.05;      // top1 == top2 exactly: schedule artefact
const SUPPORT_RATIO_MIN = 0.90;     // nonzero targets / legal moves
const ENTROPY_SPREAD_MIN = 0.05;    // stdev of per-position H, in nats

function parseArgs(argv) {
  const args = { target: null, sample: Infinity, json: false };
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--sample') { args.sample = Number(argv[i + 1]); i += 1; }
    else if (argv[i] === '--json') { args.json = true; }
    else if (!args.target) { args.target = argv[i]; }
  }
  return args;
}

function shardPaths(target) {
  if (statSync(target).isDirectory()) {
    return readdirSync(target)
      .filter((f) => f.startsWith('shard-') && f.endsWith('.bin'))
      .sort()
      .map((f) => join(target, f));
  }
  return [target];
}

/** Accumulate target-shape statistics over one shard's records. */
function scanShard(path, acc, sampleCap) {
  const buf = readFileSync(path);
  if (buf.length < HEADER_BYTES || buf.toString('latin1', 0, 8) !== SHARD_MAGIC) {
    throw new Error(`${path}: not a Quoridor Zero binary shard`);
  }
  // Version is read but not gated on: every column this tool touches lives in
  // the v1 prefix, and the stride below already comes from the header rather
  // than from a constant, so a v2 shard scans correctly as it stands. It is
  // REPORTED because a mixed window is a real state during the cutover and
  // "which schema was this measured on" is a question the output should answer.
  const version = buf.readUInt32LE(8);
  if (version !== 1 && version !== 2) {
    throw new Error(`${path}: shard format version ${version}, expected 1 or 2`);
  }
  const count = buf.readUInt32LE(16);
  const featureLen = buf.readUInt32LE(20);
  const policyLen = buf.readUInt32LE(24);
  const recordFloats = buf.readUInt32LE(36);
  if (buf.length !== HEADER_BYTES + count * recordFloats * 4) {
    throw new Error(`${path}: truncated (${buf.length} bytes for ${count} records)`);
  }
  acc.versions[`v${version}`] = (acc.versions[`v${version}`] ?? 0) + 1;

  const stride = recordFloats * 4;
  const n = Math.min(count, sampleCap);
  for (let i = 0; i < n; i += 1) {
    const base = HEADER_BYTES + i * stride;
    const tgt = base + featureLen * 4;
    const mask = tgt + policyLen * 4;

    let legal = 0;
    let nonzero = 0;
    let entropy = 0;
    let top1 = 0;
    let top2 = 0;
    for (let c = 0; c < policyLen; c += 1) {
      if (buf.readFloatLE(mask + c * 4) > 0) legal += 1;
      const p = buf.readFloatLE(tgt + c * 4);
      if (p > 0) {
        nonzero += 1;
        entropy -= p * Math.log(p);
        if (p > top1) { top2 = top1; top1 = p; }
        else if (p > top2) { top2 = p; }
      }
    }
    acc.records += 1;
    acc.legal += legal;
    acc.nonzero += nonzero;
    acc.entropy += entropy;
    acc.entropySq += entropy * entropy;
    acc.top1 += top1;
    // Exact float equality is the point: a tie here is the halving schedule
    // handing two candidates the identical visit count, not two moves that
    // happen to be worth the same. A quality-derived target ties only by
    // coincidence.
    if (nonzero >= 2 && top1 === top2) acc.ties += 1;
  }
  acc.shards += 1;
  acc.recordsOnDisk += count;
}

function main() {
  const args = parseArgs(process.argv.slice(2));
  if (!args.target) {
    console.error('usage: node distributed/shardstat.mjs <shard.bin | dir> [--sample N] [--json]');
    process.exit(2);
  }

  const paths = shardPaths(args.target);
  if (paths.length === 0) {
    console.error(`no shard-*.bin under ${args.target}`);
    process.exit(2);
  }

  const acc = {
    shards: 0, records: 0, recordsOnDisk: 0, legal: 0, nonzero: 0,
    entropy: 0, entropySq: 0, top1: 0, ties: 0, versions: {},
  };
  // Spread the sample budget across shards rather than exhausting it on the
  // first: a per-shard bug (one bad worker, one bad seed) is exactly what a
  // first-shard-only sample would miss.
  const perShard = Number.isFinite(args.sample)
    ? Math.max(1, Math.floor(args.sample / paths.length))
    : Infinity;
  for (const path of paths) scanShard(path, acc, perShard);

  const mean = (total) => total / acc.records;
  const meanEntropy = mean(acc.entropy);
  const entropyStdev = Math.sqrt(Math.max(0, mean(acc.entropySq) - meanEntropy * meanEntropy));
  const meanLegal = mean(acc.legal);
  const meanNonzero = mean(acc.nonzero);
  const supportRatio = meanNonzero / meanLegal;
  const tieFraction = acc.ties / acc.records;

  const checks = [
    ['top1 != top2', tieFraction <= TIE_FRACTION_MAX,
      `tie fraction ${tieFraction.toFixed(4)} (want <= ${TIE_FRACTION_MAX})`],
    ['full legal support', supportRatio >= SUPPORT_RATIO_MIN,
      `nonzero/legal ${supportRatio.toFixed(3)} (want >= ${SUPPORT_RATIO_MIN})`],
    ['entropy varies', entropyStdev >= ENTROPY_SPREAD_MIN,
      `H stdev ${entropyStdev.toFixed(4)} nats (want >= ${ENTROPY_SPREAD_MIN})`],
  ];
  const passed = checks.every(([, ok]) => ok);

  const report = {
    target: args.target,
    shards: acc.shards,
    // e.g. "bin/v1" or "bin/v1+v2" -- a mixed window is legal during the
    // cutover and is exactly the thing an operator should not have to infer.
    shardFormat: `bin/${Object.keys(acc.versions).sort().join('+')}`,
    recordsOnDisk: acc.recordsOnDisk,
    recordsSampled: acc.records,
    meanLegal: +meanLegal.toFixed(2),
    meanNonzeroTarget: +meanNonzero.toFixed(2),
    supportRatio: +supportRatio.toFixed(4),
    meanTargetEntropy: +meanEntropy.toFixed(4),
    targetEntropyStdev: +entropyStdev.toFixed(4),
    meanTop1: +mean(acc.top1).toFixed(4),
    topTieFraction: +tieFraction.toFixed(4),
    verdict: passed ? 'PASS' : 'FAIL',
  };

  if (args.json) {
    console.log(JSON.stringify(report));
  } else {
    for (const [key, value] of Object.entries(report)) {
      if (key === 'verdict') continue;
      console.log(`${key.padEnd(20)} ${value}`);
    }
    console.log('');
    for (const [name, ok, detail] of checks) {
      console.log(`  ${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(20)} ${detail}`);
    }
    console.log(`\nVERDICT: ${report.verdict}`);
  }
  // Exit non-zero on FAIL so this can gate a smoke run without extra parsing.
  process.exit(passed ? 0 : 1);
}

main();
