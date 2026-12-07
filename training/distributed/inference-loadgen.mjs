// Drives `inference-server.py` with W simulated self-play workers.
//
// Reproduces the exact request shape the real worker makes -- W independent
// sequential clients, each issuing REQ requests of GAMES positions -- through
// the SAME client module the worker uses, so what we measure here is the path
// that will run in production, not an idealised one.
//
// Usage:
//   node inference-loadgen.mjs --url http://127.0.0.1:8080 --workers 40 \
//        --games 32 --requests 200 --feature-len 810

import { createRemoteInference } from './inference-client.mjs';

function arg(name, fallback) {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : fallback;
}

const URL_ = arg('url', 'http://127.0.0.1:8080');
const WORKERS = Number(arg('workers', 40));
const GAMES = Number(arg('games', 32));
const REQUESTS = Number(arg('requests', 200));
const FEATURE_LEN = Number(arg('feature-len', 810));

async function worker(id) {
  const client = createRemoteInference({ url: URL_, featureLen: FEATURE_LEN, retries: 2 });
  // Plausible sparse-ish planes; content does not affect timing but zeros can
  // flatter a kernel that special-cases them, so use real values.
  const features = new Float32Array(GAMES * FEATURE_LEN);
  for (let i = 0; i < features.length; i += 1) features[i] = (i * 2654435761 % 7) === 0 ? 1 : 0;

  const latencies = [];
  for (let r = 0; r < REQUESTS; r += 1) {
    const t = process.hrtime.bigint();
    const { logits, values } = await client.run(features, GAMES);
    latencies.push(Number(process.hrtime.bigint() - t) / 1e6);
    if (r === 0 && (logits.length !== GAMES * 209 || values.length !== GAMES)) {
      throw new Error(`bad shapes: ${logits.length}/${values.length}`);
    }
  }
  client.close();
  return { id, latencies, positions: GAMES * REQUESTS };
}

const started = process.hrtime.bigint();
const results = await Promise.all(
  Array.from({ length: WORKERS }, (_, i) => worker(i)));
const wall = Number(process.hrtime.bigint() - started) / 1e9;

const all = results.flatMap((r) => r.latencies).sort((a, b) => a - b);
const positions = results.reduce((s, r) => s + r.positions, 0);
const pct = (q) => all[Math.min(all.length - 1, Math.floor(q * all.length))];

console.log(JSON.stringify({
  workers: WORKERS,
  gamesPerRequest: GAMES,
  requestsPerWorker: REQUESTS,
  totalRequests: all.length,
  totalPositions: positions,
  wallSeconds: +wall.toFixed(2),
  positionsPerSecond: Math.round(positions / wall),
  requestsPerSecond: Math.round(all.length / wall),
  latencyMs: {
    p50: +pct(0.50).toFixed(2),
    p90: +pct(0.90).toFixed(2),
    p99: +pct(0.99).toFixed(2),
    max: +all[all.length - 1].toFixed(2)
  }
}, null, 1));
