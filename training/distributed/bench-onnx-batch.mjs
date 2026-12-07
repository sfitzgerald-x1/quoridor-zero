// ONNX batch-scaling microbenchmark: ms per position at batch 1, 8, 32, 128.
//
// Same session options as the self-play paths so the numbers are comparable.
// Inputs are real encoded positions, not zeros — a zero tensor can hit
// different denormal/branch behaviour than live features.
import { openingBook } from '../paths.mjs';
import { readFileSync } from 'node:fs';
import { createBatchedOnnx } from './batched-selfplay.mjs';

const MODEL = process.env.MODEL_PATH || `${process.env.WEIGHTS_DIR}/model.onnx`;
const BATCHES = (process.env.BATCHES || '1,8,32,128').split(',').map(Number);
const ITERS = Number(process.env.BENCH_ITERS ?? 30);
const WARMUP = Number(process.env.BENCH_WARMUP ?? 5);
const FEATURE_LEN = 810;

const book = JSON.parse(readFileSync(openingBook, 'utf8'));
const config = book.config;
const { createInitialState, applyAction, decodeAction } =
  await import('../../js/normal-duel-engine.mjs');
const { encodeState } = await import('../../js/normal-duel-nn-encoding.mjs');

// A pool of distinct real positions, walked from the opening book.
const maxBatch = Math.max(...BATCHES);
const pool = new Float32Array(maxBatch * FEATURE_LEN);
for (let i = 0; i < maxBatch; i += 1) {
  let state = createInitialState(config);
  for (const code of book.openings[i % book.openings.length].actionCodes) {
    state = applyAction(config, state, decodeAction(config, code));
  }
  pool.set(encodeState(config, state), i * FEATURE_LEN);
}

const rows = [];
for (const n of BATCHES) {
  const onnx = await createBatchedOnnx({ modelPath: MODEL, maxBatch: n });
  const input = pool.subarray(0, n * FEATURE_LEN);
  for (let i = 0; i < WARMUP; i += 1) await onnx.run(input, n);
  const started = process.hrtime.bigint();
  for (let i = 0; i < ITERS; i += 1) await onnx.run(input, n);
  const totalMs = Number(process.hrtime.bigint() - started) / 1e6;
  rows.push({
    batch: n,
    msPerCall: +(totalMs / ITERS).toFixed(3),
    msPerPosition: +(totalMs / ITERS / n).toFixed(4),
    positionsPerSecond: Math.round((ITERS * n) / (totalMs / 1000))
  });
  onnx.close();
}

const base = rows[0].msPerPosition;
for (const row of rows) row.speedupVsBatch1 = +(base / row.msPerPosition).toFixed(2);
console.log(JSON.stringify({
  model: MODEL,
  intraOpNumThreads: Number(process.env.ORT_INTRA_OP ?? 1),
  interOpNumThreads: Number(process.env.ORT_INTER_OP ?? 1),
  iters: ITERS,
  rows
}, null, 2));
