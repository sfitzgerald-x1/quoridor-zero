/**
 * Parity and liveness tests for the ONNX self-play kernel.
 *
 * The bar is that `createOnnxEvaluator` is a drop-in for
 * `createNetworkEvaluator`: same return shape, same masking behaviour, same
 * numbers to within float32 kernel noise, and accepted unchanged by
 * `puctSearch`. Tolerances are fixed at 1e-3 (policy) and 1e-4 (value) and are
 * not to be loosened -- a miss here means the graphs disagree, which is a bug
 * in the export or the bridge, not in the threshold.
 *
 * Paths are env-overridable. Relative values resolve against the invoking
 * process's cwd, so the close() child (cwd training/) opens the same files:
 *   QZ_ONNX_MODEL   model.onnx (default weights/onnx-test/model.onnx)
 *   QZ_WEIGHTS_DIR  dir holding weights.bin + weights.manifest.json
 *   QZ_ORT_PATH     node_modules holding onnxruntime-node
 */

import { repoRoot } from '../paths.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { execFile } from 'node:child_process';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';

import { createOnnxEvaluator } from './onnx-evaluator.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const TRAINING = resolve(HERE, '..');
const RL = repoRoot;
const MODEL_PATH = resolve(process.env.QZ_ONNX_MODEL ?? join(repoRoot, 'weights/onnx-test/model.onnx'));
const WEIGHTS_DIR = resolve(process.env.QZ_WEIGHTS_DIR ?? join(repoRoot, 'weights/onnx-test'));

const { createInitialState, applyAction, decodeAction, legalActionCodes } =
  await import('../../js/normal-duel-engine.mjs');
const { encodeState, legalMaskFloat } = await import('../../js/normal-duel-nn-encoding.mjs');
const { loadWeights, createNetworkEvaluator } = await import('../../js/normal-duel-nn-runtime.mjs');
const { puctSearch } = await import('../../js/normal-duel-puct-search.mjs');
const { createLcg32 } = await import('../../js/lcg32.mjs');

const POLICY_SIZE = 209;
const POLICY_TOLERANCE = 1e-3;
const VALUE_TOLERANCE = 1e-4;
const SAMPLE_STATES = 24; // the bar is "at least 20 reachable states"

const config = JSON.parse(
  readFileSync(`${RL}/tests/fixtures/normal-duel-balanced-openings-v1.json`, 'utf8')
).config;

const manifestPath = join(WEIGHTS_DIR, 'weights.manifest.json');
const blobPath = join(WEIGHTS_DIR, 'weights.bin');
const missing = [MODEL_PATH, manifestPath, blobPath].filter(file => !existsSync(file));
const reasons = [];
if (missing.length) {
  reasons.push(`Missing ${missing.join(', ')}. Run npm run prepare:onnx-test from the repository root.`);
}
try {
  createRequire(import.meta.url).resolve('onnxruntime-node', {
    paths: [process.env.QZ_ORT_PATH, TRAINING, process.cwd()].filter(Boolean)
  });
} catch (error) {
  if (error.code !== 'MODULE_NOT_FOUND') throw error;
  reasons.push('Install the optional runtime with npm install --no-save --package-lock=false onnxruntime-node.');
}
const options = { skip: reasons.length ? reasons.join(' ') : false };
const weights = options.skip ? null : loadWeights(readFileSync(manifestPath, 'utf8'), readFileSync(blobPath));

/**
 * Reachable states by legal play from the initial position, restarting with a
 * fresh seed whenever a line ends, so the sample spans openings and midgames
 * rather than one long game.
 */
function reachableStates(count) {
  const states = [];
  let seed = 1;
  while (states.length < count) {
    const random = createLcg32(seed >>> 0);
    seed += 1;
    let state = createInitialState(config);
    const lineLength = 3 + (seed % 11);
    for (let ply = 0; ply < lineLength && states.length < count; ply += 1) {
      if (state.outcome.kind !== 'ongoing') break;
      states.push(state);
      const legal = legalActionCodes(config, state);
      if (legal.length === 0) break;
      // `createLcg32` yields uint32s, not floats in [0, 1).
      const code = legal[random() % legal.length];
      state = applyAction(config, state, decodeAction(config, code));
    }
  }
  return states;
}

test('onnx evaluator matches the scalar runtime on reachable states', options, async (t) => {
  const scalarEvaluate = createNetworkEvaluator(weights);
  const onnx = createOnnxEvaluator({
    modelPath: MODEL_PATH, encodeState, legalMaskFloat, config
  });

  try {
    const states = reachableStates(SAMPLE_STATES);
    assert.ok(states.length >= 20, `expected >= 20 states, got ${states.length}`);

    let maxPolicyDelta = 0;
    let maxValueDelta = 0;
    let maxSumDelta = 0;

    for (const state of states) {
      const expected = scalarEvaluate(config, state);
      const actual = onnx.evaluate(config, state);
      const mask = legalMaskFloat(config, state);

      assert.ok(actual.policy instanceof Float32Array, 'policy is a Float32Array');
      assert.equal(actual.policy.length, POLICY_SIZE);
      assert.ok(Number.isFinite(actual.value), 'value is finite');
      assert.ok(actual.value >= -1 && actual.value <= 1, `value in range: ${actual.value}`);

      let sum = 0;
      let bestActual = -1;
      let bestExpected = -1;
      for (let code = 0; code < POLICY_SIZE; code += 1) {
        if (mask[code] <= 0) {
          // Exactly +0, not a denormal and not -0.
          assert.equal(actual.policy[code], 0, `illegal ${code} is zero (onnx)`);
          assert.equal(Object.is(actual.policy[code], 0), true, `illegal ${code} is +0 (onnx)`);
          assert.equal(Object.is(expected.policy[code], 0), true, `illegal ${code} is +0 (scalar)`);
        }
        sum += actual.policy[code];
        if (bestActual < 0 || actual.policy[code] > actual.policy[bestActual]) bestActual = code;
        if (bestExpected < 0 || expected.policy[code] > expected.policy[bestExpected]) bestExpected = code;
        maxPolicyDelta = Math.max(maxPolicyDelta, Math.abs(actual.policy[code] - expected.policy[code]));
      }

      maxSumDelta = Math.max(maxSumDelta, Math.abs(sum - 1));
      maxValueDelta = Math.max(maxValueDelta, Math.abs(actual.value - expected.value));
      assert.equal(bestActual, bestExpected, 'argmax agrees with the scalar runtime');
    }

    t.diagnostic(`states compared:      ${states.length}`);
    t.diagnostic(`max |policy delta|:   ${maxPolicyDelta.toExponential(3)} (bar ${POLICY_TOLERANCE})`);
    t.diagnostic(`max |value delta|:    ${maxValueDelta.toExponential(3)} (bar ${VALUE_TOLERANCE})`);
    t.diagnostic(`max |sum(policy)-1|:  ${maxSumDelta.toExponential(3)}`);

    assert.ok(maxPolicyDelta < POLICY_TOLERANCE,
      `max policy delta ${maxPolicyDelta.toExponential(3)} exceeds ${POLICY_TOLERANCE}`);
    assert.ok(maxValueDelta < VALUE_TOLERANCE,
      `max value delta ${maxValueDelta.toExponential(3)} exceeds ${VALUE_TOLERANCE}`);
    assert.ok(maxSumDelta < 1e-5, `policy does not sum to 1 (off by ${maxSumDelta.toExponential(3)})`);
  } finally {
    onnx.close();
  }
});

test('puctSearch accepts the onnx evaluator unchanged and picks a legal action', options, async (t) => {
  const onnx = createOnnxEvaluator({
    modelPath: MODEL_PATH, encodeState, legalMaskFloat, config
  });

  try {
    const state = createInitialState(config);
    const random = createLcg32(7);
    const started = performance.now();
    const result = puctSearch({
      config, state, evaluate: onnx.evaluate, simulations: 32, maxConsidered: 8, random
    });
    const elapsed = performance.now() - started;

    const legal = legalActionCodes(config, state);
    assert.ok(legal.includes(result.actionCode),
      `search chose illegal action ${result.actionCode}`);

    const stats = onnx.bridgeStats();
    t.diagnostic(`puctSearch 32 sims:   ${elapsed.toFixed(1)} ms over ${stats.calls} evaluations`);
    t.diagnostic(`round trip / eval:    ${stats.meanRoundTripMs.toFixed(3)} ms (bridge + inference)`);
  } finally {
    onnx.close();
  }
});

test('bridge overhead is small against the inference itself', options, async (t) => {
  const onnx = createOnnxEvaluator({
    modelPath: MODEL_PATH, encodeState, legalMaskFloat, config
  });

  try {
    const state = createInitialState(config);
    for (let i = 0; i < 20; i += 1) onnx.evaluate(config, state);

    const before = onnx.bridgeStats();
    const REPEATS = 200;
    const started = performance.now();
    for (let i = 0; i < REPEATS; i += 1) onnx.evaluate(config, state);
    const endToEndMs = (performance.now() - started) / REPEATS;
    const after = onnx.bridgeStats();

    // Round trip is the blocking wait: bridge signalling + ORT inference.
    // Subtracting a pure in-worker inference is not measurable from here, so
    // report the round trip and the encode/softmax cost around it instead.
    const roundTripMs =
      (after.meanRoundTripMs * after.calls - before.meanRoundTripMs * before.calls)
      / (after.calls - before.calls);

    const scalarEvaluate = createNetworkEvaluator(weights);
    const scalarStart = performance.now();
    for (let i = 0; i < 5; i += 1) scalarEvaluate(config, state);
    const scalarMs = (performance.now() - scalarStart) / 5;

    t.diagnostic(`end-to-end evaluate:  ${endToEndMs.toFixed(3)} ms/position`);
    t.diagnostic(`  blocking round trip:${roundTripMs.toFixed(3)} ms (SAB signal + ORT run)`);
    t.diagnostic(`  encode + softmax:   ${(endToEndMs - roundTripMs).toFixed(3)} ms`);
    t.diagnostic(`scalar JS evaluate:   ${scalarMs.toFixed(3)} ms/position`);
    t.diagnostic(`speedup:              ${(scalarMs / endToEndMs).toFixed(1)}x`);

    assert.ok(endToEndMs < scalarMs, 'onnx path is faster than the scalar path');
  } finally {
    onnx.close();
  }
});

test('close() lets the process exit', options, async () => {
  const script = `
    import { createOnnxEvaluator } from ${JSON.stringify(join(HERE, 'onnx-evaluator.mjs'))};
    const { createInitialState } = await import(${JSON.stringify(`${RL}/js/normal-duel-engine.mjs`)});
    const { encodeState, legalMaskFloat } =
      await import(${JSON.stringify(`${RL}/js/normal-duel-nn-encoding.mjs`)});
    const { readFileSync } = await import('node:fs');
    const config = JSON.parse(readFileSync(
      ${JSON.stringify(`${RL}/tests/fixtures/normal-duel-balanced-openings-v1.json`)}, 'utf8')).config;
    const onnx = createOnnxEvaluator({
      modelPath: ${JSON.stringify(MODEL_PATH)}, encodeState, legalMaskFloat, config
    });
    const out = onnx.evaluate(config, createInitialState(config));
    if (out.policy.length !== 209) throw new Error('bad policy');
    onnx.close();
    console.log('exited-cleanly');
  `;

  const code = await new Promise((resolvePromise, rejectPromise) => {
    execFile(process.execPath, ['--input-type=module', '--eval', script],
      { timeout: 60_000, cwd: TRAINING },
      (error, stdout, stderr) => {
        if (error && error.killed) rejectPromise(new Error(`child hung: ${stderr}`));
        else if (error) rejectPromise(new Error(`child failed: ${stderr || error.message}`));
        else resolvePromise(stdout.trim());
      });
  });

  assert.equal(code, 'exited-cleanly');
});
