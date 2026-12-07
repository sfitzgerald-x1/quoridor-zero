// What the ablation knobs actually put on the wire, and what they refuse.
//
// Run: node distributed/search-knobs.test.mjs
//
// The failure this exists for is not a crash. `Number(process.env.X ?? 0)` maps
// every way of getting DIRICHLET_EPS wrong -- unset, empty, "abc", "1e-400" --
// onto exactly 0, which is a VALID setting meaning "no root floor". So b2
// launched with a typo runs b1's search, writes b1's records, and stamps
// "dirichlet":"off" in its own runlog: an arm that reports itself honestly as
// the thing it was not supposed to be, with nothing anywhere to notice. These
// cases are run in child processes because the knobs are parsed at import time,
// which is the point -- a shard dies at startup rather than after four hours.

import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import assert from 'node:assert/strict';

const worker = resolve(import.meta.dirname, 'batched-selfplay.mjs');
const dir = mkdtempSync(join(tmpdir(), 'qz-knobs-'));
// A real file, not `node -e`: the worker decides whether it is the entry point
// by realpath-ing process.argv[1], which does not exist under -e.
const probe = join(dir, 'probe.mjs');
writeFileSync(probe, `
import { designOptions, ROOT_MODE, DIRICHLET_EPS, DIRICHLET_ALPHA }
  from ${JSON.stringify(pathToFileURL(worker).href)};
process.stdout.write(JSON.stringify({
  wire: designOptions(), ROOT_MODE, DIRICHLET_EPS, DIRICHLET_ALPHA
}));
`);

let failures = 0;
function check(name, fn) {
  try { fn(); console.log(`ok   ${name}`); }
  catch (error) { failures += 1; console.error(`FAIL ${name}\n     ${error.message}`); }
}

// Only the knobs under test are passed through, so a stray value in the
// developer's own shell cannot make a case pass or fail for the wrong reason.
function run(env) {
  const r = spawnSync(process.execPath, [probe], {
    encoding: 'utf8',
    env: { PATH: process.env.PATH, HOME: process.env.HOME, ...env }
  });
  return { status: r.status, stdout: r.stdout, stderr: r.stderr };
}

function accepts(env) {
  const r = run(env);
  assert.equal(r.status, 0, `expected acceptance, got exit ${r.status}: ${r.stderr.trim()}`);
  return JSON.parse(r.stdout);
}

function rejects(env, expect) {
  const r = run(env);
  assert.notEqual(r.status, 0, `expected a refusal, but it exited 0 with ${r.stdout}`);
  assert.match(r.stderr, expect, `refusal did not explain itself: ${r.stderr.trim()}`);
}

// --- the wire, when the knobs are right --------------------------------------

check('b1: nothing set sends no design keys at all', () => {
  const got = accepts({});
  // Byte-identical wire options to a build predating D3/D4, which is what makes
  // `deny_unknown_fields` safe for every arm that is not b2/b3.
  assert.deepEqual(got.wire, {});
  assert.equal(got.ROOT_MODE, 'gumbel');
  assert.equal(got.DIRICHLET_EPS, 0);
});

check('b1: ROOT_MODE=gumbel is still the default, so still no key', () => {
  assert.deepEqual(accepts({ ROOT_MODE: 'gumbel' }).wire, {});
});

check('b2: DIRICHLET_EPS reaches the wire with the default alpha', () => {
  assert.deepEqual(accepts({ DIRICHLET_EPS: '0.25' }).wire,
    { dirichletEpsilon: 0.25, dirichletAlpha: 0.15 });
});

check('b2: an explicit alpha overrides the default', () => {
  assert.deepEqual(accepts({ DIRICHLET_EPS: '0.25', DIRICHLET_ALPHA: '0.3' }).wire,
    { dirichletEpsilon: 0.25, dirichletAlpha: 0.3 });
});

check('b3: classic root mode plus the floor', () => {
  assert.deepEqual(accepts({ ROOT_MODE: 'classic', DIRICHLET_EPS: '0.25' }).wire,
    { rootMode: 'classic', dirichletEpsilon: 0.25, dirichletAlpha: 0.15 });
});

check('eps=0 is a real setting, not a refusal: it means no floor', () => {
  assert.deepEqual(accepts({ DIRICHLET_EPS: '0' }).wire, {});
  assert.deepEqual(accepts({ DIRICHLET_EPS: '0.0' }).wire, {});
});

// --- the refusals: every one of these used to run b1 and say so --------------

for (const bad of ['abc', '', ' ', 'NaN', 'Infinity', '-0.1', '2', '1e-400']) {
  check(`DIRICHLET_EPS=${JSON.stringify(bad)} is refused, not defaulted to 0`, () => {
    rejects({ DIRICHLET_EPS: bad }, /DIRICHLET_EPS/);
  });
}

// The bounds are the ENGINE's: PuctParams requires alpha in
// [MIN_DIRICHLET_ALPHA, 1) = [0.01, 1) whenever eps > 0. Anything this file
// waves through only for `SelfPlayBatch::new` to reject has moved the failure
// from launch to four minutes into the arm.
for (const bad of ['abc', '', '-1', 'Infinity', '0', '0.001', '1', '1.5', '10']) {
  check(`DIRICHLET_ALPHA=${JSON.stringify(bad)} is refused (engine range [0.01, 1))`, () => {
    rejects({ DIRICHLET_EPS: '0.25', DIRICHLET_ALPHA: bad }, /DIRICHLET_ALPHA/);
  });
}

for (const good of ['0.01', '0.15', '0.3', '0.999']) {
  check(`DIRICHLET_ALPHA=${good} is inside the engine's range`, () => {
    assert.equal(accepts({ DIRICHLET_EPS: '0.25', DIRICHLET_ALPHA: good }).wire.dirichletAlpha,
      Number(good));
  });
}

// Historical launchers represented an omitted enum as an empty string.
check('an empty ROOT_MODE selects the same default as an omitted mode', () => {
  assert.deepEqual(accepts({ ROOT_MODE: '' }), accepts({}));
});

for (const bad of ['Classic', 'gumble', ' ', 'puct']) {
  check(`ROOT_MODE=${JSON.stringify(bad)} is refused, not defaulted to gumbel`, () => {
    rejects({ ROOT_MODE: bad }, /ROOT_MODE/);
  });
}

check('the refusal names the arm hazard, not just the type', () => {
  const r = run({ DIRICHLET_EPS: 'abc' });
  assert.match(r.stderr, /arm/, 'the message should say why a default is not safe here');
});

rmSync(dir, { recursive: true, force: true });
console.log(failures ? `\n${failures} FAILED` : '\nall passed');
process.exit(failures ? 1 : 0);
