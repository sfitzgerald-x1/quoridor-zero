import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import http from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { FEATURE_LEN, POLICY_LEN, verifyCheckpoint } from '../scripts/distill-lib.mjs';

const exec = promisify(execFile);
const identities = {
  student: { sha256: 'a'.repeat(64), modelSha256: '1'.repeat(64) },
  sibling: { sha256: 'b'.repeat(64), modelSha256: '2'.repeat(64) },
  parent: { sha256: 'c'.repeat(64), modelSha256: '3'.repeat(64) }
};

async function endpoint(t, handler) {
  const server = http.createServer(handler);
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise(resolve => server.close(resolve)));
  return `http://127.0.0.1:${server.address().port}`;
}

function healthEndpoint(t, overrides = () => ({})) {
  return endpoint(t, (req, res) => {
    // A passing gate can reach the first batch when WASM is installed.
    if (req.url === '/infer') return res.writeHead(503).end();
    assert.equal(req.url, '/healthz');
    const version = req.headers['x-checkpoint'];
    assert.ok(Object.hasOwn(identities, version));
    res.end(JSON.stringify({ ok: true, version, ...identities[version], ...overrides(version) }));
  });
}

async function tempDirectory(t) {
  const dir = await mkdtemp(join(tmpdir(), 'qz-identity-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  return dir;
}

function run(script, args, cwd, env = process.env) {
  const file = fileURLToPath(new URL(`../scripts/${script}.mjs`, import.meta.url));
  return exec(process.execPath, [file, ...args], { cwd, env, timeout: 15000 });
}

async function refused(script, args, dir, code, reason) {
  // A refusal after loadWasm would produce a missing-module error here even on a built tree.
  const env = { ...process.env, QZ_DISTILL_WASM_DIR: join(dir, 'missing-wasm') };
  await assert.rejects(run(script, args, dir, env), error => {
    assert.equal(error.code, code, error.stderr);
    assert.match(error.stderr, /REFUSED:/);
    assert.match(error.stderr, reason);
    assert.doesNotMatch(error.stdout, /^checkpoint identity verified:/m);
    return true;
  });
}

function anchor(id) {
  return {
    base: 'parent', baseSha256: identities.parent.sha256, baseModelSha256: identities.parent.modelSha256,
    subjectSha256: identities[id].sha256, subjectModelSha256: identities[id].modelSha256,
    games: 200, scorePct: 50, elo: 0
  };
}

async function comparison(t, url, entries = {}) {
  const dir = await tempDirectory(t);
  const ledger = join(dir, 'anchors.json');
  const initial = Buffer.from(JSON.stringify({ __parents__: { parent: {} }, ...entries }, null, 2) + '\n');
  await writeFile(ledger, initial);
  const args = [
    '--a', 'student', '--b', entries.sibling ? 'sibling' : 'parent', '--base', 'parent',
    '--ledger', ledger, '--infer', url, '--games', '2'
  ];
  return { dir, args, ledger, initial };
}

for (const [scenario, overrides, reason] of [
  ['single model ignores the selector', () => ({ version: 'parent' }), /expected checkpoint 'student'/],
  ['health reports a non-boolean ok', () => ({ ok: 'true' }), /expected checkpoint/],
  ['two aliases serve identical bytes', () => identities.parent, /same checkpoint SHA-256/],
  ['health omits the model digest', () => ({ modelSha256: undefined }), /invalid modelSha256/],
  ['health reports a malformed model digest', () => ({ modelSha256: 'A'.repeat(64) }), /invalid modelSha256/],
  ['different files serve identical tensors', () => ({ modelSha256: identities.parent.modelSha256 }),
    /model tensors are identical even though the files differ/]
]) {
  test(`anchor ledger is untouched when ${scenario}`, async t => {
    const url = await healthEndpoint(t, overrides);
    const { dir, args, ledger, initial } = await comparison(t, url);
    await refused('distill-compare', args, dir, 1, reason);
    assert.deepEqual(await readFile(ledger), initial);
  });
}

for (const [scenario, status, body, reason] of [
  ['a failed health request', 503, '', /health check returned 503/],
  ['an unreadable health response', 200, '{', /invalid JSON/]
]) {
  test(`anchor ledger is untouched after ${scenario}`, async t => {
    const url = await endpoint(t, (req, res) => res.writeHead(status).end(body));
    const { dir, args, ledger, initial } = await comparison(t, url);
    await refused('distill-compare', args, dir, 1, reason);
    assert.deepEqual(await readFile(ledger), initial);
  });
}

for (const [id, field] of [['student', 'subjectSha256'], ['sibling', 'subjectModelSha256']]) {
  test(`screen refuses a stale ${field} for ${id}`, async t => {
    const url = await healthEndpoint(t);
    const entries = { student: { vsBase: anchor('student') }, sibling: { vsBase: anchor('sibling') } };
    entries[id].vsBase[field] = 'f'.repeat(64);
    const { dir, args, ledger, initial } = await comparison(t, url, entries);
    await refused('distill-compare', args, dir, 3, new RegExp(`REFUSED: anchor for '${id}' has ${field}.*\\n.*Remeasure`));
    assert.deepEqual(await readFile(ledger), initial);
  });
}

test('matching anchors reach the checkpoint identity verified line', async t => {
  const url = await healthEndpoint(t);
  const entries = { student: { vsBase: anchor('student') }, sibling: { vsBase: anchor('sibling') } };
  const { dir, args, ledger, initial } = await comparison(t, url, entries);
  // The subsequent engine load or inference may fail. Only the identity gate is under test.
  const { stdout } = await run('distill-compare', args, dir).catch(error => {
    if (!Number.isInteger(error.code)) throw error;
    return error;
  });
  const lines = stdout.split('\n').filter(line => line.startsWith('checkpoint identity verified:'));
  assert.equal(lines.length, 1, stdout);
  for (const id of ['student', 'sibling']) {
    assert.ok(lines[0].includes(`${id} sha256=${identities[id].sha256} modelSha256=${identities[id].modelSha256}`));
  }
  assert.deepEqual(await readFile(ledger), initial);
});

for (const [header, digest, reason] of [
  ['X-Checkpoint-SHA256', identities.student.sha256, /REFUSED: inference for 'student' expected SHA-256/],
  ['X-Model-SHA256', identities.student.modelSha256, /REFUSED: inference for 'student' expected model SHA-256/]
]) {
  test(`every inference batch must carry the pinned ${header}`, async t => {
    let served = digest;
    const url = await endpoint(t, (req, res) => {
      assert.equal(req.headers['x-checkpoint'], 'student');
      if (req.url === '/healthz') {
        return res.end(JSON.stringify({ ok: true, version: 'student', ...identities.student }));
      }
      assert.equal(req.url, '/infer');
      res.setHeader('X-Checkpoint-SHA256', identities.student.sha256);
      res.setHeader('X-Model-SHA256', identities.student.modelSha256);
      if (served) res.setHeader(header, served);
      else res.removeHeader(header);
      req.resume();
      res.end(Buffer.alloc((POLICY_LEN + 1) * 4));
    });
    const client = await verifyCheckpoint({ url, checkpoint: 'student' });
    const features = new Float32Array(FEATURE_LEN);
    assert.equal((await client.infer(features, 1)).length, POLICY_LEN + 1);
    for (served of ['f'.repeat(64), undefined]) {
      await assert.rejects(client.infer(features, 1), reason);
    }
    assert.equal(client.stats.calls, 1);
  });
}

async function seedFiles(dir, files) {
  for (const [name, bytes] of Object.entries(files)) await writeFile(join(dir, name), bytes);
}

async function assertFilesUnchanged(dir, files) {
  assert.deepEqual((await readdir(dir)).sort(), Object.keys(files).sort());
  for (const [name, bytes] of Object.entries(files)) {
    assert.deepEqual(await readFile(join(dir, name)), Buffer.from(bytes), name);
  }
}

for (const [scenario, overrides, reason] of [
  ['another teacher', { version: 'sibling' }, /expected checkpoint 'student'/],
  ['a teacher without digests', { sha256: undefined, modelSha256: undefined }, /invalid sha256/]
]) {
  test(`collect refuses ${scenario} before overwriting a corpus`, async t => {
    const url = await healthEndpoint(t, () => overrides);
    const dir = await tempDirectory(t);
    const files = {
      'games.jsonl': '{"game":1}\n', 'plies.jsonl': '{"idx":0}\n',
      'features.f32': Buffer.from([0xff, 0, 0x80, 0x3f]), 'collect.json': '{}\n'
    };
    await seedFiles(dir, files);
    await refused('distill-collect', ['--out', dir, '--infer', url, '--checkpoint', 'student'], dir, 1, reason);
    await assertFilesUnchanged(dir, files);
  });
}

for (const [scenario, extraArgs, overrides, row, reason] of [
  ['--fresh with a different teacher', ['--fresh'], { version: 'sibling' }, {}, /expected checkpoint 'student'/],
  ['resume with a different teacher', [], {}, { checkpointSha256: identities.sibling.sha256 }, /checkpointSha256.*--fresh/],
  ['resume with a legacy row', [], {}, {}, /checkpointSha256.*--fresh/],
  ['resume with an unreadable row', [], {}, null, /invalid row.*--fresh/]
]) {
  test(`relabel refuses ${scenario} and preserves the output`, async t => {
    const url = await healthEndpoint(t, () => overrides);
    const dir = await tempDirectory(t);
    // A valid first row covers the requested idx. Later rows must still be checked.
    const first = { idx: 0, checkpointSha256: identities.student.sha256 };
    const last = row === null ? '{' : JSON.stringify({ idx: 1, ...row });
    const files = {
      'plies.jsonl': '{"idx":0}\n', 'relabel-deep-4096.json': '{}\n',
      'relabel-deep-4096.jsonl': `${JSON.stringify(first)}\n${last}\n`
    };
    await seedFiles(dir, files);
    const args = ['--in', dir, '--infer', url, '--checkpoint', 'student', ...extraArgs];
    await refused('distill-relabel', args, dir, 1, reason);
    await assertFilesUnchanged(dir, files);
  });
}
