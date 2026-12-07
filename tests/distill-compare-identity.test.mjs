import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import http from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { promisify } from 'node:util';
import { createInferClient, FEATURE_LEN, POLICY_LEN } from '../scripts/distill-lib.mjs';

const exec = promisify(execFile);
const digest = 'a'.repeat(64);

async function endpoint(t, handler) {
  const server = http.createServer(handler);
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise(resolve => server.close(resolve)));
  return `http://127.0.0.1:${server.address().port}`;
}

for (const [scenario, identity, refusal] of [
  ['single model ignores the selector', () => 'parent', /REFUSED: expected checkpoint 'student'/],
  ['two aliases serve identical bytes', req => req.headers['x-checkpoint'], /REFUSED: .*same checkpoint SHA-256/]
]) {
  test(`anchor ledger is untouched when ${scenario}`, async t => {
    const url = await endpoint(t, (req, res) => {
      assert.equal(req.url, '/healthz');
      res.end(JSON.stringify({ ok: true, version: identity(req), sha256: digest }));
    });
    const dir = await mkdtemp(join(tmpdir(), 'qz-identity-'));
    t.after(() => rm(dir, { recursive: true, force: true }));
    const ledger = join(dir, 'anchors.json');
    const initial = '{"__parents__":{"parent":{}}}';
    await writeFile(ledger, initial);
    await assert.rejects(exec(process.execPath, [
      'scripts/distill-compare.mjs', '--a', 'student', '--b', 'parent', '--base', 'parent',
      '--ledger', ledger, '--infer', url, '--games', '2'
    ]), error => error.code === 1 && refusal.test(error.stderr));
    assert.equal(await readFile(ledger, 'utf8'), initial);
  });
}

test('every inference batch must carry the pinned checkpoint digest', async t => {
  let served = digest;
  const url = await endpoint(t, (req, res) => {
    assert.equal(req.url, '/infer');
    if (served) res.setHeader('X-Checkpoint-SHA256', served);
    req.resume();
    res.end(Buffer.alloc((POLICY_LEN + 1) * 4));
  });
  const client = createInferClient({ url, checkpoint: 'student', expectedSha256: digest });
  const features = new Float32Array(FEATURE_LEN);
  assert.equal((await client.infer(features, 1)).length, POLICY_LEN + 1);
  for (served of ['b'.repeat(64), undefined]) {
    await assert.rejects(client.infer(features, 1), /REFUSED: inference for 'student' expected SHA-256/);
  }
  assert.equal(client.stats.calls, 1);
});
