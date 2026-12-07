// Round-trip and rejection checks for the binary shard format.
//
// The cross-language half matters most: the JS workers write these files and
// train.py reads them, so a header field written at the wrong offset would be
// invisible to a JS-only test and fatal in a run.
//
// Run: node distributed/shard-format.test.mjs

import { trainingDir } from '../paths.mjs';
import { existsSync, mkdtempSync, readFileSync, writeFileSync, rmSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { execFileSync } from 'node:child_process';
import assert from 'node:assert/strict';

import {
  writeShard, readShardHeader, shardHeader, stateColumns, writeRepWindow, readRepWindow,
  repWindowPath, ShardVersionError,
  SHARD_HEADER_BYTES, SHARD_MAGIC, SHARD_VERSION, SHARD_VERSION_STATE, SHARD_STATE_FIELDS,
  REPWIN_EXT
} from './shard-format.mjs';

const FEATURE_LEN = 810;
const POLICY_SIZE = 209;
const RECORD_FLOATS = FEATURE_LEN + 2 * POLICY_SIZE + 1;
const FIELDS = { featureLen: FEATURE_LEN, policyLen: POLICY_SIZE, maskLen: POLICY_SIZE, zLen: 1 };

const dir = mkdtempSync(join(tmpdir(), 'qz-shard-'));
let failures = 0;
// `await`ed, so an async case's rejection is caught here rather than becoming an
// unhandled rejection that exits after the summary has already printed a pass.
async function check(name, fn) {
  try { await fn(); console.log(`ok   ${name}`); }
  catch (error) { failures += 1; console.error(`FAIL ${name}\n     ${error.message}`); }
}

// A deterministic well-formed batch: legal mask, visit-like policy over the
// legal codes, z in {-1,0,1}.
function makeRecords(n) {
  const out = new Float32Array(n * RECORD_FLOATS);
  let seed = 12345;
  const rand = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296);
  for (let i = 0; i < n; i += 1) {
    const base = i * RECORD_FLOATS;
    for (let j = 0; j < FEATURE_LEN; j += 1) out[base + j] = rand();
    const legal = [];
    for (let c = 0; c < POLICY_SIZE; c += 1) {
      if (rand() < 0.25) { out[base + FEATURE_LEN + POLICY_SIZE + c] = 1; legal.push(c); }
    }
    if (legal.length === 0) { out[base + FEATURE_LEN + POLICY_SIZE] = 1; legal.push(0); }
    const weights = legal.map(() => rand() + 1e-3);
    const total = weights.reduce((a, b) => a + b, 0);
    // Round to float32 and renormalise there, so the stored row sums to 1 in
    // the precision the trainer checks it in.
    let acc = 0;
    legal.forEach((c, k) => {
      const v = Math.fround(weights[k] / total);
      out[base + FEATURE_LEN + c] = v; acc += v;
    });
    out[base + FEATURE_LEN + legal[0]] = Math.fround(out[base + FEATURE_LEN + legal[0]] + (1 - acc));
    out[base + FEATURE_LEN + 2 * POLICY_SIZE] = [-1, 0, 1][Math.floor(rand() * 3)];
  }
  return out;
}

await check('writeShard emits header + n*recordBytes and nothing else', () => {
  const records = makeRecords(11);
  const path = join(dir, 'shard-0000.bin');
  const bytes = writeShard(path, records, 11, FIELDS);
  assert.equal(bytes, SHARD_HEADER_BYTES + 11 * RECORD_FLOATS * 4);
  assert.equal(statSync(path).size, bytes);
  const buf = readFileSync(path);
  const h = readShardHeader(buf, buf.length, path);
  assert.equal(h.version, SHARD_VERSION);
  assert.equal(h.recordCount, 11);
  assert.equal(h.recordFloats, RECORD_FLOATS);
  assert.equal(h.featureLen, FEATURE_LEN);
  // The body is the writer's buffer, byte for byte.
  const body = new Float32Array(buf.buffer, buf.byteOffset + SHARD_HEADER_BYTES, 11 * RECORD_FLOATS);
  assert.deepEqual(Array.from(body), Array.from(records.subarray(0, 11 * RECORD_FLOATS)));
});

await check('writeShard writes only `count` records from a larger buffer', () => {
  const records = makeRecords(11);           // buffer holds 11
  const path = join(dir, 'shard-0001.bin');
  const bytes = writeShard(path, records, 4, FIELDS);   // ...but only 4 are real
  assert.equal(bytes, SHARD_HEADER_BYTES + 4 * RECORD_FLOATS * 4);
  assert.equal(readShardHeader(readFileSync(path), bytes, path).recordCount, 4);
});

await check('writeShard refuses a count the buffer cannot cover', () => {
  assert.throws(() => writeShard(join(dir, 'nope.bin'), makeRecords(2), 3, FIELDS),
                /need \d+ for 3 records/);
});

await check('a zero-record shard is well-formed', () => {
  const path = join(dir, 'shard-empty.bin');
  const bytes = writeShard(path, new Float32Array(0), 0, FIELDS);
  assert.equal(bytes, SHARD_HEADER_BYTES);
  assert.equal(readShardHeader(readFileSync(path), bytes, path).recordCount, 0);
});

await check('readShardHeader rejects truncation and header corruption', () => {
  const good = readFileSync(join(dir, 'shard-0000.bin'));
  const cases = {
    'truncated body': [good.subarray(0, good.length - 7), good.length - 7],
    'header only': [good.subarray(0, SHARD_HEADER_BYTES), SHARD_HEADER_BYTES],
    'shorter than header': [good.subarray(0, 20), 20],
    'trailing bytes': [good, good.length + 8],
    'bad magic': [Buffer.concat([Buffer.from('NOTASHRD'), good.subarray(8)]), good.length],
  };
  for (const [label, [buf, len]] of Object.entries(cases)) {
    assert.throws(() => readShardHeader(buf, len, label), new RegExp(label.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')),
                  `accepted ${label}`);
  }
  const badVersion = Buffer.from(good); badVersion.writeUInt32LE(2, 8);
  assert.throws(() => readShardHeader(badVersion, good.length), /version 2/);
  const badFields = Buffer.from(good); badFields.writeUInt32LE(1230, 36);
  assert.throws(() => readShardHeader(badFields, null), /recordFloats 1230/);
});

await check('shardHeader derives recordFloats from the field sizes', () => {
  const h = shardHeader({ recordCount: 3, featureLen: 810, policyLen: 209 });
  assert.equal(h.length, SHARD_HEADER_BYTES);
  assert.equal(h.toString('latin1', 0, 8), SHARD_MAGIC);
  assert.equal(h.readUInt32LE(36), RECORD_FLOATS);
});

// ---- cross-language: the JS writer against the Python reader -----------------
await check('train.py reads a JS-written shard bit-identically', () => {
  const n = 23;
  const records = makeRecords(n);
  const path = join(dir, 'shard-cross.bin');
  writeShard(path, records, n, FIELDS);
  const dumpPath = join(dir, 'cross.json');
  writeFileSync(dumpPath, JSON.stringify(Array.from(records.subarray(0, n * RECORD_FLOATS))));

  const python = process.env.QZ_PYTHON || 'python3';
  const out = execFileSync(python, ['-c', `
import json, sys
import numpy as np
import train
data = train.load_shards([sys.argv[1]])
flat = np.concatenate([
    data.features.reshape(len(data), -1).numpy(),
    data.policy.numpy(), data.mask.numpy(), data.z.numpy().reshape(-1, 1)], axis=1).reshape(-1)
expect = np.asarray(json.load(open(sys.argv[2])), dtype=np.float32)
assert flat.shape == expect.shape, (flat.shape, expect.shape)
assert np.array_equal(flat, expect), "not bit-identical"
print("BITIDENTICAL", len(data))
`, path, dumpPath], { encoding: 'utf8', cwd: trainingDir });
  assert.match(out, new RegExp(`BITIDENTICAL ${n}`));
});

// ------------------------------------------------------------------- schema v2
//
// A v2 shard is a v1 shard with three floats after `z` and a sidecar beside it.
// The checks below are all about the two ways that can go wrong quietly: a
// version and a stateLen that disagree (two readers, two strides, no error), and
// a sidecar that describes a different corpus than the shard it sits next to
// (every record then reading its neighbour's window).

const STATE_FIELDS = { ...FIELDS, stateLen: SHARD_STATE_FIELDS };
const V2_RECORD_FLOATS = RECORD_FLOATS + SHARD_STATE_FIELDS;

/** The same records as `makeRecords`, re-laid at the v2 stride with state columns. */
function makeV2Records(n) {
  const v1 = makeRecords(n);
  const out = new Float32Array(n * V2_RECORD_FLOATS);
  for (let i = 0; i < n; i += 1) {
    out.set(v1.subarray(i * RECORD_FLOATS, (i + 1) * RECORD_FLOATS), i * V2_RECORD_FLOATS);
    out[i * V2_RECORD_FLOATS + RECORD_FLOATS] = i;              // ply
    out[i * V2_RECORD_FLOATS + RECORD_FLOATS + 1] = i % 2 ? 1 : 0; // historyStartPly
    out[i * V2_RECORD_FLOATS + RECORD_FLOATS + 2] = i % 3 === 0 ? 2 : 1; // windowLen
  }
  return { v1, v2: out };
}

await check('a v2 shard is a v1 shard with three columns after it', () => {
  const n = 11;
  const { v1, v2 } = makeV2Records(n);
  const one = join(dir, 'v1.bin');
  const two = join(dir, 'v2.bin');
  writeShard(one, v1, n, FIELDS);
  writeShard(two, v2, n, STATE_FIELDS);

  const h1 = readShardHeader(readFileSync(one), statSync(one).size, 'v1');
  const h2 = readShardHeader(readFileSync(two), statSync(two).size, 'v2');
  assert.equal(h1.version, SHARD_VERSION);
  assert.equal(h1.stateLen, 0);
  assert.equal(h1.recordFloats, RECORD_FLOATS);
  assert.equal(h2.version, SHARD_VERSION_STATE);
  assert.equal(h2.stateLen, SHARD_STATE_FIELDS);
  assert.equal(h2.recordFloats, V2_RECORD_FLOATS);

  // The prefix claim, on bytes.
  const b1 = readFileSync(one).subarray(SHARD_HEADER_BYTES);
  const b2 = readFileSync(two).subarray(SHARD_HEADER_BYTES);
  for (let i = 0; i < n; i += 1) {
    assert.ok(
      b1.subarray(i * RECORD_FLOATS * 4, (i + 1) * RECORD_FLOATS * 4)
        .equals(b2.subarray(i * V2_RECORD_FLOATS * 4, i * V2_RECORD_FLOATS * 4 + RECORD_FLOATS * 4)),
      `record ${i}: the v1 prefix of the v2 shard is not the v1 record`);
  }
});

await check('version and stateLen cannot disagree', () => {
  const n = 4;
  const { v2 } = makeV2Records(n);
  const path = join(dir, 'v2-tamper.bin');
  writeShard(path, v2, n, STATE_FIELDS);
  const good = readFileSync(path);

  const tamper = (offset, value) => {
    const copy = Buffer.from(good);
    copy.writeUInt32LE(value, offset);
    return copy;
  };
  // v2 header, no state columns claimed.
  assert.throws(() => readShardHeader(tamper(44, 0), null, 's'), /stateLen 0, expected 3/);
  // v1 header, state columns claimed.
  const asV1 = Buffer.from(good);
  asV1.writeUInt32LE(SHARD_VERSION, 8);
  assert.throws(() => readShardHeader(asV1, null, 's'), /v1 shard carries no state columns/);
  // Some other number entirely.
  assert.throws(() => readShardHeader(tamper(8, 9), null, 's'), /format version 9/);
});

await check('a v2-only field read on a v1 shard is a NAMED error', () => {
  const n = 3;
  const { v1, v2 } = makeV2Records(n);
  const one = join(dir, 'named-v1.bin');
  const two = join(dir, 'named-v2.bin');
  writeShard(one, v1, n, FIELDS);
  writeShard(two, v2, n, STATE_FIELDS);

  const h2 = readShardHeader(readFileSync(two), statSync(two).size, 'v2');
  const columns = stateColumns(h2, 'v2');
  assert.deepEqual(columns, {
    ply: RECORD_FLOATS, historyStartPly: RECORD_FLOATS + 1, windowLen: RECORD_FLOATS + 2
  });

  const h1 = readShardHeader(readFileSync(one), statSync(one).size, 'v1');
  // The whole point: not `undefined`, not a float read at the wrong offset.
  assert.throws(() => stateColumns(h1, 'v1'), (error) => {
    assert.ok(error instanceof ShardVersionError, `got ${error.name}`);
    assert.match(error.message, /version 1 shard, which does not have one/);
    assert.match(error.message, /ply, historyStartPly, windowLen/);
    return true;
  });
});

await check('the sidecar round-trips and is checked against the shard', () => {
  const lens = [1, 2, 1, 3];
  const entries = Uint32Array.from([
    0x00101, 1,
    0x00102, 1, 0x10203, 2,
    0x00104, 1,
    0x00105, 1, 0x10206, 1, 0x00307, 2
  ]);
  const path = join(dir, 'shard-side.bin.repwin');
  const bytes = writeRepWindow(path, lens, entries);
  assert.equal(bytes, statSync(path).size);
  assert.equal(bytes, 32 + (lens.length + 1) * 4 + 7 * 8);

  const windows = readRepWindow(path, lens.length);
  assert.deepEqual(windows, [
    [[0x00101, 1]],
    [[0x00102, 1], [0x10203, 2]],
    [[0x00104, 1]],
    [[0x00105, 1], [0x10206, 1], [0x00307, 2]]
  ]);

  // The one corruption that would otherwise read as a valid file.
  assert.throws(() => readRepWindow(path, lens.length + 1),
    /describes 4 records, the shard has 5/);

  // Truncation and magic, like the shard itself.
  const good = readFileSync(path);
  const short = join(dir, 'short.repwin');
  writeFileSync(short, good.subarray(0, good.length - 8));
  assert.throws(() => readRepWindow(short, lens.length), /truncated or mis-shaped/);
  const badMagic = join(dir, 'magic.repwin');
  const copy = Buffer.from(good);
  copy.write('NOTAWIN\0', 0, 'latin1');
  writeFileSync(badMagic, copy);
  assert.throws(() => readRepWindow(badMagic, lens.length), /bad magic/);

  // A zero-length window is refused at write time: every record's own position
  // is in its own window, so a window of nothing is not a shorter window, it is
  // a wrong one.
  assert.throws(() => writeRepWindow(join(dir, 'zero.repwin'), [1, 0], entries),
    /length 0 is not a positive integer/);
  // Lengths and entries that do not agree.
  assert.throws(() => writeRepWindow(join(dir, 'mismatch.repwin'), [1, 1], entries),
    /the lengths imply 4 for 2 entries/);
});

await check('the sidecar name cannot be mistaken for a shard', () => {
  // `shard-*.bin` globs and `endsWith('.bin')` filters decide the shard count in
  // the orchestrator and in shardstat; a sidecar those pick up is a shard count
  // that is silently wrong.
  const name = repWindowPath('shard-0000.bin');
  assert.equal(name, `shard-0000.bin${REPWIN_EXT}`);
  assert.ok(!name.endsWith('.bin'), `${name} would be globbed as a shard`);
  assert.ok(!/^shard-\d+\.bin$/.test(name.split('/').pop()));
});

await check('the shard worker writes at the layout stride, not a hardcoded one', async () => {
  // `writeShardFile` is the worker's choke point and the only place the ENGINE's
  // layout meets the on-disk format. Driven here with a synthetic layout rather
  // than through the wasm, so the stride and the version dispatch are covered on
  // this side of the boundary too -- the engine repo covers what the engine
  // emits, and neither test sees the other's half.
  const { writeShardFile } = await import('./batched-selfplay.mjs');
  const n = 7;
  const { v2 } = makeV2Records(n);
  const layout = {
    features: FEATURE_LEN, policy: POLICY_SIZE, recordFloats: V2_RECORD_FLOATS,
    metaFields: 4, stateFields: SHARD_STATE_FIELDS, windowFields: 2, recordVersion: 2
  };
  // One window entry per record, so `windowLen` must read 1 everywhere -- which
  // it does only if the writer walks the records at the ENGINE's stride. At the
  // v1 stride it reads a feature-plane value instead, and `writeRepWindow`
  // refuses a non-integer length rather than writing a file nobody can slice.
  for (let i = 0; i < n; i += 1) v2[i * V2_RECORD_FLOATS + RECORD_FLOATS + 2] = 1;
  const window = Uint32Array.from(
    Array.from({ length: n }, (_, i) => [0x00100 + i, 1]).flat());
  const path = join(dir, 'worker.bin');
  writeShardFile(path, v2, n, layout, window);

  const h = readShardHeader(readFileSync(path), statSync(path).size, path);
  assert.equal(h.version, SHARD_VERSION_STATE);
  assert.equal(h.recordFloats, V2_RECORD_FLOATS);
  const windows = readRepWindow(repWindowPath(path), n);
  assert.equal(windows.length, n);
  for (let i = 0; i < n; i += 1) assert.deepEqual(windows[i], [[0x00100 + i, 1]]);

  // An engine whose layout does not add up is refused rather than written.
  assert.throws(
    () => writeShardFile(join(dir, 'bogus.bin'), v2, n, { ...layout, recordFloats: 999 }, window),
    /unexpected record layout/);
  // And a state width this writer does not know: the header would describe a
  // shape the reader will not find. `recordFloats` moves with it, so the layout
  // is self-consistent and only the WIDTH is unfamiliar -- otherwise this case
  // would be caught by the sum check above and prove nothing about the second.
  assert.throws(
    () => writeShardFile(join(dir, 'bogus2.bin'), v2, n,
      { ...layout, stateFields: 5, recordFloats: RECORD_FLOATS + 5 }, window),
    /this writer knows 3/);
});

await check('a v1 engine still writes a v1 shard, and says so', async () => {
  // THE MISSING HALF. Everything above tests the v2 layout and two refusals; the
  // combination that actually happens on a cluster is a v1 ENGINE, because the
  // staged wasm is a file at a path and can be restaged from the wrong branch.
  // Verified empirically against an engine built from origin/main: this writer
  // produced a valid v1 shard with no sidecar and exited 0. That is CORRECT
  // behaviour and it is also how a generation leg quietly produces the corpus
  // the whole pivot exists to prevent, which is why `assertRecordVersion` exists
  // and why this case pins both halves.
  const { writeShardFile, assertRecordVersion } = await import('./batched-selfplay.mjs');
  const n = 6;
  const v1 = makeRecords(n);
  // An engine that predates the schema reports no `stateFields` and no
  // `recordVersion` at all -- absent keys, not zeroes.
  const v1Layout = {
    features: FEATURE_LEN, policy: POLICY_SIZE, recordFloats: RECORD_FLOATS, metaFields: 4
  };
  const path = join(dir, 'v1engine.bin');
  writeShardFile(path, v1, n, v1Layout, new Uint32Array(0));
  const h = readShardHeader(readFileSync(path), statSync(path).size, path);
  assert.equal(h.version, SHARD_VERSION);
  assert.equal(h.stateLen, 0);
  assert.equal(h.recordFloats, RECORD_FLOATS);
  // No sidecar, and none expected: a v1 shard has no window to put in one.
  assert.equal(existsSync(repWindowPath(path)), false,
    'a v1 shard must not get a repetition-window sidecar');
  // And the v2-only accessor still refuses it by name.
  assert.throws(() => stateColumns(h, 'v1engine'), ShardVersionError);

  // The refusal that turns "correct but wrong for this run" into a stop.
  assert.throws(() => assertRecordVersion(v1Layout, '2'),
    /staged engine emits record version 1, this run requires 2/);
  assert.throws(() => assertRecordVersion(v1Layout, '2'), /Restage the engine/);
  // Unset means the loop's setting: whatever the engine emits.
  assertRecordVersion(v1Layout, '');
  // A v2 engine under a v2 requirement passes; under no requirement, also passes.
  const v2Layout = {
    features: FEATURE_LEN, policy: POLICY_SIZE, recordFloats: V2_RECORD_FLOATS,
    metaFields: 4, stateFields: SHARD_STATE_FIELDS, windowFields: 2, recordVersion: 2
  };
  assertRecordVersion(v2Layout, '2');
  assertRecordVersion(v2Layout, '');
  // Both directions of mismatch, and they are different problems: an engine
  // OLDER than the run asked for silently writes the wrong corpus, an engine
  // NEWER than it has columns nothing here knows how to read.
  assert.throws(() => assertRecordVersion(v2Layout, '3'), /emits record version 2, this run requires 3/);
  assert.throws(() => assertRecordVersion(v2Layout, '1'), /NEWER than this run asked for/);
  assert.throws(() => assertRecordVersion(v2Layout, 'yes'), /is not a record version/);
});

await check('the target-smoothing floor walks records at the v2 stride', () => {
  // TARGET_SMOOTH is read from the environment at module load, so this needs a
  // fresh process rather than a flag. Worth the subprocess: `smoothRecords` is
  // the one place that rewrites a record's policy block in place, and at the v1
  // stride on a v2 shard it rewrites 209 floats starting three columns into the
  // wrong record -- corrupting features, not targets, and silently.
  const n = 5;
  const { v2 } = makeV2Records(n);
  const raw = join(dir, 'smooth-in.json');
  writeFileSync(raw, JSON.stringify(Array.from(v2)));
  const out = execFileSync(process.execPath, ['--input-type=module', '-e', `
    import { readFileSync } from 'node:fs';
    const { writeShardFile } = await import('${join(process.cwd(), 'distributed/batched-selfplay.mjs')}');
    const records = Float32Array.from(JSON.parse(readFileSync(process.argv[1], 'utf8')));
    const before = records.slice();
    const layout = { features: ${FEATURE_LEN}, policy: ${POLICY_SIZE},
      recordFloats: ${V2_RECORD_FLOATS}, metaFields: 4, stateFields: ${SHARD_STATE_FIELDS},
      windowFields: 2, recordVersion: 2 };
    for (let i = 0; i < ${n}; i += 1) records[i * ${V2_RECORD_FLOATS} + ${RECORD_FLOATS} + 2] = 1;
    const window = Uint32Array.from(Array.from({ length: ${n} }, (_, i) => [256 + i, 1]).flat());
    writeShardFile(process.argv[2], records, ${n}, layout, window);
    // The FEATURES must be untouched -- smoothing writes to the policy block and
    // nothing else. At the wrong stride it lands in a neighbour's features.
    let moved = 0;
    for (let i = 0; i < ${n}; i += 1) {
      const base = i * ${V2_RECORD_FLOATS};
      for (let j = 0; j < ${FEATURE_LEN}; j += 1) {
        if (records[base + j] !== before[base + j]) moved += 1;
      }
    }
    if (moved !== 0) throw new Error(\`smoothing moved \${moved} feature float(s)\`);
    // And it must have actually run, or this proves nothing.
    let changed = 0;
    for (let i = 0; i < ${n}; i += 1) {
      const t = i * ${V2_RECORD_FLOATS} + ${FEATURE_LEN};
      for (let c = 0; c < ${POLICY_SIZE}; c += 1) if (records[t + c] !== before[t + c]) changed += 1;
    }
    if (changed === 0) throw new Error('smoothing did not run');
    console.log('SMOOTHOK', changed);
  `, raw, join(dir, 'smooth-out.bin')],
  { encoding: 'utf8', env: { ...process.env, TARGET_SMOOTH: '0.05' } });
  assert.match(out, /SMOOTHOK \d+/);
});

await check('a v2 shard loads in train.py at the right stride', () => {
  const n = 9;
  const { v1, v2 } = makeV2Records(n);
  const one = join(dir, 'cross-v1.bin');
  const two = join(dir, 'cross-v2.bin');
  writeShard(one, v1, n, FIELDS);
  writeShard(two, v2, n, STATE_FIELDS);

  const python = process.env.QZ_PYTHON || 'python3';
  const out = execFileSync(python, ['-c', `
import sys
import numpy as np
import train
one = train.load_shards([sys.argv[1]])
two = train.load_shards([sys.argv[2]])
h1 = train._bin_header(__import__("pathlib").Path(sys.argv[1]))
h2 = train._bin_header(__import__("pathlib").Path(sys.argv[2]))
assert (h1["version"], h1["stateLen"]) == (1, 0), h1
assert (h2["version"], h2["stateLen"]) == (2, 3), h2
for name in ("features", "policy", "mask", "z"):
    a, b = getattr(one, name).numpy(), getattr(two, name).numpy()
    assert np.array_equal(a, b), f"{name} differs between a v1 shard and the same records as v2"
print("V2OK", len(two))
`, one, two], { encoding: 'utf8', cwd: trainingDir });
  assert.match(out, new RegExp(`V2OK ${n}`));
});

rmSync(dir, { recursive: true, force: true });
console.log(failures ? `\n${failures} check(s) FAILED` : '\nall shard-format checks passed');
process.exit(failures ? 1 : 0);
