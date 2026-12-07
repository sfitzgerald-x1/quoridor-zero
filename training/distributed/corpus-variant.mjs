#!/usr/bin/env node
// Rewrite a v2 corpus's TARGETS without re-running any search.
//
//   node distributed/corpus-variant.mjs --in DIR --out DIR [--value-blend A] [--policy-temperature T]
//        [--policy-smooth E] [--list OUT.txt]
//
// Every experiment this week that moved strength changed one column of the training
// record -- the learning rate, the policy target, the value target -- on the SAME
// positions. Regenerating or relabelling a corpus costs hours of GPU; rewriting its
// targets costs seconds on the shared volume and keeps the positions bit-identical, which is
// what makes the comparison clean. This tool is the "one column changed" primitive:
//
//   --value-blend A           z := (1-A) * z + A * rootValue, rootValue read from the
//                             .rootvalue.f32 sidecar reanalyse.mjs writes beside each
//                             shard. A=0 is the outcome (the loop's target), A=1 is the
//                             search's root value. Sign agreement between the two is
//                             only 74.9% (FOOTPRINT 2026-08-16), so this is not a small
//                             change. The trainer must be told `softValue: true`, or it
//                             hard-rejects any z outside {-1, 0, +1} -- deliberately.
//   --policy-temperature T    p := normalise(p ** (1/T)) over the legal mask. T<1
//                             sharpens, T>1 softens. Production targets sit at entropy
//                             ~0.32; the distillation corpus at ~0.86 (same net, same
//                             sims -- open anomaly #2). This is how the two are
//                             compared without generating anything.
//   --policy-smooth E         p := (1-E) * p + E * uniform(legal). Label smoothing over
//                             the legal moves only; never puts mass on an illegal move.
//
// Invariants enforced on every record, and the run aborts on the first violation
// rather than writing a corpus that "looks fine": targets stay inside the legal mask,
// sum to 1 within 1e-5, are finite and non-negative; z stays in [-1, 1]; features,
// mask, and the v2 state columns are copied through byte-for-byte. The .repwin
// sidecar is copied unchanged (training never reads it; reanalyse does). The output
// records a manifest naming every transform, so a variant corpus can never be mistaken
// for a source corpus.
import { readFileSync, writeFileSync, mkdirSync, existsSync, readdirSync, copyFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { SHARD_MAGIC, SHARD_HEADER_BYTES } from './shard-format.mjs';

const argv = process.argv.slice(2);
const arg = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : d; };
const has = (k) => argv.includes(`--${k}`);
const IN = arg('in'); const OUT = arg('out');
if (!IN || !OUT) { console.error('usage: --in DIR --out DIR [--value-blend A] [--policy-temperature T] [--policy-smooth E] [--list FILE]'); process.exit(2); }
const BLEND = has('value-blend') ? Number(arg('value-blend')) : null;
const TEMP = has('policy-temperature') ? Number(arg('policy-temperature')) : null;
const SMOOTH = has('policy-smooth') ? Number(arg('policy-smooth')) : null;
const LIST = arg('list', null);
for (const [name, v, lo, hi] of [['value-blend', BLEND, 0, 1], ['policy-temperature', TEMP, 1e-3, 100], ['policy-smooth', SMOOTH, 0, 1]]) {
  if (v !== null && !(Number.isFinite(v) && v >= lo && v <= hi)) { console.error(`--${name} must be in [${lo}, ${hi}], got ${v}`); process.exit(2); }
}
if (BLEND === null && TEMP === null && SMOOTH === null) { console.error('no transform requested; refusing to write an identical corpus under a new name'); process.exit(2); }

function readHeader(buf, path) {
  if (buf.toString('latin1', 0, 8) !== SHARD_MAGIC) throw new Error(`${path}: bad magic`);
  const h = {
    version: buf.readUInt32LE(8), headerBytes: buf.readUInt32LE(12), count: buf.readUInt32LE(16),
    featureLen: buf.readUInt32LE(20), policyLen: buf.readUInt32LE(24), maskLen: buf.readUInt32LE(28),
    zLen: buf.readUInt32LE(32), recordFloats: buf.readUInt32LE(36), dtype: buf.readUInt32LE(40), stateLen: buf.readUInt32LE(44),
  };
  if (h.headerBytes !== SHARD_HEADER_BYTES) throw new Error(`${path}: header ${h.headerBytes} != ${SHARD_HEADER_BYTES}`);
  if (h.version !== 2) throw new Error(`${path}: version ${h.version}; this tool rewrites v2 corpora only (v1 has no state and no rootvalue sidecar)`);
  if (h.recordFloats !== h.featureLen + h.policyLen + h.maskLen + h.zLen + h.stateLen) throw new Error(`${path}: recordFloats inconsistent`);
  if (buf.length !== SHARD_HEADER_BYTES + h.count * h.recordFloats * 4) throw new Error(`${path}: size ${buf.length} != header says ${SHARD_HEADER_BYTES + h.count * h.recordFloats * 4}`);
  return h;
}

mkdirSync(OUT, { recursive: true });
const shards = readdirSync(IN).filter((f) => /^shard-\d+\.bin$/.test(f)).sort();
if (shards.length === 0) { console.error(`${IN}: no shard-NNNN.bin files`); process.exit(2); }
let records = 0; const stats = { zAbsBefore: 0, zAbsAfter: 0, entBefore: 0, entAfter: 0, top1Before: 0, top1After: 0, argmaxFlips: 0 };
const ent = (p, n) => { let h = 0; for (let i = 0; i < n; i++) if (p[i] > 0) h -= p[i] * Math.log(p[i]); return h; };
const argmax = (p, n) => { let b = 0; for (let i = 1; i < n; i++) if (p[i] > p[b]) b = i; return b; };

for (const f of shards) {
  const inPath = join(IN, f); const buf = readFileSync(inPath); const h = readHeader(buf, inPath);
  const out = Buffer.from(buf);                       // copy everything, then overwrite targets in place
  const F = h.featureLen, P = h.policyLen, M = h.maskLen, R = h.recordFloats;
  let rv = null;
  if (BLEND !== null) {
    const side = `${inPath}.rootvalue.f32`;
    if (!existsSync(side)) throw new Error(`${side}: missing; --value-blend needs the reanalyse rootvalue sidecar`);
    const rb = readFileSync(side);
    if (rb.length !== h.count * 4) throw new Error(`${side}: ${rb.length} bytes for ${h.count} records`);
    rv = new Float32Array(rb.buffer, rb.byteOffset, h.count);
  }
  for (let i = 0; i < h.count; i++) {
    const base = SHARD_HEADER_BYTES + i * R * 4;
    const pol = new Float32Array(P), mask = new Float32Array(M);
    for (let j = 0; j < P; j++) pol[j] = out.readFloatLE(base + (F + j) * 4);
    for (let j = 0; j < M; j++) mask[j] = out.readFloatLE(base + (F + P + j) * 4);
    const zOff = base + (F + P + M) * 4;
    const z0 = out.readFloatLE(zOff);
    // --- policy ---
    stats.entBefore += ent(pol, P); stats.top1Before += Math.max(...pol); const a0 = argmax(pol, P);
    let np = pol;
    if (TEMP !== null || SMOOTH !== null) {
      np = new Float32Array(P); let legal = 0;
      for (let j = 0; j < P; j++) if (mask[j] > 0.5) legal++;
      if (legal === 0) throw new Error(`${inPath} record ${i}: empty legal mask`);
      let s = 0;
      for (let j = 0; j < P; j++) {
        if (mask[j] <= 0.5) { np[j] = 0; continue; }
        let v = pol[j];
        if (TEMP !== null) v = v > 0 ? Math.pow(v, 1 / TEMP) : 0;
        np[j] = v; s += v;
      }
      if (!(s > 0)) throw new Error(`${inPath} record ${i}: target vanished under temperature ${TEMP}`);
      for (let j = 0; j < P; j++) np[j] /= s;
      if (SMOOTH !== null) { const u = 1 / legal; for (let j = 0; j < P; j++) if (mask[j] > 0.5) np[j] = (1 - SMOOTH) * np[j] + SMOOTH * u; }
      let s2 = 0; for (let j = 0; j < P; j++) { if (!Number.isFinite(np[j]) || np[j] < 0) throw new Error(`${inPath} record ${i}: bad target`); if (mask[j] <= 0.5 && np[j] !== 0) throw new Error(`${inPath} record ${i}: mass on an illegal move`); s2 += np[j]; }
      if (Math.abs(s2 - 1) > 1e-5) throw new Error(`${inPath} record ${i}: target sums to ${s2}`);
      for (let j = 0; j < P; j++) out.writeFloatLE(np[j], base + (F + j) * 4);
    }
    stats.entAfter += ent(np, P); stats.top1After += Math.max(...np); if (argmax(np, P) !== a0) stats.argmaxFlips++;
    // --- value ---
    stats.zAbsBefore += Math.abs(z0);
    let z1 = z0;
    if (BLEND !== null) {
      const r = rv[i];
      if (!(r >= -1 && r <= 1)) throw new Error(`${inPath} record ${i}: rootValue ${r} out of range`);
      z1 = (1 - BLEND) * z0 + BLEND * r;
      if (!(z1 >= -1 && z1 <= 1)) throw new Error(`${inPath} record ${i}: blended z ${z1} out of range`);
      out.writeFloatLE(z1, zOff);
    }
    stats.zAbsAfter += Math.abs(z1);
  }
  writeFileSync(join(OUT, f), out);
  const rep = `${inPath}.repwin`; if (existsSync(rep)) copyFileSync(rep, join(OUT, `${f}.repwin`));
  records += h.count;
}
const n = records;
const manifest = {
  tool: 'corpus-variant.mjs', source: IN, writtenAt: new Date().toISOString(), shards: shards.length, records: n,
  transforms: { valueBlend: BLEND, policyTemperature: TEMP, policySmooth: SMOOTH },
  before: { meanAbsZ: stats.zAbsBefore / n, meanTargetEntropy: stats.entBefore / n, meanTop1: stats.top1Before / n },
  after:  { meanAbsZ: stats.zAbsAfter / n,  meanTargetEntropy: stats.entAfter / n,  meanTop1: stats.top1After / n },
  argmaxFlipFraction: stats.argmaxFlips / n,
};
writeFileSync(join(OUT, 'VARIANT.json'), JSON.stringify(manifest, null, 2) + '\n');
// ABSOLUTE paths: the trainer that reads this list runs in a different worker with a
// different cwd. A relative list trained nothing and said so only at open() time.
if (LIST) writeFileSync(LIST, shards.map((f) => resolve(join(OUT, f))).join('\n') + '\n');
console.log(JSON.stringify(manifest));
