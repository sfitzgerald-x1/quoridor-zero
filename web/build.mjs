// Build the play page into dist/. Node only: no Rust, no Python.
//   npm ci && npm run build
// Options, all empty unless given (npm run build -- --base /games/quoridor/ ...):
//   --base /some/path/      the path the page will be served under (default /): it is built into that folder of dist/
//   --canonical URL         the page's own address, written as its canonical link and og:url
//   --site-name TEXT        written as og:site_name
//   --back-href URL --back-text TEXT   a link above the title, back to wherever the page is linked from
//   --body-end FILE         a file of HTML put in just before </body>, as it is (a host's own script, say)
//   --results URL           the address of a board of results: the page reads URL/board and sends a finished game to
//                           URL/games. With none, the page has no such board, asks for nothing and sends nothing.
// It copies the page (src/), the rules engine and search (../js, ../scripts/net-guard.mjs, engine/), ONNX Runtime
// Web (from node_modules), and the network: the published weights.bin, fetched from Hugging Face, checked against
// its published sha256, and written as half floats. manifest.json lists what the page loads, with checksums.
// The build stops if a committed built file (the search engine, the graph) is not the one its record names.
// Every file the host may keep in a visitor's cache for long is written under a name that carries a checksum
// of its contents, so a new build is never met by an old file under the same name.
import { createHash } from 'node:crypto';
import { copyFileSync, cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { fillHeaders, fillPage, readOptions } from './page.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url)), REPO = path.resolve(HERE, '..');

// ---- the options (page.mjs reads and checks them)
const OPTIONS = readOptions(process.argv.slice(2)), BASE = OPTIONS.base;
const BODY_END = OPTIONS['body-end'] ? readFileSync(path.resolve(OPTIONS['body-end']), 'utf8').trim() : '';   // a missing file stops the build here

// The page is built into dist/ under its base path, so that dist/ can be served as it is: a host maps a
// request's path straight onto the files. With the default base the page is dist/ itself.
const ROOT = path.join(HERE, 'dist'), DIST = path.join(ROOT, ...BASE.split('/').filter(Boolean)), CACHE = path.join(HERE, '.cache'), ORT = path.join(HERE, 'node_modules/onnxruntime-web');
const WEIGHTS = {
  url: 'https://huggingface.co/scottfitz/quoridor-zero-v1/resolve/main/weights.bin',
  bytes: 17799824,
  sha256: '079b00a98bba1d904755507a2d7b694e0825a55eb7e621b06e7e1f0309c9b198',       // the published weights.manifest.json's blobSha256
  halfSha256: 'c4bb5a3d2eb9bad907e60eaac2fec8c6f7d6fd993d6f53acdf9e00f30367c11c'                                                            // of the half-float file this build writes
};
const GRAPH_SHA256 = '7f065ea34e5af0d8f2119dc7947ae43fb81384ea71c181ee4bfffb0095191145';   // of model/quoridor-zero-v1.onnx, as model/build_graph.py writes it
// notices/ONNXRUNTIME-ThirdPartyNotices.txt is ThirdPartyNotices.txt at this version's tag of github.com/microsoft/onnxruntime
// (the npm package does not carry it). It goes out with the page, and must be the file for the version installed.
const ORT_NOTICES = { version: '1.31.1', sha256: '143764b952fdb1a7c69ce653bfba74a7744d6a8a573bfb73e235fba356c83de3' };
const LIMIT = 25 * 1024 * 1024;            // some hosts refuse a single file larger than this
const sha = (b) => createHash('sha256').update(b).digest('hex');
const out = (rel) => { const p = path.join(DIST, rel); mkdirSync(path.dirname(p), { recursive: true }); return p; };
const put = (from, rel) => { copyFileSync(from, out(rel)); const b = readFileSync(from); return { file: `./${rel}`, bytes: b.length, sha256: sha(b) }; };
// name.ext -> name.<the first 12 hex digits of the checksum>.ext
const named = (rel, digest) => rel.replace(/(\.[^./]+)$/, `.${digest.slice(0, 12)}$1`);
const must = (label, got, want) => { if (got !== want) throw new Error(`${label}: sha256 is ${got}, but its record says ${want}`); };
// A file over the ceiling goes up in equal parts, which the page joins; the manifest carries the whole file's checksum.
const putWhole = (from, rel) => {
  const b = readFileSync(from), n = Math.ceil(b.length / LIMIT), size = Math.ceil(b.length / n), parts = [];
  for (let i = 0; i < n; i += 1) {
    const name = n === 1 ? rel : rel.replace(/\.wasm$/, `.${i + 1}of${n}.wasm`), piece = b.subarray(i * size, Math.min(b.length, (i + 1) * size));
    writeFileSync(out(name), piece); parts.push({ file: `./${name}`, bytes: piece.length });
  }
  return { bytes: b.length, sha256: sha(b), parts };
};

// float32 -> IEEE half, round to nearest, ties to even (what numpy's astype('<f2') does)
function toHalf(f32) {
  const bits = new Uint32Array(f32.buffer, f32.byteOffset, f32.length), h = new Uint16Array(f32.length);
  for (let i = 0; i < bits.length; i += 1) {
    const x = bits[i], sign = (x >>> 16) & 0x8000, exp = (x >>> 23) & 0xff; let man = x & 0x7fffff;
    if (exp === 255) { h[i] = sign | 0x7c00 | (man ? 0x200 : 0); continue; }
    const e = exp - 112;                                   // the half's biased exponent
    if (e >= 31) { h[i] = sign | 0x7c00; continue; }
    if (e <= 0) {                                          // subnormal half, or zero
      if (e < -10 || exp === 0) { h[i] = sign; continue; }
      man |= 0x800000; const shift = 14 - e; let v = man >>> shift; const rem = man & ((1 << shift) - 1), half = 1 << (shift - 1);
      if (rem > half || (rem === half && (v & 1))) v += 1;
      h[i] = sign | v; continue;
    }
    let v = (e << 10) | (man >>> 13); const rem = man & 0x1fff;
    if (rem > 0x1000 || (rem === 0x1000 && (v & 1))) v += 1;   // a carry runs into the exponent, as it should
    h[i] = sign | v;
  }
  return Buffer.from(h.buffer);
}

async function publishedWeights() {
  const cached = path.join(CACHE, 'weights.bin');
  if (existsSync(cached)) { const b = readFileSync(cached); if (sha(b) === WEIGHTS.sha256) return b; }
  console.log(`fetching ${WEIGHTS.url}`);
  const r = await fetch(WEIGHTS.url);
  if (!r.ok) throw new Error(`weights: HTTP ${r.status}`);
  const b = Buffer.from(await r.arrayBuffer());
  if (b.length !== WEIGHTS.bytes || sha(b) !== WEIGHTS.sha256) throw new Error('weights.bin is not the published file (size or sha256 differs)');
  mkdirSync(CACHE, { recursive: true }); writeFileSync(cached, b);
  return b;
}

rmSync(ROOT, { recursive: true, force: true });
cpSync(path.join(HERE, 'src'), DIST, { recursive: true });

// The page, with what the options add (page.mjs), and the headers file, for hosts that read one (see
// README.md): its rules are written for the base path, and it goes at the top of what is served.
writeFileSync(path.join(DIST, 'index.html'), fillPage(readFileSync(path.join(HERE, 'src/index.html'), 'utf8'), OPTIONS, BODY_END));
rmSync(path.join(DIST, '_headers'));
writeFileSync(path.join(ROOT, '_headers'), fillHeaders(readFileSync(path.join(HERE, 'src/_headers'), 'utf8'), BASE));

// The committed search engine must be the one engine/BUILT.json records (npm run engine writes both).
const built = JSON.parse(readFileSync(path.join(HERE, 'engine/BUILT.json'), 'utf8'));
for (const [name, digest] of Object.entries(built.files)) must(`engine/${name}`, sha(readFileSync(path.join(HERE, 'engine', name))), digest);
must('model/quoridor-zero-v1.onnx', sha(readFileSync(path.join(HERE, 'model/quoridor-zero-v1.onnx'))), GRAPH_SHA256);

const engine = [
  put(path.join(HERE, 'engine/normal-duel-wasm.mjs'), 'engine/normal-duel-wasm.mjs'),
  put(path.join(HERE, 'engine/normal-duel-wasm_bg.wasm'), 'engine/normal-duel-wasm_bg.wasm'),
  put(path.join(REPO, 'js/normal-duel-engine.mjs'), 'engine/normal-duel-engine.mjs'),
  put(path.join(REPO, 'js/normal-duel-root-width.mjs'), 'engine/normal-duel-root-width.mjs'),
  put(path.join(REPO, 'scripts/net-guard.mjs'), 'engine/net-guard.mjs')
];

// Three builds of the same runtime: processor only; graphics processor where the browser can suspend WebAssembly
// (JSPI); graphics processor anywhere else (larger, and over the ceiling, so it goes up in two parts).
// The runtime finds its own glue files by fixed names, so the checksum goes in the folder's name instead:
// ort/<version>-<checksum of every file copied and of how they are cut>/.
const ortVersion = JSON.parse(readFileSync(path.join(ORT, 'package.json'), 'utf8')).version;
const RUNTIMES = {
  wasm: ['ort.wasm.min.mjs', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'],
  webgpuJspi: ['ort.jspi.min.mjs', 'ort-wasm-simd-threaded.jspi.mjs', 'ort-wasm-simd-threaded.jspi.wasm'],
  webgpu: ['ort.webgpu.min.mjs', 'ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm']
};
if (ortVersion !== ORT_NOTICES.version) throw new Error(`notices/ONNXRUNTIME-ThirdPartyNotices.txt is for onnxruntime-web ${ORT_NOTICES.version}, but ${ortVersion} is installed: replace it with that version's file and update ORT_NOTICES`);
must('notices/ONNXRUNTIME-ThirdPartyNotices.txt', sha(readFileSync(path.join(HERE, 'notices/ONNXRUNTIME-ThirdPartyNotices.txt'))), ORT_NOTICES.sha256);
put(path.join(HERE, 'notices/ONNXRUNTIME-ThirdPartyNotices.txt'), 'notices/ONNXRUNTIME-ThirdPartyNotices.txt');
const ortDir = `ort/${ortVersion}-${sha(Object.values(RUNTIMES).flat().sort().map((f) => `${f} ${sha(readFileSync(path.join(ORT, 'dist', f)))}\n`).join('') + `limit ${LIMIT}\n`).slice(0, 12)}`;
const rt = ([module, glue, wasm]) => { put(path.join(ORT, 'dist', module), `${ortDir}/${module}`); put(path.join(ORT, 'dist', glue), `${ortDir}/${glue}`); return { module: `./${ortDir}/${module}`, dir: `./${ortDir}/`, wasm: putWhole(path.join(ORT, 'dist', wasm), `${ortDir}/${wasm}`) }; };
const runtime = { name: 'onnxruntime-web', version: ortVersion, wasm: rt(RUNTIMES.wasm), webgpuJspi: rt(RUNTIMES.webgpuJspi), webgpu: rt(RUNTIMES.webgpu) };

const f32bytes = await publishedWeights();
const half = toHalf(new Float32Array(f32bytes.buffer, f32bytes.byteOffset, f32bytes.length / 4));
if (sha(half) !== WEIGHTS.halfSha256) throw new Error(`the half-float weights came out differently (sha256 ${sha(half)})`);
const weightsFile = named('model/weights.f16.bin', sha(half));
writeFileSync(out(weightsFile), half);
const graph = put(path.join(HERE, 'model/quoridor-zero-v1.onnx'), named('model/quoridor-zero-v1.onnx', GRAPH_SHA256));
const selfTest = JSON.parse(readFileSync(path.join(HERE, 'model/selftest.json'), 'utf8'));

const manifest = {
  model: { name: 'quoridor-zero-v1', graph, weights: { file: `./${weightsFile}`, bytes: half.length, sha256: sha(half), encoding: 'float16', external: 'weights.bin' }, selfTest },
  runtime,
  search: { gpuBatch: 8 }
};
writeFileSync(out('manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
console.log(`dist${BASE} built: onnxruntime-web ${ortVersion}, weights ${half.length} bytes, engine ${engine.reduce((a, e) => a + e.bytes, 0)} bytes`);
