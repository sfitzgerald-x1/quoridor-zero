// The opponent: the search (WebAssembly) and the network (ONNX Runtime Web), both on this device, off the
// page's thread. The page sends a list of moves; this replays them with the rules engine, searches, and
// answers with one move. Nothing here talks to a server other than to fetch its own files.
const here = (p) => new URL(p, import.meta.url).href;
const CONFIG = Object.freeze({
  ruleset: 'normal-duel-v1', rows: 9, columns: 9,
  start: { A: { r: 8, c: 4 }, B: { r: 0, c: 4 } },
  goalRows: { A: 0, B: 8 }, initialStock: { A: 10, B: 10 },
  jumpRule: 'permissive-adjacent-exit-v1', repetitionThreshold: 3, plyCap: 200, firstPlayer: 'A'
});
const POLICY = 209, OUT = 210, FEATURES = 810;
const post = (m) => self.postMessage(m);
const now = () => performance.now();
// Let a waiting message (cancel) in: awaiting the network does not always give the event loop a turn.
const breathe = () => new Promise((r) => setTimeout(r, 0));

let eng, memory, rules, rootWidth, createNetGuard, ort, session, backend = null, threads = 1, batchWidth = 1;
let evalsPerSec = 0;
let triedGpu = false;                     // this start aimed at the graphics processor
let fresh = false;                        // a second try, after a failure: the manifest and the files it lists with a
                                          // checksum are fetched past the browser's cache (scripts are not: see init)
let current = null;                       // the move being thought about: { id, cancelled }
const cache = new Map();                  // feature bytes -> the network's answer (it is a pure function)
const CACHE_MAX = 60000;

class LoadError extends Error { constructor(what, detail) { super(detail ? `${what} (${detail})` : what); this.what = what; } }

// ---- fetching, with a running total for the page's progress line. A file may come in parts, which are joined here.
async function fetchBytes(what, tick) {
  const parts = what.parts || [{ file: what.file, bytes: what.bytes }];
  const buf = new Uint8Array(what.bytes); let at = 0;
  for (const part of parts) {
    let r;
    try { r = await fetch(here(part.file), fresh ? { cache: 'reload' } : undefined); } catch (e) { throw new LoadError(`could not reach ${part.file}`, 'network'); }
    if (!r.ok) throw new LoadError(`could not fetch ${part.file}`, `HTTP ${r.status}`);
    const end = at + part.bytes;
    if (!r.body) { const b = new Uint8Array(await r.arrayBuffer()); if (b.length !== part.bytes) throw new LoadError(`${part.file} arrived incomplete`); buf.set(b, at); at = end; tick(b.length); continue; }
    const reader = r.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (at + value.length > end) throw new LoadError(`${part.file} is larger than expected`);
      buf.set(value, at); at += value.length; tick(value.length);
    }
    if (at !== end) throw new LoadError(`${part.file} arrived incomplete`, `${part.bytes - (end - at)} of ${part.bytes} bytes`);
  }
  return buf;
}
async function sha256(bytes) {
  if (!self.crypto || !self.crypto.subtle) return null;         // only on secure pages; the self-test below still runs
  const d = new Uint8Array(await self.crypto.subtle.digest('SHA-256', bytes));
  return Array.from(d, (b) => b.toString(16).padStart(2, '0')).join('');
}

// Half floats, widened to the float32 the network computes in.
function widen(bytes) {
  const h = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >> 1), out = new Float32Array(h.length), pow = new Float32Array(32);
  for (let e = 1; e < 31; e += 1) pow[e] = 2 ** (e - 25);
  for (let i = 0; i < h.length; i += 1) {
    const v = h[i], e = (v >> 10) & 31, f = v & 1023, m = e === 0 ? f * 5.9604644775390625e-8 : e === 31 ? (f ? NaN : Infinity) : (1024 + f) * pow[e];
    out[i] = v & 0x8000 ? -m : m;
  }
  return new Uint8Array(out.buffer);
}

async function infer(features, n) {
  try {
    const r = await session.run({ planes: new ort.Tensor('float32', features, [n, 10, 9, 9]) });
    return r.out.data;
  } catch (e) { const err = new Error(`the network did not answer: ${String(e && e.message || e).slice(0, 120)}`); err.network = true; throw err; }
}

async function init(o) {
  const t0 = now();
  fresh = o.fresh === true;
  const man = await fetch(here('./manifest.json'), fresh ? { cache: 'reload' } : undefined).then((r) => { if (!r.ok) throw new LoadError('could not fetch the manifest', `HTTP ${r.status}`); return r.json(); });
  // Which runtime: a GPU one only when a real adapter answers; of the two GPU builds, the smaller where the
  // browser can suspend WebAssembly (JSPI), the larger anywhere else.
  let want = o.backend || 'auto';
  const gpuRt = man.runtime.webgpuJspi && typeof WebAssembly.Suspending === 'function' && o.jspi !== false ? man.runtime.webgpuJspi : man.runtime.webgpu;
  // Asked for the processor outright, the graphics processor is not even looked for: the way back after a
  // failure must not wait on the thing that failed.
  const gpuCapable = want !== 'wasm' && !!gpuRt && (await gpuAdapter());
  if (want === 'auto') want = gpuCapable ? 'webgpu' : 'wasm';
  if (want === 'webgpu' && !gpuCapable) want = 'wasm';
  triedGpu = want === 'webgpu';
  let rt = want === 'webgpu' ? gpuRt : man.runtime.wasm;
  let total = rt.wasm.bytes + man.model.weights.bytes + man.model.graph.bytes;
  let loaded = 0, lastPost = 0;
  const tick = (n) => { loaded += n; const t = now(); if (t - lastPost > 80 || loaded >= total) { lastPost = t; post({ type: 'progress', stage: 'download', loaded, total }); } };
  post({ type: 'progress', stage: 'download', loaded: 0, total });

  // The runtime: its module and its WebAssembly, joined if it came in parts and checked against the manifest.
  const runtime = async (r) => {
    const [mod, bin] = await Promise.all([import(here(r.module)), fetchBytes(r.wasm, tick)]);
    const d = await sha256(bin);
    if (d && d !== r.wasm.sha256) throw new LoadError('a runtime file is damaged', 'checksum mismatch');
    return [mod, bin];
  };
  // If the graphics runtime will not load whole, the processor one is fetched instead: slower, not dead.
  const runtimeOrFloor = runtime(rt).catch((e) => {
    if (want !== 'webgpu') throw e;
    want = 'wasm'; rt = man.runtime.wasm; total += rt.wasm.bytes;
    return runtime(rt);
  });
  const [engMod, rulesMod, widthMod, guardMod, [ortMod, wasmBin], graph, weightFile] = await Promise.all([
    import(here('./engine/normal-duel-wasm.mjs')), import(here('./engine/normal-duel-engine.mjs')),
    import(here('./engine/normal-duel-root-width.mjs')), import(here('./engine/net-guard.mjs')),
    runtimeOrFloor, fetchBytes(man.model.graph, tick), fetchBytes(man.model.weights, tick)
  ]);
  const tLoaded = now();
  // Said before each step of starting: the page times the silence between these, to tell slow from stuck.
  const step = () => post({ type: 'progress', stage: 'start' });
  step();
  const digest = await sha256(weightFile), graphDigest = await sha256(graph);
  if ((digest && digest !== man.model.weights.sha256) || (graphDigest && graphDigest !== man.model.graph.sha256)) throw new LoadError('the network file is damaged', 'checksum mismatch');
  const weights = man.model.weights.encoding === 'float16' ? widen(weightFile) : weightFile;

  eng = engMod; rules = rulesMod; rootWidth = widthMod.rootWidth; createNetGuard = guardMod.createNetGuard;
  step();
  const inst = await eng.default({ module_or_path: here('./engine/normal-duel-wasm_bg.wasm') });
  memory = inst.memory;

  ort = ortMod;
  ort.env.wasm.wasmBinary = wasmBin.buffer;
  ort.env.wasm.wasmPaths = here(rt.dir);
  ort.env.wasm.proxy = false;
  // Threads only on an isolated page; by default half the device's cores and at most four, so the page stays lively.
  const cores = navigator.hardwareConcurrency || 2;
  threads = self.crossOriginIsolated ? Math.max(1, o.threads ? Math.min(o.threads, cores) : Math.min(4, Math.floor(cores / 2))) : 1;
  ort.env.wasm.numThreads = threads;
  ort.env.logLevel = 'error';
  const make = (ep) => ort.InferenceSession.create(graph, { executionProviders: [ep], graphOptimizationLevel: 'all', externalData: [{ path: man.model.weights.external, data: weights }] });
  // Anything the graphics processor gets wrong while starting (no session, a failed or wrong self-test, a timing
  // run that throws) is answered here by the processor: the GPU runtime also carries the CPU kernels.
  const floor = async () => { step(); backend = 'wasm'; batchWidth = 1; session = await make('wasm'); step(); };
  backend = want;
  step();
  try { session = await make(want); }
  catch (e) {
    if (want !== 'webgpu') throw new LoadError('the network could not be started', String(e && e.message || e).slice(0, 120));
    await floor();
  }
  batchWidth = backend === 'webgpu' ? (o.batch || man.search.gpuBatch || 1) : 1;

  // Self-test: the opening position must give the published network's own numbers.
  const state = rules.createInitialState(CONFIG);
  const s = new eng.NormalDuelSearch(JSON.stringify(CONFIG), JSON.stringify(state), JSON.stringify({ simulations: 2, maxConsidered: 2, cPuct: 1.25, seed: 1 }));
  s.nextLeaf();
  const feat = new Float32Array(memory.buffer, s.featuresPtr(), FEATURES).slice(); s.free();
  const check = async () => {
    const out = await infer(feat, 1); const st = man.model.selfTest; let worst = Math.abs(out[POLICY] - st.value);
    for (const [code, logit] of st.logits) worst = Math.max(worst, Math.abs(out[code] - logit));
    return worst;
  };
  step();
  let worst = await check().catch((e) => { if (backend !== 'webgpu') throw e; return Infinity; });
  if (!(worst < man.model.selfTest.tolerance) && backend === 'webgpu') { await floor(); worst = await check(); }
  if (!(worst < man.model.selfTest.tolerance)) throw new LoadError('the network failed its self-test', `off by ${worst.toPrecision(3)}`);

  // How fast is this device? A few timed evaluations, so the page can say how long a move will take.
  const speed = async (B) => {
    const f = new Float32Array(B * FEATURES); for (let i = 0; i < B; i += 1) f.set(feat, i * FEATURES);
    await infer(f, B);
    let n = 0; const t1 = now();
    while (n < 3 || (now() - t1 < 350 && n < 60)) { await infer(f, B); n += 1; }
    return 1000 * n * B / (now() - t1);
  };
  step();
  evalsPerSec = await speed(batchWidth).catch(async (e) => { if (backend !== 'webgpu') throw e; await floor(); return speed(1); });
  // A graphics processor is not always the faster one (a phone's can lose to its own CPU): time both, keep the winner.
  if (backend === 'webgpu' && o.backend !== 'webgpu') {
    const gpu = { session, rate: evalsPerSec, batch: batchWidth };
    try {
      step(); session = await make('wasm'); batchWidth = 1; step();
      const cpuRate = (await check()) < man.model.selfTest.tolerance ? await speed(1) : 0;
      if (cpuRate > gpu.rate) { backend = 'wasm'; evalsPerSec = cpuRate; gpu.session.release?.(); }
      else { session.release?.(); session = gpu.session; batchWidth = gpu.batch; }
    } catch { session = gpu.session; batchWidth = gpu.batch; }
  }
  post({ type: 'ready', model: man.model.name, backend, threads, batch: batchWidth, evalsPerSec, loadMs: tLoaded - t0, startMs: now() - tLoaded, bytes: total, selfTest: worst });
}
// A browser that never answers the question "is there a graphics processor?" is taken to have none.
const ADAPTER_WAIT = 5000;
async function gpuAdapter() {
  try {
    if (!navigator.gpu) return false;
    const a = await Promise.race([navigator.gpu.requestAdapter(), new Promise((r) => setTimeout(() => r(null), ADAPTER_WAIT))]);
    return !!a && !(a.isFallbackAdapter || (a.info && a.info.isFallbackAdapter));
  } catch { return false; }
}

const keyOf = (f) => { const u = new Uint8Array(f.buffer, f.byteOffset, f.byteLength); let s = ''; for (let i = 0; i < u.length; i += 4096) s += String.fromCharCode.apply(null, u.subarray(i, i + 4096)); return s; };

// One move: the repo's search as its own play server drives it (Gumbel root, cPuct 1.25, the measured root width),
// the network at every leaf, and its guard that refuses a move the network did not really inform.
async function think(m) {
  const job = { id: m.id, cancelled: false }; current = job;
  const t0 = now();
  let state = rules.createInitialState(CONFIG);
  for (const code of m.codes) state = rules.applyAction(CONFIG, state, rules.decodeAction(CONFIG, code));
  if (state.outcome.kind !== 'ongoing') throw new Error('the game is already over');
  const sims = Math.max(1, Math.min(8192, Math.trunc(m.sims)));
  const search = new eng.NormalDuelSearch(JSON.stringify(CONFIG), JSON.stringify(state),
    JSON.stringify({ simulations: sims, maxConsidered: rootWidth(sims), cPuct: 1.25, seed: m.seed >>> 0 }));
  const guard = createNetGuard(POLICY);
  let leaves = 0, evals = 0, lastTick = t0, lastBreath = t0;
  const pace = async () => {
    const t = now();
    if (t - lastTick > 120) { lastTick = t; post({ type: 'thinking', id: job.id, done: Math.min(leaves, sims), total: sims }); }
    if (t - lastBreath > 60) { lastBreath = t; await breathe(); }
  };
  try {
    if (batchWidth > 1) {
      search.configureBatch(batchWidth); search.setVirtualLoss(0);
      for (;;) {
        const n = search.collectLeaves(); if (n === 0 || job.cancelled) break;
        // Views into wasm memory are taken fresh after every call into it: a call can grow the memory and detach them.
        const feats = new Float32Array(memory.buffer, search.featuresPtr(), FEATURES * n).slice();
        const known = new Array(n), keys = new Array(n), miss = [];
        for (let i = 0; i < n; i += 1) { keys[i] = keyOf(feats.subarray(i * FEATURES, (i + 1) * FEATURES)); known[i] = cache.get(keys[i]); if (!known[i]) miss.push(i); }
        if (miss.length) {
          const send = miss.length === n ? feats : new Float32Array(miss.length * FEATURES);
          if (miss.length !== n) miss.forEach((idx, slot) => send.set(feats.subarray(idx * FEATURES, (idx + 1) * FEATURES), slot * FEATURES));
          const out = await infer(send, miss.length); evals += miss.length;
          miss.forEach((idx, slot) => { known[idx] = Float32Array.from(out.subarray(slot * OUT, (slot + 1) * OUT)); cache.set(keys[idx], known[idx]); });
        }
        for (let i = 0; i < n; i += 1) {
          search.batchLeafMask(i);
          const { probs, value } = guard.classify(known[i], new Float32Array(memory.buffer, search.maskPtr(), POLICY));
          new Float32Array(memory.buffer, search.policyPtr(), POLICY * batchWidth).set(probs, i * POLICY);
          new Float64Array(memory.buffer, search.valuesPtr(), batchWidth)[i] = value;
        }
        search.submitBatch(n); leaves += n;
        if (guard.doomed) break;
        await pace();
      }
    } else {
      while (!search.isDone() && !job.cancelled) {
        search.nextLeaf(); if (search.isDone()) break;
        const feat = new Float32Array(memory.buffer, search.featuresPtr(), FEATURES).slice();
        const key = keyOf(feat); let out = cache.get(key);
        if (!out) { out = Float32Array.from(await infer(feat, 1)); evals += 1; cache.set(key, out); }
        search.pendingLeafMask();
        const { probs, value } = guard.classify(out, new Float32Array(memory.buffer, search.maskPtr(), POLICY));
        new Float32Array(memory.buffer, search.policyPtr(), POLICY).set(probs);
        search.submit(value); leaves += 1;
        if (guard.doomed) break;
        await pace();
      }
    }
    if (job.cancelled) { post({ type: 'cancelled', id: job.id }); return; }
    try { guard.finish(); }
    catch (e) {
      // The guard also refuses when every leaf had one or two legal moves and the network's logits for them
      // coincided (a pawn in a corridor late in the game). The network was checked against known answers when
      // it loaded, so that one case is played; anything else is a real fault and is reported.
      const corridor = e && e.code === 'net_never_consulted' && guard.narrowFlat === guard.leaves && guard.leaves > 0;
      if (!corridor) throw e;
    }
    post({ type: 'move', id: job.id, code: search.actionCode(), rootValue: search.rootValue(), sims: search.simulationsUsed(), leaves, evals, ms: now() - t0 });
  } finally {
    search.free();
    if (cache.size > CACHE_MAX) cache.clear();
    if (current === job) current = null;
  }
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') await init(m);
    else if (m.type === 'move') await think(m);
    else if (m.type === 'cancel') { if (current && current.id === m.id) current.cancelled = true; }
    else if (m.type === 'forget') cache.clear();
  } catch (err) {
    // network: in the middle of a move, the network did not answer or the guard refused what it answered, so
    // this session is not to be trusted with another move. gpu: that, or a failure while starting, happened
    // on the graphics processor's path. The page meets gpu with a fresh worker on the processor alone, and
    // network on the processor by stopping this worker and offering a restart; the game is kept either way.
    const ofNetwork = !!err && (err.network === true || typeof err.code === 'string');
    post({ type: 'error', id: m.id, fatal: m.type === 'init', network: m.type === 'move' && ofNetwork, gpu: m.type === 'init' ? triedGpu : backend === 'webgpu' && ofNetwork, message: String(err && err.message || err) });
  }
};
