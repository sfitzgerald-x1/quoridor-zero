/**
 * The check suite's search backend: a fake WASM, not a fake searcher.
 *
 * WHY IT IS SHAPED THIS WAY. `the reanalysis integration suite` has to run on a laptop with no
 * cluster, no GPU and no wasm build, and the cheap way to do that is to stub out
 * `createWasmSearcher` entirely -- which would leave the revisit counter, the
 * masked softmax, the dead-net refusal, the forced-root path and the
 * improved-policy contract all untested, i.e. every part of the searcher that
 * can be wrong. So the stub sits one layer lower: this module builds a fake
 * `NormalDuelSearch` and a real ArrayBuffer to serve as wasm memory, and hands
 * them to the REAL `createWasmSearcher`. The code under test is the shipping
 * code; only the engine binary and the network are doubles.
 *
 * The leaves it hands out are real too. A root's features come from the engine's
 * own `encodeState` over the state reanalyse built, so they are bit-identical to
 * the record on disk -- which is exactly the equality the revisit counter tests
 * for, and a hand-rolled vector would have made that test pass for the wrong
 * reason.
 *
 * Used only by fixture runs: it is reached only
 * through `QZ_REANALYSE_SEARCH_MODULE`, and a run that sets it records the path
 * in its own manifest as `searchBackend`.
 *
 * IT FOLLOWS THE REAL PHASE MACHINE on the one point that matters here: a
 * search is constructed in `Phase::RootPending` and `next_leaf` on that phase
 * always encodes node 0, so leaf 0 is ALWAYS the root and `isDone()` cannot be
 * true before it. A fake that short-circuited without handing out a leaf would
 * have kept a dead one-hot fallback looking live.
 *
 * Fault injection, all by env, all off by default:
 *   QZ_FAKE_REVISIT_RECORDS   record indices that re-visit the root position
 *   QZ_FAKE_ILLEGAL_RECORD    index whose pi' puts mass on an illegal action
 *   QZ_FAKE_BADSUM_RECORD     index whose pi' sums to something else
 *   QZ_FAKE_BADVALUE_RECORD   index whose rootValue falls outside [-1, 1]
 *   QZ_FAKE_DEADNET           the evaluator answers with no mass over any legal
 *   QZ_FAKE_LEAVES            leaves per search (default 3, keeps the suite fast)
 *   QZ_FAKE_NO_ROOT_LEAF      finish with no leaf at all -- the shape the phase
 *                             machine forbids, so the refusal can be tested
 *   QZ_FAKE_NO_IMPROVED       drop improvedPolicy() from the boundary
 *   QZ_FAKE_IMPROVED_TRUTHY   expose improvedPolicy as a truthy non-function
 *   QZ_FAKE_FEATURE_STRIDE    hand out N floats per position instead of 810
 *   QZ_FAKE_LAYOUT_FEATURES   what normalDuelSelfPlayLayout() claims
 *   QZ_FAKE_SKIP_LEAF_MASK    never fill the pending leaf's mask
 *   QZ_FAKE_ROOT_DRIFT        perturb leaf 0 so it is not the record's vector
 *
 * G-REPETITION is NOT reachable from here and deliberately has no knob: the
 * state comes from the staged ENGINE, not from this module, so the suite
 * exercises it by staging a doctored engine root instead -- which is the
 * failure it actually guards.
 */

import path from 'node:path';
import { pathToFileURL } from 'node:url';

const indices = (name) => new Set((process.env[name] || '')
  .split(',').map((s) => s.trim()).filter(Boolean).map(Number));

const REVISIT = indices('QZ_FAKE_REVISIT_RECORDS');
const ILLEGAL = process.env.QZ_FAKE_ILLEGAL_RECORD === undefined
  ? null : Number(process.env.QZ_FAKE_ILLEGAL_RECORD);
const BADSUM = process.env.QZ_FAKE_BADSUM_RECORD === undefined
  ? null : Number(process.env.QZ_FAKE_BADSUM_RECORD);
const BADVALUE = process.env.QZ_FAKE_BADVALUE_RECORD === undefined
  ? null : Number(process.env.QZ_FAKE_BADVALUE_RECORD);
const DEADNET = process.env.QZ_FAKE_DEADNET === '1';
const LEAVES = Number(process.env.QZ_FAKE_LEAVES ?? 3);
const NO_ROOT_LEAF = process.env.QZ_FAKE_NO_ROOT_LEAF === '1';
const NO_IMPROVED = process.env.QZ_FAKE_NO_IMPROVED === '1';
const IMPROVED_TRUTHY = process.env.QZ_FAKE_IMPROVED_TRUTHY === '1';
const FEATURE_STRIDE = process.env.QZ_FAKE_FEATURE_STRIDE === undefined
  ? null : Number(process.env.QZ_FAKE_FEATURE_STRIDE);
const LAYOUT_FEATURES = process.env.QZ_FAKE_LAYOUT_FEATURES === undefined
  ? null : Number(process.env.QZ_FAKE_LAYOUT_FEATURES);
const SKIP_LEAF_MASK = process.env.QZ_FAKE_SKIP_LEAF_MASK === '1';
const ROOT_DRIFT = process.env.QZ_FAKE_ROOT_DRIFT === '1';

export async function createBackend({ engine, config, slots }) {
  const root = engine.root;
  const encoding = await import(
    pathToFileURL(path.join(root, 'js/normal-duel-nn-encoding.mjs')).href);
  const { encodeState, legalMaskFloat } = encoding;

  const featureLen = engine.featureLength(config);
  const policyLen = engine.policySize(config);

  // One ArrayBuffer standing in for the wasm heap, carved into a features, mask
  // and policy region per slot. Real pointers into a real buffer, because the
  // searcher builds `new Float32Array(memory.buffer, ptr, len)` views over them
  // and a plain object would not exercise that at all.
  const perSlot = (featureLen + policyLen + policyLen) * 4;
  const memory = { buffer: new ArrayBuffer(perSlot * (slots + 1)) };
  let nextSlot = 0;
  let constructed = 0;

  // The state reanalyse hands the search is a JSON string, and it is parsed back
  // rather than passed through: that round trip is what the real boundary does,
  // so a state this could not serialise would fail here too.
  class FakeNormalDuelSearch {
    constructor(configJson, stateJson, optionsJson) {
      this.state = JSON.parse(stateJson);
      this.options = JSON.parse(optionsJson);
      this.slot = nextSlot;
      nextSlot = (nextSlot + 1) % (slots + 1);
      this.base = this.slot * perSlot;
      this.rootFeatures = encodeState(config, this.state);
      this.mask = legalMaskFloat(config, this.state);
      this.legal = [];
      for (let c = 0; c < policyLen; c += 1) if (this.mask[c] > 0) this.legal.push(c);
      // Which search this is, counted across the WHOLE RUN rather than per
      // shard: the real boundary takes three JSON strings and nothing else, and
      // a fake that needed a fourth argument would be exercising a signature the
      // engine does not have. `createWasmSearcher` fills slots by pulling specs
      // in order, so index 0..7 is the first shard's eight records.
      this.index = constructed;
      constructed += 1;
      this.leavesWanted = NO_ROOT_LEAF
        ? 0 : Math.min(LEAVES, Math.max(1, this.options.simulations));
      this.leaf = -1;
      this.freed = false;
    }

    featuresPtr() { return this.base; }
    featuresLen() { return FEATURE_STRIDE ?? featureLen; }
    maskPtr() { return this.base + featureLen * 4; }
    policyPtr() { return this.base + featureLen * 4 + policyLen * 4; }
    policyLen() { return policyLen; }

    nextLeaf() {
      this.leaf += 1;
      if (this.leaf >= this.leavesWanted) return false;
      // Leaf 0 is the root, as the real `next_leaf` hands it out before it
      // descends. Leaf 1 of a selected record is the root AGAIN -- the position
      // recurring below itself, which is what the revisit counter must catch.
      const same = this.leaf === 0 || (this.leaf === 1 && REVISIT.has(this.index));
      const view = new Float32Array(memory.buffer, this.base, featureLen);
      view.set(this.rootFeatures);
      if (!same) view[0] = this.rootFeatures[0] + 1 + this.leaf;
      if (this.leaf === 0 && ROOT_DRIFT) view[1] = this.rootFeatures[1] + 0.5;
      return true;
    }

    isDone() { return this.leaf >= this.leavesWanted; }

    pendingLeafMask() {
      if (SKIP_LEAF_MASK) return;
      new Float32Array(memory.buffer, this.maskPtr(), policyLen).set(this.mask);
    }

    submit() { /* the tree is not modelled; the targets below are what is tested */ }

    actionCode() { return this.legal[0] ?? 0; }
    simulationsUsed() { return this.options.simulations; }
    rootValue() {
      if (BADVALUE !== null && this.index === BADVALUE) return 1.5;
      return ((this.index % 41) - 20) / 20;
    }

    /** Uniform over legal, which is a distribution the writer must accept. */
    improvedPolicy() {
      const out = [];
      const share = 1 / this.legal.length;
      for (const code of this.legal) out.push(code, share);
      if (ILLEGAL !== null && this.index === ILLEGAL) {
        // MOVES mass rather than adding it, so the total stays 1. Adding it
        // broke the sum too, and the sum check then caught the record while the
        // illegal-action check was doing nothing -- mutation testing found
        // exactly that: deleting the illegal-mass check left the suite green.
        for (let c = 0; c < policyLen; c += 1) {
          if (this.mask[c] === 0) { out.push(c, share); out[1] -= share; break; }
        }
      }
      if (BADSUM !== null && this.index === BADSUM) out[1] += 0.25;
      return out;
    }

    /**
     * Deliberately NOT the same distribution as `improvedPolicy()`.
     *
     * That is the whole point of the real pair: under sequential halving the
     * counts are the SCHEDULE, so they concentrate on whichever candidates the
     * budget reached and say nothing about how the search decided between them,
     * while the improved policy reads each action's completed Q and covers
     * actions the Gumbel draw never considered. A fake whose two accessors
     * agreed would make `policyTarget` unobservable in the output bytes -- and
     * the parameter-record test, which asserts that switching target actually
     * rewrites the shard, would pass against a pipeline that ignored the knob.
     */
    visitCounts() {
      const out = [];
      for (let i = 0; i < this.legal.length; i += 1) out.push(this.legal[i], i === 0 ? 8 : 1);
      return out;
    }

    free() { this.freed = true; }
  }

  // A backend that names the net it serves, so the model-version guards can be
  // driven without a live GPU server. `stats` is shaped like
  // `inference-client.mjs`'s, because that is the object the worker reads.
  const MODEL = process.env.QZ_FAKE_MODEL_VERSION || '';
  const DRIFT_AFTER = process.env.QZ_FAKE_MODEL_DRIFT_AFTER === undefined
    ? null : Number(process.env.QZ_FAKE_MODEL_DRIFT_AFTER);
  const SILENT = process.env.QZ_FAKE_MODEL_SILENT === '1';
  const stats = {
    calls: 0, positions: 0, runNs: 0n, retries: 0,
    modelVersions: new Set(), maxLatencyNs: 0n
  };

  const evaluate = async (features, n) => {
    stats.calls += 1;
    stats.positions += n;
    if (MODEL && !SILENT) {
      // A server that hot-reloads under the pass: after DRIFT_AFTER calls it
      // starts answering as a different net. The 409 pin is what stops this in
      // production; the point here is the guard that catches a server which
      // ignored the pin entirely.
      stats.modelVersions.add(
        DRIFT_AFTER !== null && stats.calls > DRIFT_AFTER ? `${MODEL}-HOTRELOAD` : MODEL);
    }
    return {
      logits: new Float32Array(n * policyLen).fill(DEADNET ? -Infinity : 0),
      values: new Float32Array(n).fill(0.25)
    };
  };

  if (NO_IMPROVED) delete FakeNormalDuelSearch.prototype.improvedPolicy;
  if (IMPROVED_TRUTHY) FakeNormalDuelSearch.prototype.improvedPolicy = 'yes';

  // The wasm's own account of its record layout, which the worker checks the
  // staged JS encoder against at startup.
  const layout = () => JSON.stringify({
    features: LAYOUT_FEATURES ?? featureLen,
    policy: policyLen,
    recordFloats: featureLen + 2 * policyLen + 1,
    metaFields: 0
  });

  return {
    wasm: { NormalDuelSearch: FakeNormalDuelSearch, normalDuelSelfPlayLayout: layout },
    memory,
    evaluate,
    label: `fake-engine(leaves=${LEAVES})`,
    ...(MODEL ? { stats, modelVersion: MODEL } : {})
  };
}
