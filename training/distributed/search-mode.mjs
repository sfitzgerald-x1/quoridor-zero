// Which search an eval harness runs -- and the reason this module exists.
//
// The engine ships TWO root searches with near-identical signatures:
//
//   gumbelRootSearch  expands the root children and evaluates each EXACTLY ONCE, caching
//                     the value. qhat never changes, so `simulations` above ~8 is inert:
//                     measured, sims=8 and sims=2048 give byte-identical play at 5.06
//                     network evals per position. The engine's own header calls it "a
//                     depth-1 horizon with no tree behind it".
//   puctSearch        a real tree: select by PUCT to a leaf, expand, back the value up.
//                     Evals scale with simulations (8.78 / 29.09 / 91.30 per position at
//                     8 / 32 / 128 sims).
//
// Every eval harness in this campaign used the first one, while SELF-PLAY generated its
// training data with the Rust PUCT -- a real tree. So evaluation measured a materially
// weaker player than training produced, and a "deep search" ablation ran twice against a
// parameter that provably does nothing.
//
// Two implementations behind one signature is exactly the case reading the signature
// cannot catch. Selecting between them is therefore a single explicit knob, in one file,
// rather than an import choice repeated in six harnesses.
import { repoRoot, wasmRelease } from '../paths.mjs';
import { pathToFileURL } from 'node:url';

export const SEARCH_MODES = ['gumbel', 'puct', 'wasm-puct'];

// The standard candidate build provides the native search.
export const DEFAULT_WASM_RELEASE = wasmRelease;

/** Resolve a search mode into a uniform runner. Default stays `gumbel`: every existing
 *  caller keeps its exact behaviour until it opts in. */
// `wasmRelease` selects the sealed wasm release for the native tree. Default = the
// repository build, so existing callers are unchanged; ab-match passes a
// per-side value so two ENGINES can meet in one match (WASM_RELEASE_A / _B).
export async function loadSearch(mode = 'gumbel', engineRoot = repoRoot,
                                 wasmRelease = DEFAULT_WASM_RELEASE) {
  if (!SEARCH_MODES.includes(mode)) {
    throw new Error(`unknown search mode ${JSON.stringify(mode)}; expected one of ${SEARCH_MODES.join(', ')}`);
  }
  const gumbel = await import(pathToFileURL(`${engineRoot}/js/normal-duel-gumbel-search.mjs`).href);
  if (mode === 'gumbel') {
    return {
      mode,
      // cPuct is accepted and ignored, so a caller can pass one config object to either.
      run: ({ config, state, evaluate, simulations, maxConsidered, random }) =>
        gumbel.gumbelRootSearch({ config, state, evaluate, simulations, maxConsidered, random }),
      selfPlayGame: gumbel.selfPlayGame,
      // Reported into runlogs and summaries so a result can never again be read without
      // knowing which search produced it.
      describe: (sims, maxc) =>
        `gumbel(root-only, depth-1, sims=${sims} [INERT above ~8], maxConsidered=${maxc})`,
    };
  }
  if (mode === 'wasm-puct') {
    // The SAME tree production self-play runs, driven from JS. `puctSearch` above is the
    // readable reference implementation and is proven equivalent to this one by
    // rust/normal-duel-core/tests/js_puct_parity.rs (visit counts, action code,
    // bit-identical root value) -- but the reference spends most of its time in move
    // generation, measured here at 61% of harness wall-clock, and was never meant to be
    // the workhorse.
    //
    // `runAsync` rather than `run`: the Rust descent is resumable, so the pump can await
    // a network call at each leaf instead of the replay loop the synchronous JS searches
    // force. That replay loop re-ran the entire tree ~10 times per turn.
    const wasm = await import(pathToFileURL(`${engineRoot}/js/normal-duel-wasm-puct-search.mjs`).href);
    const handle = await wasm.loadWasmPuct(wasmRelease);
    // The tree this searcher last built, kept so the next turn can re-root onto it
    // instead of starting from nothing. One per searcher, and ab-match gives each
    // side its own -- a shared tree would be one player searching with the other's
    // statistics.
    let held = null;
    return {
      mode,
      needsAsync: true,
      async runAsync({ config, state, simulations, maxConsidered, seed, cPuct = 1.4,
                       evaluateAsync, evaluateBatchAsync, batch = 1, virtualLoss = 0,
                       reuse = false, sinceCodes = null }) {
        const { mod, memory } = handle;
        const options = { simulations, maxConsidered, seed, cPuct };

        let search = null;
        let inheritedNodes = 0;
        if (reuse && held && Array.isArray(sinceCodes) && sinceCodes.length > 0) {
          // A miss is ordinary, not an error: the opponent's reply is only in the
          // tree if the previous search happened to visit it.
          if (held.reroot(Uint16Array.from(sinceCodes), JSON.stringify(options))) {
            search = held;
            inheritedNodes = search.nodeCount();
          }
        }
        if (!search) {
          search = new mod.NormalDuelSearch(
            JSON.stringify(config), JSON.stringify(state), JSON.stringify(options));
        }
        held = reuse ? search : null;
        const f32 = (ptr, len) => new Float32Array(memory.buffer, ptr, len);

        // Masked softmax over the WHOLE policy vector, written into `out`. Illegal
        // codes get exactly zero rather than a small number: submit() validates every
        // entry, including ones behind illegal codes.
        const softmaxInto = (logits, mask, out, at, len) => {
          let max = -Infinity;
          for (let c = 0; c < len; c += 1) if (mask[c] > 0 && logits[c] > max) max = logits[c];
          let sum = 0;
          for (let c = 0; c < len; c += 1) {
            const e = mask[c] > 0 ? Math.exp(logits[c] - max) : 0;
            out[at + c] = e; sum += e;
          }
          for (let c = 0; c < len; c += 1) out[at + c] /= sum;
        };

        if (batch > 1 && evaluateBatchAsync) {
          // Collect several leaves per network round trip. At virtualLoss 0 this is
          // bit-identical to the loop below -- proven in
          // rust/normal-duel-core/tests/batch_equivalence.rs down to the improved
          // policy's float bits -- and a batch is then capped by the surviving root
          // candidates. Above 0 it is a DIFFERENT search, which is the whole point of
          // being able to set it per side.
          // policyWidth(), NOT policyLen(): the latter is the BUFFER length and
          // configureBatch multiplies it, so on a reused search it reads back `batch`
          // times too large. Sizing the mask view from it walks thousands of floats
          // past a buffer that never grew -- corrupting wasm memory rather than
          // throwing, which surfaced as a bounds panic deep inside pathfinding.
          const policyLen = search.policyWidth();
          // featureStride(), NOT featuresLen(): the latter is the BUFFER length, which
          // configureBatch multiplies by the batch width. Deriving the stride from it
          // works on a fresh search and is `batch` times too large on a reused one.
          const stride = search.featureStride();
          search.configureBatch(batch);
          search.setVirtualLoss(virtualLoss);
          for (;;) {
            const n = search.collectLeaves();
            if (n === 0) break;
            const all = f32(search.featuresPtr(), stride * n);
            const blocks = [];
            for (let i = 0; i < n; i += 1) blocks.push(all.slice(i * stride, (i + 1) * stride));
            const evs = await evaluateBatchAsync(blocks);
            if (evs.length !== n) throw new Error(`batch evaluator returned ${evs.length} for ${n}`);
            for (let i = 0; i < n; i += 1) {
              if (!Number.isFinite(evs[i].value)) throw new Error('invalid_leaf_value');
              // Pointers re-read per leaf: batchLeafMask can allocate, and a stale view
              // then writes into freed memory instead of throwing.
              search.batchLeafMask(i);
              const mask = f32(search.maskPtr(), policyLen);
              const policy = f32(search.policyPtr(), policyLen * batch);
              softmaxInto(evs[i].logits, mask, policy, i * policyLen, policyLen);
              new Float64Array(memory.buffer, search.valuesPtr(), batch)[i] = evs[i].value;
            }
            search.submitBatch(n);
          }
          const bpairs = search.visitCounts();
          const bvisits = new Map();
          for (let i = 0; i < bpairs.length; i += 2) bvisits.set(bpairs[i], bpairs[i + 1]);
          return { actionCode: search.actionCode(), rootValue: search.rootValue(),
                   simulationsUsed: search.simulationsUsed(), visitCounts: bvisits,
                   inheritedNodes };
        }

        // Two wasm lineages drive this pump and each call is keyed on its OWN presence.
        // Both expose pendingLeafMask() -- it fills the legal mask for the pending leaf and
        // skipping it hands submit() an all-zero mask, a NaN softmax and invalid_evaluation.
        // Only the batched build has policyWidth(); on the main-lineage build policyLen()
        // IS the width, because nothing there scales the buffer.
        const hasPolicyWidth = typeof search.policyWidth === 'function';
        while (search.nextLeaf()) {
          if (typeof search.pendingLeafMask === 'function') search.pendingLeafMask();
          const policyLen = hasPolicyWidth ? search.policyWidth() : search.policyLen();
          // Views are rebuilt every iteration: nextLeaf grows the arenas, which detaches
          // any ArrayBuffer view taken before the call.
          const features = f32(search.featuresPtr(), search.featuresLen()).slice();
          const value = await evaluateAsync(features, f32(search.maskPtr(), policyLen),
                                            f32(search.policyPtr(), policyLen));
          if (!Number.isFinite(value)) throw new Error('invalid_leaf_value');
          search.submit(value);
        }
        const pairs = search.visitCounts();
        const visitCounts = new Map();
        for (let i = 0; i < pairs.length; i += 2) visitCounts.set(pairs[i], pairs[i + 1]);
        return { actionCode: search.actionCode(), rootValue: search.rootValue(),
                 simulationsUsed: search.simulationsUsed(), visitCounts, inheritedNodes };
      },
      describe: (sims, maxc, cPuct = 1.4, batch = 1, virtualLoss = 0) =>
        `wasm-puct(native tree, sims=${sims}, maxConsidered=${maxc}, cPuct=${cPuct}`
        + (batch > 1 ? `, batch=${batch}, virtualLoss=${virtualLoss}` : '') + ')',
    };
  }
  const puct = await import(pathToFileURL(`${engineRoot}/js/normal-duel-puct-search.mjs`).href);
  return {
    mode,
    run: ({ config, state, evaluate, simulations, maxConsidered, random, cPuct = 1.4 }) =>
      puct.puctSearch({ config, state, evaluate, simulations, cPuct, maxConsidered, random }),
    selfPlayGame: puct.selfPlayGamePuct,
    describe: (sims, maxc, cPuct = 1.4) =>
      `puct(tree, sims=${sims}, maxConsidered=${maxc}, cPuct=${cPuct})`,
  };
}
