/* @ts-self-types="./quoridor_zero_normal_duel.d.ts" */

/**
 * One search-to-move over the native PUCT tree, with the network evaluated by
 * the caller.
 *
 * `NormalDuelSelfPlayBatch` cannot serve matchplay: it owns the game loop and
 * picks its own moves, so it has no way to play an externally chosen opponent
 * reply. This wrapper exposes the single-search coroutine instead — the caller
 * supplies the root state, pumps one leaf at a time, and reads the chosen
 * action. That is one boundary crossing per NODE, but the crossing itself is
 * nanoseconds; what it removes is the JS tree's ~4 ms/simulation of move
 * generation. The network round trip is paid identically by both paths.
 *
 * The per-move protocol is
 *
 * ```text
 * const s = new NormalDuelSearch(configJson, stateJson, optionsJson);
 * while (s.nextLeaf()) {                // features[0..featuresLen) filled
 *   s.pendingLeafMask();                // mask[0..policyLen)  filled
 *   // run the network, write probabilities into policy[0..policyLen)
 *   s.submit(value);
 * }
 * const chosen = s.actionCode();
 * ```
 *
 * The same wasm-memory-growth hazard documented on `NormalDuelSelfPlayBatch`
 * applies: the tree arenas grow as a search deepens, so the JS side MUST
 * compare `memory.buffer` identity before every access and rebuild its views.
 */
export class NormalDuelSearch {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        NormalDuelSearchFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_normalduelsearch_free(ptr, 0);
    }
    /**
     * The chosen action code. Only meaningful once the search is done.
     * @returns {number}
     */
    actionCode() {
        const ret = wasm.normalduelsearch_actionCode(this.__wbg_ptr);
        return ret;
    }
    /**
     * Fill `mask` with the `index`-th batched leaf's legal-action mask.
     * @param {number} index
     */
    batchLeafMask(index) {
        const ret = wasm.normalduelsearch_batchLeafMask(this.__wbg_ptr, index);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Fill up to `configureBatch(width)` leaves' features at once and return how
     * many were written; `0` means the search is finished. Evaluate all of them,
     * write the policies into `policy` slot by slot and the values into `values`,
     * then call `submitBatch(n)`.
     * @returns {number}
     */
    collectLeaves() {
        const ret = wasm.normalduelsearch_collectLeaves(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] >>> 0;
    }
    /**
     * Size the buffers for batched collection, and return the width in use.
     *
     * `featuresPtr` and `policyPtr` are invalidated by this call: it reallocates.
     * @param {number} width
     * @returns {number}
     */
    configureBatch(width) {
        const ret = wasm.normalduelsearch_configureBatch(this.__wbg_ptr, width);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] >>> 0;
    }
    /**
     * One leaf's feature width, independent of the batch buffers.
     *
     * `featuresLen()` is the BUFFER length, which `configureBatch` multiplies. A
     * caller that derives the stride from it is right exactly once -- on a search
     * whose buffers have never been resized -- and wrong on every reused search,
     * where it reads back a stride `batch` times too large.
     * @returns {number}
     */
    featureStride() {
        const ret = wasm.normalduelsearch_featureStride(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    featuresLen() {
        const ret = wasm.normalduelsearch_featuresLen(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    featuresPtr() {
        const ret = wasm.normalduelsearch_featuresPtr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * `(code, pi')` pairs flattened, ascending by code — the policy target.
     *
     * Read only once `nextLeaf()` has returned false; before that the tree is
     * partial and the distribution is plausible but wrong. Unlike its
     * siblings this one does not take the caller's word for that — it throws
     * `search_not_done` instead. [`improved_policy_impl`] carries the argument
     * for why this accessor and not the other four.
     *
     * This is `PuctResult::improved_policy` handed across unchanged: the
     * value the core already produced and the one `SelfPlayBatch`'s record
     * writer narrows to `f32` and stores as `policyTarget`. Deliberately not
     * recomputed here from visits, priors or the root value. A second
     * derivation would be a second definition of the training target, and the
     * two could drift while every test of each one separately stayed green.
     * `improved_policy_is_exactly_what_self_play_records_as_the_policy_target`
     * pins this against what a real self-play game writes for the same root.
     *
     * **Identical to the record only after the recorder's own narrowing.**
     * These are `f64`; `SelfPlayBatch` stores `probability as f32`. A consumer
     * that keeps the `f64` and expects it to match a re-derived self-play label
     * is out by about `1e-8` relative, and by a whole order of magnitude in the
     * deep tail, where an `f64` `1e-60` narrows to a hard `0.0`. Store these
     * into the `f32` record format and the two are bit-identical — which is
     * what the parity test asserts, and what a consumer holding wider labels
     * does not get.
     *
     * **Not `visitCounts` normalised**, which is the mistake this accessor
     * exists to prevent. Under sequential halving the counts are the search
     * *schedule*: both finalists take the same visits whichever one won, and
     * every legal action outside the considered set takes zero. The improved
     * policy reads each action's completed Q instead, so it separates the
     * finalists and it covers the actions the Gumbel draw never considered —
     * which is also why this list is longer than `visitCounts`'s whenever
     * `maxConsidered` is below the legal count.
     *
     * Beware the name in the frozen JavaScript reference: `puctSearch` returns
     * an `improvedPolicy` field too, and it is `encodePolicyTarget` over the
     * visit counts — the pre-`puct-az-tree-v2` target, and so exactly the
     * distribution this one is not. They agree on neither support nor values.
     *
     * Pairs rather than a dense `policyLen` vector, matching `visitCounts`:
     * the support is exactly the root's legal actions, so a consumer that
     * scatters these into its own zeroed buffer cannot confuse "illegal here"
     * with "targeted at zero". Codes are `u16` and so exact in `f64`, which
     * lets one array carry both halves of the pair.
     * @returns {Float64Array}
     */
    improvedPolicy() {
        const ret = wasm.normalduelsearch_improvedPolicy(this.__wbg_ptr);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {boolean}
     */
    isDone() {
        const ret = wasm.normalduelsearch_isDone(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * @returns {number}
     */
    maskPtr() {
        const ret = wasm.normalduelsearch_maskPtr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @param {string} config_json
     * @param {string} state_json
     * @param {string} options_json
     */
    constructor(config_json, state_json, options_json) {
        const ptr0 = passStringToWasm0(config_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(state_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passStringToWasm0(options_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len2 = WASM_VECTOR_LEN;
        const ret = wasm.normalduelsearch_new(ptr0, len0, ptr1, len1, ptr2, len2);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        NormalDuelSearchFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Advance to the next leaf awaiting evaluation, filling `features`.
     * Returns `false` when the search is finished.
     * @returns {boolean}
     */
    nextLeaf() {
        const ret = wasm.normalduelsearch_nextLeaf(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] !== 0;
    }
    /**
     * Nodes currently held. A reroot that inherits nothing is not worth having, and
     * this is how a caller can tell without guessing.
     * @returns {number}
     */
    nodeCount() {
        const ret = wasm.normalduelsearch_nodeCount(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Fill `mask` with the pending leaf's legal-action mask.
     */
    pendingLeafMask() {
        const ret = wasm.normalduelsearch_pendingLeafMask(this.__wbg_ptr);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * @returns {number}
     */
    policyLen() {
        const ret = wasm.normalduelsearch_policyLen(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    policyPtr() {
        const ret = wasm.normalduelsearch_policyPtr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * One leaf's policy width, independent of the batch buffers.
     *
     * `policyLen()` is the BUFFER length and `configureBatch` multiplies it, so on a
     * REUSED search it reads back `batch` times too large -- and a caller that sizes
     * its mask view from it runs thousands of floats past a buffer that never grew,
     * which corrupts wasm memory rather than throwing. Sibling of `featureStride`.
     * @returns {number}
     */
    policyWidth() {
        const ret = wasm.normalduelsearch_policyWidth(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Re-root this search at the node reached by `codes`, keeping the statistics
     * underneath, and reset the schedule from `options`.
     *
     * Returns `false` when that path was never expanded -- the caller then builds a
     * fresh search as before. A miss is ordinary: the opponent's reply is only in
     * the tree if the previous search actually visited it.
     *
     * This is tree reuse across moves. What is inherited is the VALUE estimates;
     * the Gumbel plan is re-run from scratch, so a resumed search still spends its
     * whole budget. It makes each simulation better informed, it does not make
     * simulations unnecessary.
     * @param {Uint16Array} codes
     * @param {string} options
     * @returns {boolean}
     */
    reroot(codes, options) {
        const ptr0 = passArray16ToWasm0(codes, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(options, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ret = wasm.normalduelsearch_reroot(this.__wbg_ptr, ptr0, len0, ptr1, len1);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] !== 0;
    }
    /**
     * @returns {number}
     */
    rootValue() {
        const ret = wasm.normalduelsearch_rootValue(this.__wbg_ptr);
        return ret;
    }
    /**
     * The in-flight penalty. `0` keeps the search bit-identical to the
     * one-at-a-time API; anything else trades exactness for larger batches.
     * @param {number} virtual_loss
     */
    setVirtualLoss(virtual_loss) {
        const ret = wasm.normalduelsearch_setVirtualLoss(this.__wbg_ptr, virtual_loss);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * `simulationsUsed`, for the harness's node-budget check.
     * @returns {number}
     */
    simulationsUsed() {
        const ret = wasm.normalduelsearch_simulationsUsed(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Hand the pending leaf's evaluation back to the tree. The caller has
     * already written probabilities into `policy[0..policyLen)`.
     * @param {number} value
     */
    submit(value) {
        const ret = wasm.normalduelsearch_submit(this.__wbg_ptr, value);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Hand back `n` evaluations for the leaves `collectLeaves` produced.
     * @param {number} n
     */
    submitBatch(n) {
        const ret = wasm.normalduelsearch_submitBatch(this.__wbg_ptr, n);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Visits under the node reached by playing `codes` from the root; `-1` when that
     * path was never expanded.
     *
     * READ-ONLY DIAGNOSTIC for the tree-reuse question: with `codes = [our move,
     * their reply]`, this is exactly what the next search would inherit if it reused
     * this tree rather than rebuilding. It changes no search state.
     *
     * Returns i32 rather than Option<u32> because `-1` survives the JS boundary as a
     * plain number, and "never expanded" (-1) must stay distinguishable from
     * "expanded but never visited" (0) -- collapsing those would flatter reuse.
     * @param {Uint16Array} codes
     * @returns {number}
     */
    subtreeVisitsAfter(codes) {
        const ptr0 = passArray16ToWasm0(codes, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.normalduelsearch_subtreeVisitsAfter(this.__wbg_ptr, ptr0, len0);
        return ret;
    }
    /**
     * Base of the per-leaf value buffer; `n` f64s, one per collected leaf.
     * @returns {number}
     */
    valuesPtr() {
        const ret = wasm.normalduelsearch_valuesPtr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * `(code, visits)` pairs flattened, ascending by code — the parity surface.
     * @returns {Uint32Array}
     */
    visitCounts() {
        const ret = wasm.normalduelsearch_visitCounts(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
}
if (Symbol.dispose) NormalDuelSearch.prototype[Symbol.dispose] = NormalDuelSearch.prototype.free;

export class NormalDuelSelfPlayBatch {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        NormalDuelSelfPlayBatchFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_normalduelselfplaybatch_free(ptr, 0);
    }
    /**
     * Advance every unfinished game to its next leaf. Returns the number of
     * filled feature slots; `0` means the batch is finished.
     * @returns {number}
     */
    collect() {
        const ret = wasm.normalduelselfplaybatch_collect(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] >>> 0;
    }
    /**
     * @returns {number}
     */
    featuresLen() {
        const ret = wasm.normalduelselfplaybatch_featuresLen(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    featuresPtr() {
        const ret = wasm.normalduelselfplaybatch_featuresPtr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {boolean}
     */
    isDone() {
        const ret = wasm.normalduelselfplaybatch_isDone(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * @returns {number}
     */
    legalMaskPtr() {
        const ret = wasm.normalduelselfplaybatch_legalMaskPtr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @param {string} config_json
     * @param {string} options_json
     */
    constructor(config_json, options_json) {
        const ptr0 = passStringToWasm0(config_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(options_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ret = wasm.normalduelselfplaybatch_new(ptr0, len0, ptr1, len1);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        NormalDuelSelfPlayBatchFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * `-1` B win, `0` draw, `1` A win, `2` ongoing, one per game.
     *
     * Ongoing is its own code rather than being folded into draw. A game that
     * stops because it hit the shard's ply cap is *unfinished*, which is what
     * the incumbent shard worker reports it as (`outcomes: {ongoing: 1}`);
     * mapping it to `0` made the two workers' shard stats disagree about what
     * had happened — one calling a truncated game a draw, the other calling it
     * ongoing — even when the records themselves were identical. `z` is 0
     * either way, so this never affected training, only the reporting that
     * would have to be trusted to notice if it had.
     * @returns {Int32Array}
     */
    outcomes() {
        const ret = wasm.normalduelselfplaybatch_outcomes(this.__wbg_ptr);
        var v1 = getArrayI32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * @returns {Uint32Array}
     */
    pliesPlayed() {
        const ret = wasm.normalduelselfplaybatch_pliesPlayed(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * @returns {number}
     */
    policyLen() {
        const ret = wasm.normalduelselfplaybatch_policyLen(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    policyPtr() {
        const ret = wasm.normalduelselfplaybatch_policyPtr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    recordMetaLen() {
        const ret = wasm.normalduelselfplaybatch_recordMetaLen(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    recordMetaPtr() {
        const ret = wasm.normalduelselfplaybatch_recordMetaPtr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * `RECORD_WINDOW_FIELDS` u32 per window ENTRY, and the entry count varies
     * per record — so this is not `recordCount * k`. Slice it with the
     * `windowLen` column of each record, in record order.
     * @returns {number}
     */
    recordWindowLen() {
        const ret = wasm.normalduelselfplaybatch_recordWindowLen(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * The repetition windows, as a `Uint32Array` — NOT a `Float32Array`.
     *
     * Read AFTER `takeRecords()` and copy out before the next call into wasm.
     * Unlike the record sink this buffer is not reserved to its worst case, so
     * `takeRecords` may grow the heap and detach anything built before it; there
     * is nothing to detach, because there is nothing to read before then. See
     * [`SelfPlayBatch::record_window`].
     * @returns {number}
     */
    recordWindowPtr() {
        const ret = wasm.normalduelselfplaybatch_recordWindowPtr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    recordsLen() {
        const ret = wasm.normalduelselfplaybatch_recordsLen(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    recordsPtr() {
        const ret = wasm.normalduelselfplaybatch_recordsPtr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Drain finished games into the record sink; returns the record count.
     * How many of this batch's records carry the solver's exact value instead of
     * `z`. Zero on a shard that asked for `rescoreSolved` means the lever never
     * fired -- most likely a staged engine without it, which ignores the key in
     * silence -- and that reading is the only thing separating an armed arm from
     * one that merely says it is. Read after `takeRecords()`.
     * @returns {number}
     */
    rescoredPlies() {
        const ret = wasm.normalduelselfplaybatch_rescoredPlies(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Feed back `n` evaluations written into the policy and value buffers.
     * @param {number} n
     */
    submit(n) {
        const ret = wasm.normalduelselfplaybatch_submit(this.__wbg_ptr, n);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * @returns {number}
     */
    takeRecords() {
        const ret = wasm.normalduelselfplaybatch_takeRecords(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    valueLen() {
        const ret = wasm.normalduelselfplaybatch_valueLen(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    valuePtr() {
        const ret = wasm.normalduelselfplaybatch_valuePtr(this.__wbg_ptr);
        return ret >>> 0;
    }
}
if (Symbol.dispose) NormalDuelSelfPlayBatch.prototype[Symbol.dispose] = NormalDuelSelfPlayBatch.prototype.free;

/**
 * @param {string} config_json
 * @param {string} state_json
 * @param {string} action_json
 * @returns {string}
 */
export function normalDuelApplyAction(config_json, state_json, action_json) {
    let deferred5_0;
    let deferred5_1;
    try {
        const ptr0 = passStringToWasm0(config_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(state_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passStringToWasm0(action_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len2 = WASM_VECTOR_LEN;
        const ret = wasm.normalDuelApplyAction(ptr0, len0, ptr1, len1, ptr2, len2);
        var ptr4 = ret[0];
        var len4 = ret[1];
        if (ret[3]) {
            ptr4 = 0; len4 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred5_0 = ptr4;
        deferred5_1 = len4;
        return getStringFromWasm0(ptr4, len4);
    } finally {
        wasm.__wbindgen_free(deferred5_0, deferred5_1, 1);
    }
}

/**
 * @param {string} config_json
 * @returns {string}
 */
export function normalDuelInitialState(config_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(config_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.normalDuelInitialState(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}

/**
 * @param {string} config_json
 * @param {string} state_json
 * @returns {string}
 */
export function normalDuelLegalActionCodes(config_json, state_json) {
    let deferred4_0;
    let deferred4_1;
    try {
        const ptr0 = passStringToWasm0(config_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(state_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ret = wasm.normalDuelLegalActionCodes(ptr0, len0, ptr1, len1);
        var ptr3 = ret[0];
        var len3 = ret[1];
        if (ret[3]) {
            ptr3 = 0; len3 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred4_0 = ptr3;
        deferred4_1 = len3;
        return getStringFromWasm0(ptr3, len3);
    } finally {
        wasm.__wbindgen_free(deferred4_0, deferred4_1, 1);
    }
}

/**
 * @param {string} config_json
 * @param {string} position_json
 * @returns {string}
 */
export function normalDuelPositionKey(config_json, position_json) {
    let deferred4_0;
    let deferred4_1;
    try {
        const ptr0 = passStringToWasm0(config_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(position_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ret = wasm.normalDuelPositionKey(ptr0, len0, ptr1, len1);
        var ptr3 = ret[0];
        var len3 = ret[1];
        if (ret[3]) {
            ptr3 = 0; len3 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred4_0 = ptr3;
        deferred4_1 = len3;
        return getStringFromWasm0(ptr3, len3);
    } finally {
        wasm.__wbindgen_free(deferred4_0, deferred4_1, 1);
    }
}

/**
 * @returns {string}
 */
export function normalDuelRuleset() {
    let deferred1_0;
    let deferred1_1;
    try {
        const ret = wasm.normalDuelRuleset();
        deferred1_0 = ret[0];
        deferred1_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
    }
}

/**
 * @param {string} request_json
 * @returns {string}
 */
export function normalDuelSearchFor(request_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(request_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.normalDuelSearchFor(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}

/**
 * @param {string} request_json
 * @returns {string}
 */
export function normalDuelSearchNodes(request_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(request_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.normalDuelSearchNodes(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}

/**
 * Record layout constants, so the JS driver never hard-codes a stride.
 *
 * This is also the ONLY thing that tells a driver which record shape it is
 * looking at, and that is deliberate. The obvious alternative — a
 * `recordVersion` on [`SelfPlayOptionsDto`] — would have to be sent to get v2
 * records, and a key sent unconditionally to an engine that predates it is the
 * failure this project has already paid for once: the DTO refuses unknown
 * fields, so every shard dies at construction with `invalid_options` before the
 * first game. So nothing new crosses the boundary INWARD. The engine emits the
 * widest record it knows, says so here, and the driver dispatches on the
 * answer. New driver against an old engine reads `stateFields: 0` (absent) and
 * writes a v1 shard; old driver against a new engine trips its own
 * `recordFloats === features + 2*policy + 1` assertion and stops. Neither can
 * write a mis-shaped shard.
 *
 * `stateFields` and `windowFields` are new keys in the OUTPUT, which is safe:
 * this is parsed with `JSON.parse`, and no consumer asserts an exact key set.
 * @returns {string}
 */
export function normalDuelSelfPlayLayout() {
    let deferred1_0;
    let deferred1_1;
    try {
        const ret = wasm.normalDuelSelfPlayLayout();
        deferred1_0 = ret[0];
        deferred1_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
    }
}

/**
 * @returns {string}
 */
export function normalDuelVersion() {
    let deferred1_0;
    let deferred1_1;
    try {
        const ret = wasm.normalDuelVersion();
        deferred1_0 = ret[0];
        deferred1_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
    }
}

/**
 * Batched self-play across the wasm boundary, **without JSON on the hot path**.
 *
 * The per-step protocol is
 *
 * ```text
 * const n = batch.collect();      // features[0..n) are filled
 * // read features through a Float32Array over wasm memory, run the network,
 * // write logits into policy[0..n) and values into value[0..n)
 * batch.submit(n);
 * ```
 *
 * # The wasm-memory-growth hazard
 *
 * A JS `Float32Array` built over `WebAssembly.Memory.buffer` **detaches** the
 * moment the wasm heap grows: the old `ArrayBuffer` is replaced, and the stale
 * view reads as length 0 or throws. Detached-view reads do not surface as a
 * crash in this pipeline — they surface as all-zero features and all-zero
 * policy targets, i.e. silently corrupt training data. Two defences, both
 * required:
 *
 * 1. **Here:** every buffer the hot path touches is allocated at its final
 *    size in [`NormalDuelSelfPlayBatch::new`] and never resized —
 *    `features` (`games * 810` f32), `policy` (`games * 209` f32), `value`
 *    (`games` f32), plus the record and metadata sinks reserved to their
 *    worst case (`games * plyCap` records). Nothing on the steady-state path
 *    asks the allocator for more pages.
 * 2. **On the JS side:** `memory.buffer` identity is compared before every
 *    access and the views are rebuilt when it changes. The tree arenas still
 *    allocate as a search deepens, so defence 1 shrinks the window rather than
 *    closing it; defence 2 is what actually closes it.
 * Solve a position in which BOTH players have spent every barricade, returning
 * the optimal move and the exact result, or `null` when the position is not one.
 *
 * With no stock left the layout is frozen, so the rest of the game is a finite
 * two-pawn race that retrograde analysis settles outright. That makes a search
 * there not merely wasteful but strictly worse: it spends a full simulation
 * budget approximating a value this returns exactly. Measured on played games,
 * 18.2% of all plies are played after both stocks are gone.
 *
 * The table is solved per call. It depends only on the wall layout, so a caller
 * holding one position for a whole endgame can cache it by that layout -- but a
 * solve is milliseconds and a search at this budget is seconds, so caching is an
 * optimisation rather than a requirement.
 *
 * NOT usable when only one side is out of walls. The race is then a LOWER BOUND
 * on the side that still holds walls, since declining to place one is always
 * available to it -- so its answer may be beaten and must not be taken as exact.
 * @param {string} config_json
 * @param {string} state_json
 * @returns {string | undefined}
 */
export function solveZeroStock(config_json, state_json) {
    const ptr0 = passStringToWasm0(config_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ptr1 = passStringToWasm0(state_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len1 = WASM_VECTOR_LEN;
    const ret = wasm.solveZeroStock(ptr0, len0, ptr1, len1);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    let v3;
    if (ret[0] !== 0) {
        v3 = getStringFromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
    }
    return v3;
}
function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg___wbindgen_throw_344f42d3211c4765: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbg_now_e302d8362ed7ad16: function() {
            const ret = performance.now();
            return ret;
        },
        __wbindgen_cast_0000000000000001: function(arg0, arg1) {
            // Cast intrinsic for `Ref(String) -> Externref`.
            const ret = getStringFromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            const offset = table.grow(4);
            table.set(0, undefined);
            table.set(offset + 0, undefined);
            table.set(offset + 1, null);
            table.set(offset + 2, true);
            table.set(offset + 3, false);
        },
    };
    return {
        __proto__: null,
        "./quoridor_zero_normal_duel_bg.js": import0,
    };
}

const NormalDuelSearchFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_normalduelsearch_free(ptr, 1));
const NormalDuelSelfPlayBatchFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_normalduelselfplaybatch_free(ptr, 1));

function getArrayF64FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat64ArrayMemory0().subarray(ptr / 8, ptr / 8 + len);
}

function getArrayI32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getInt32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayU32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

let cachedFloat64ArrayMemory0 = null;
function getFloat64ArrayMemory0() {
    if (cachedFloat64ArrayMemory0 === null || cachedFloat64ArrayMemory0.byteLength === 0) {
        cachedFloat64ArrayMemory0 = new Float64Array(wasm.memory.buffer);
    }
    return cachedFloat64ArrayMemory0;
}

let cachedInt32ArrayMemory0 = null;
function getInt32ArrayMemory0() {
    if (cachedInt32ArrayMemory0 === null || cachedInt32ArrayMemory0.byteLength === 0) {
        cachedInt32ArrayMemory0 = new Int32Array(wasm.memory.buffer);
    }
    return cachedInt32ArrayMemory0;
}

function getStringFromWasm0(ptr, len) {
    return decodeText(ptr >>> 0, len);
}

let cachedUint16ArrayMemory0 = null;
function getUint16ArrayMemory0() {
    if (cachedUint16ArrayMemory0 === null || cachedUint16ArrayMemory0.byteLength === 0) {
        cachedUint16ArrayMemory0 = new Uint16Array(wasm.memory.buffer);
    }
    return cachedUint16ArrayMemory0;
}

let cachedUint32ArrayMemory0 = null;
function getUint32ArrayMemory0() {
    if (cachedUint32ArrayMemory0 === null || cachedUint32ArrayMemory0.byteLength === 0) {
        cachedUint32ArrayMemory0 = new Uint32Array(wasm.memory.buffer);
    }
    return cachedUint32ArrayMemory0;
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function passArray16ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 2, 2) >>> 0;
    getUint16ArrayMemory0().set(arg, ptr / 2);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passStringToWasm0(arg, malloc, realloc) {
    if (realloc === undefined) {
        const buf = cachedTextEncoder.encode(arg);
        const ptr = malloc(buf.length, 1) >>> 0;
        getUint8ArrayMemory0().subarray(ptr, ptr + buf.length).set(buf);
        WASM_VECTOR_LEN = buf.length;
        return ptr;
    }

    let len = arg.length;
    let ptr = malloc(len, 1) >>> 0;

    const mem = getUint8ArrayMemory0();

    let offset = 0;

    for (; offset < len; offset++) {
        const code = arg.charCodeAt(offset);
        if (code > 0x7F) break;
        mem[ptr + offset] = code;
    }
    if (offset !== len) {
        if (offset !== 0) {
            arg = arg.slice(offset);
        }
        ptr = realloc(ptr, len, len = offset + arg.length * 3, 1) >>> 0;
        const view = getUint8ArrayMemory0().subarray(ptr + offset, ptr + len);
        const ret = cachedTextEncoder.encodeInto(arg, view);

        offset += ret.written;
        ptr = realloc(ptr, len, offset, 1) >>> 0;
    }

    WASM_VECTOR_LEN = offset;
    return ptr;
}

function takeFromExternrefTable0(idx) {
    const value = wasm.__wbindgen_externrefs.get(idx);
    wasm.__externref_table_dealloc(idx);
    return value;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true, fatal: true });
cachedTextDecoder.decode();
const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(ptr, len) {
    numBytesDecoded += len;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true, fatal: true });
        cachedTextDecoder.decode();
        numBytesDecoded = len;
    }
    return cachedTextDecoder.decode(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

const cachedTextEncoder = new TextEncoder();

if (!('encodeInto' in cachedTextEncoder)) {
    cachedTextEncoder.encodeInto = function (arg, view) {
        const buf = cachedTextEncoder.encode(arg);
        view.set(buf);
        return {
            read: arg.length,
            written: buf.length
        };
    };
}

let WASM_VECTOR_LEN = 0;

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedFloat64ArrayMemory0 = null;
    cachedInt32ArrayMemory0 = null;
    cachedUint16ArrayMemory0 = null;
    cachedUint32ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = module.ok && expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module) {
    if (wasm !== undefined) return wasm;


    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module);
}

async function __wbg_init(module_or_path) {
    if (wasm !== undefined) return wasm;


    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('quoridor_zero_normal_duel_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports();

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync, __wbg_init as default };
