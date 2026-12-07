# Net ablations under a fixed compute budget

Written 2026-09-07. This plan tests the levers in NET-LEVERS-RESEARCH.md.

## 1. Timing and sequencing

On September 5–6 an iteration took 9 minutes in isolation and 13 minutes when
arms ran together. The estimate for a full wave was 13–15 minutes per
iteration. Thirty iterations would take 4.5–5 hours alone or 7–8 hours in a wave. The reset, categorical value
and trunk pooling arms could start first. Solver rescoring needed a separate
control on the same engine build.

## 2. Design rules (carried over, all measured this week)

- Every arm warm-starts from pool-085 with the exact `wp-ctl` recipe (512 sims, width 6, dose
  0.024, window 15, fixed engine `wasm-v3fix`), 30 iterations, ONE lever each.
- The controls already exist and cost nothing: `ws512w6f-030` and `ws512w6f2-030`. They differ
  by 17 Elo on the same opponent, which is the arm-to-arm offset on a sound instrument.
- Read = head to head against BOTH controls at iteration 30, 512 pairs, book 200, batch 64,
  stamps checked in the artifact. Never the 085 column, never a single control.
- **PASS** = positive against both controls, at least one CI excluding zero, the other's lower
  bound ≥ −5. **NULL** otherwise. An arm is a result only after PASS; before that it is a
  hypothesis (READ 15 is why).
- A wave's arms compose only if each PASSED alone.

## 3. Implementation (starts now, node-independent)

| # | change | where | size | unblocks |
|---|---|---|---|---|
| 1 | `--reset-heads`: re-init policy + value heads, drop their Adam state, keep trunk + trunk moments | `train.py`, `QZ_RESET_HEADS` | small | A-ii |
| 2 | HL-Gauss categorical value head (51 bins over [−1, 1], σ = 0.75 bin), CE loss; exporters emit the expectation so serving is unchanged | `model.py`, `train.py`, exporters | medium | B |
| 3 | Solver rescoring at game end: walk back from the terminal while both stocks are 0, call the zero-stock solve (#37), rewrite `z` for those plies; stamp `rescoredPlies` in shard stats | `batched-selfplay.mjs` | medium | C |
| 4 | Trunk global pooling in blocks 5/10/15 (mean, mean×width, max → BN/ReLU/FC → per-channel bias), FC zero-initialised so the net starts identical to 085 | `model.py`, exporters | medium | D |

Start with the reset arm. Each remaining arm launches
when its guard tests pass. A staggered wave is fine — every arm is judged at its own
iteration 30 against the same fixed controls. Each change ships with a sabotage-checked guard.

## 4. Waves

**Wave 1 — the four Tier-1 levers (estimated 7–8 h).**

| arm | lever | control | isolates |
|---|---|---|---|
| `nl-reset` | A-ii heads reset | ws512w6f / f2 | the warm-start basin |
| `nl-cat` | B categorical value head (a fresh head by construction) | **`nl-reset`** + the two controls | head type, given a reset |
| `nl-solve` | C solver-rescored z | ws512w6f / f2 | label truth |
| `nl-gpool` | D trunk pooling, zero-init | ws512w6f / f2 | architecture |

Schedule evaluation after training. The Python GIL limited inference throughput.
Sequential evaluation was estimated at one hour per match (eight hours for
eight matches), compared with 15 minutes per match at higher throughput.

**Wave 2 — conditional on Wave 1 (7–8 h + reads).**
- Combine every PASS into one arm; keep each PASS running alone as its own replicate.
- Choose subsequent arms from Tier 2, one lever each: F past-checkpoint opponents (needs
  per-side routing in `batched-selfplay.mjs`; `ab-match.mjs` already has it), G aux heads
  re-read on the fixed engine (flag exists), H window 15 → 30.

**Wave 3 — strategic, only with evidence.**
- E bigger net: warm-startable via function-preserving widening (duplicate channels, halve
  outgoing weights, BN stats copied) so it stays a 30-iteration arm rather than a from-scratch
  campaign; run with C on; pre-registered failure mode = early-game loss rising (inverse
  scaling). 2× width = 2× server time per iteration → ~25 min/iter on a shared node.
- A-i from scratch on the fixed engine: hundreds of iterations at ~9 min = days of the whole
  node. Run only if `nl-reset` PASSES (then the basin is real and worth the full escape) —
  otherwise the cheaper reset already answered it.

## 5. Timeline

Allow roughly one week for staggered arms and overnight reads. Gate the second wave on the first wave’s controlled matches.

## 5b. As executed (2026-09-07/08)

The plan survived contact in outline and was wrong in three places worth recording.

**The wave is five arms, not four.** Solver rescoring needs a SAME-ENGINE CONTROL. Its
engine (`wasm-v3solve`, main@#39) carries all of #37 -- the batched-halve correctness fix
among it -- while every other arm and both existing controls run `wasm-v3fix`. Comparing
across those two lineages would confound the lever with the engine, which is precisely
the error that voided a fortnight of this campaign. So `nl-solve` runs beside
`nl-solvec`, identical except for `QZ_RESCORE_SOLVED`. The added control required a second wave.

**Item 4's cost was underestimated twice.** It is engine-side, not a pass in the shard
writer: `z` is written by `finish()` in selfplay.rs, so it became a Quoridor Zero PR plus a
wasm rebuild and a stage at a NEW path (never under a live arm). And item 2's and item
4's blob export needed the manifest's `formatVersion` bumped to 2 so a classic reader
refuses loudly instead of misreading a well-formed file describing a different network.

**What actually broke, and it was none of the levers.** Both architecture arms died at
their first training with `The size of tensor a (3) must match the size of tensor b
(128)`. Adam's state is keyed by INDEX into the parameter list, and the optimizer loader
restored it positionally on its own documented assumption that new parameters occupy the
tail -- true of the aux heads and of nothing else. A pooling block's parameters are
interleaved into the trunk, so every index after it shifts and each restored moment
lands on a different weight than the one it was measured for. Every test built a FRESH
optimizer, so the tests missed the warm-start path used by the ablation.

That is the shape of nearly every defect this week: the component works, the path that
reaches it does not. The counter-measure that keeps paying is a PROOF-OF-ARMING number
whose zero is distinguishable from its absence -- `rescoredPlies` reads null when the
engine cannot answer, 0 when it answered "never fired", and 27 when it fired.

The reset arm launched first. Categorical value and trunk pooling followed. Solver rescoring and its matched control ran together when capacity became available.

## 6. Stops (mechanical, pre-registered)

- An arm whose iteration-1 target entropy or support differs from the controls' (0.31 / 70.2)
  by more than the fixed-engine spread is halted and its lever inspected before iteration 5.
- Any read whose artifact lacks `book=200, batchA=64, batchB=64` is discarded unscored.
