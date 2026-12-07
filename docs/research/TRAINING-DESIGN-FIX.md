# Fixing the training design — plan and validation

2026-08-09. Companion to APPROACH.md (history), STABILIZERS.md (the mitigation
era), NEXT-RUN-PLAN.md (phase log). This document supersedes the stabilizer
framing: the warm-start decay is not a small-scale property to be damped, it is
the signature of an amplifier mis-parameterised by ~e^5 against the reference
implementation, running in a loop with no error-correction channel that
survives confidence. Both are fixable, and both fixes have published existence
proofs. This plan makes our loop match them and validates every layer.

## The verdict being implemented

Self-play learning demonstrably works (AZ, MuZero, KataGo, Gumbel MuZero at
n=16 on 9x9 Go). A loop that reliably degrades under persistence therefore has
a defect, and ours is located, with evidence:

1. **The policy target's sharpening is unbounded and ~e^5 too hot.** We apply
   `sigma(q) = (50 + maxN) * 1.0 * q` to RAW completed-Q in [-1, 1]: logit-boost
   span ~160. The reference (mctx `qtransform_completed_by_mix_value`) min-max
   rescales completed-Q to [0, 1] per node and uses `value_scale = 0.1`: span
   ~8. Fitting the net to pi' multiplies prior ratios by `exp(delta sigma)`
   per iteration, so this is not a 20x difference in sharpness — it is
   exponential divergence between our trajectory and the paper's. Measured
   signature: under warm start, target support falls monotonically
   (0.988 -> 0.964 over 40 iterations, every bucket) and H(target) with it,
   while 180 from-scratch iterations — which re-randomise the prior and so
   break the feedback loop — oscillate flat at support 0.996. Same code, same
   data; only prior carry-forward differs.
2. **Unvisited actions are completed with the raw root value, not v_mix.**
   Biased completion for the ~48 of ~64 legal moves the search never touches;
   whenever the value head runs hot relative to visited Qs (it does, when
   drifting), the unconsidered set is crushed wholesale. The reference
   interpolates: `v_mix = (v_raw + N * (sum_visited pi(a) q(a) / sum_visited
   pi(a))) / (1 + N)`.
3. **Every falsification channel decays with confidence.** Gumbel noise acts on
   logits, so sharpened logits mute it. There is no Dirichlet floor. Game
   diversity contracts as pi' sharpens (openings are sampled FROM pi'), so the
   value head's z data narrows exactly when its errors matter most. The
   systems this loop imitates all carry a confidence-independent channel:
   Dirichlet-forever (AZ), reanalyse (MuZero), forced playouts (KataGo).

Supporting evidence that the knobs are second-order, from the a1-a4 ablation:
steps 800 -> 300 produced IDENTICAL decay per gradient step (val -0.0030 vs
-0.0032, H -0.0078 vs -0.0074 per 1000 steps); extra pi'-temperature sampling
made decay WORSE (it samples an over-peaked distribution — amplification, not
exploration); the anchor slowed the exponential ~4x without changing its sign.

## Changes

### D1. Adopt the reference qtransform (the fix that matters most)

In `rust/normal-duel-core/src/puct.rs`, replace the raw-Q sigma
application for BOTH the halving ranking and the improved policy with:

    completed = completed_q(edge)                    # D2's v_mix for unvisited
    rescaled  = (completed - min) / max(max - min, eps)    # per-node min-max
    boost     = (c_visit + max_visits) * value_scale * rescaled
                c_visit = 50, value_scale = 0.1, eps = 1e-8

One expression, used in both places, as today — the drift-prevention property
is kept. **Honesty note: this CHANGES search decisions**, not just targets.
Halving ranks by `g + logit + sigma(q)`; compressing sigma changes the relative
weight of Q against prior+noise in that sum. There is no bit-parity bridge from
v2 to v3, by design. The correctness anchor moves from "identical to our old
JS" to "identical to mctx" (V0) plus the property suite (V1). Degenerate case
that MUST hold: all completed-Q equal (min == max) => rescaled defined (eps
guard), sigma constant => pi' EXACTLY the renormalised prior. A search that
learned nothing must sharpen nothing.

### D2. v_mix completion

`completed_q()` for an unvisited root action returns v_mix per the formula
above instead of the raw root value. Already stubbed as "the one-place swap" in
the code. The formula transcribed here is our reading of the paper; **the mctx
goldens are the authority** (V0), and any discrepancy resolves toward mctx.

### D3. Dirichlet root floor (flagged, ablated, not assumed)

`P'(a) = (1 - eps) * p(a) + eps * eta_a`, `eta ~ Dir(alpha)`, root only,
before the Gumbel draws. Defaults `eps = 0.25`, `alpha = 10 / mean_legal`
(~0.15 here), both as SelfPlayOptions with `eps = 0` meaning byte-for-byte
absent. The Gumbel paper removed Dirichlet and our fixed-sigma arm runs
without it first — this is implemented as an option so b1/b2 (below) measure
whether the qtransform alone restores a non-decaying exploration floor.

**Determinism constraint (this is the sharp edge):** gamma sampling for
alpha < 1 uses rejection, which consumes a VARIABLE number of draws. The
codebase's contract is that the main stream's offset is a pure function of the
ply index. The Dirichlet therefore gets its OWN Lcg32, keyed
`mix(game_seed, ply, DIRICHLET_TAG)`, and never touches the main stream. With
eps = 0 no draw is taken from anywhere and the game is bit-identical to a
build without D3 (V1.5).

### D4. AZ-classic control arm (the design-level control)

A `RootMode::Classic` in PuctParams: plain PUCT at the root (the non-root
`select_edge` already exists), no candidate set, no halving; target =
`N(a) / sum N` over root visits; Dirichlet per D3; played move sampled from
visit counts for T_MOVES plies then argmax. Run at 512 sims, where visit-count
targets are informative (bounded at <= 1.0 concentration, every unit of
sharpness paid for by a real tree descent that can contradict the prior).
~150 LOC + tests. Self-play cost ~4x per position; ~450 s/iteration at one
GPU — acceptable for a control.

### D5. Deferred: value-evaluation honesty (trigger-gated)

NOT in this round, to keep the delta interpretable: BN running-stat drift
under narrow windows, z-diversity (games are near-deterministic after
T_MOVES), reanalyse-lite, auxiliary targets. **Trigger:** if b1-b3 ALL still
decay on the V3 criteria, the target fix was insufficient and this layer is
next. One cheap instrument DOES ride along in the engine PR: per-game action
digests exposed by the batch (`gameDigests()`), so the worker summary carries
`uniqueGameFraction` — diversity collapse is a predicted mechanism in both
failure stories and we currently cannot see it.

### Held fixed, deliberately

Value target z, window 8 + anchor-200 at ~16%, warm steps 800, lr 2e-4, seed
iter-200. Everything the ablation showed to be second-order
stays constant so the ONLY moving part is the target/search design.

## Validation

Layered; each layer gates the next. Nothing advances on green-by-assumption.

### V0. Cross-implementation goldens (the authority)

Generate fixtures from mctx itself (CPU jax in a scratch venv;
`scripts/gen-qtransform-goldens.py` in the project, fixtures committed as JSON
under `rust/normal-duel-core/tests/fixtures/`): for ~200 synthetic roots
covering priors x visit-counts x q-values x maxN grids, record mctx's
completed values, transformed values, and `action_weights`. Rust test asserts
our completed-Q (D2), qtransform (D1) and pi' match within 1e-6 (f64).
Edge cases pinned explicitly: all-unvisited root; exactly one visited action;
all Qs equal (min == max); negative Qs; single legal action; maxN = 0;
alpha-shaped priors with zero mass on visited actions (v_mix denominator
guard). **PASS = all fixtures within tolerance. Any mismatch resolves toward
mctx, then regenerate.**

### V1. Property suite (Rust unit tests)

1. **Bounded sharpening:** for ALL inputs, `max_a pi'(a)/p(a) <=
   exp((50 + maxN) * 0.1)` — and with the old sigma this asserts FALSE on a
   counterexample kept in the test, so the test fails if anyone reverts D1.
2. **No-signal => no sharpening:** equal completed-Q => pi' == renormalised
   prior exactly (f64 equality after normalisation).
3. **v_mix interpolation:** v_mix lies between v_raw and the visited
   prior-weighted mean; N = 0 => v_raw; N -> large => weighted mean.
4. **Distribution contract unchanged:** pi' sums to 1 within loader tolerance,
   exact 0.0 at illegal codes, one-hot for single-legal (the existing tests,
   re-pointed at v3).
5. **Dirichlet determinism:** eps = 0 => bit-identical records to a build
   without D3 (fixture game); same seed + same eps => identical games across
   two runs; eps > 0 consumes ZERO draws from the main stream (stream-offset
   fixture from the existing exploration tests).
6. **Classic mode:** visit-count target support == visited actions only;
   concentration <= 1; Dirichlet applied at root only; temperature sampling
   draw-count contract identical to visitTemperature's.
7. Version split: `PUCT_SEARCH_VERSION = v3`, JS reference frozen at v1, the
   existing freeze test extended (JS at v1 AND Rust != v1 AND Rust != v2).

### V2. Fixed-net target-shape A/B (shardstat, before any training)

Regenerate 8 shards from the SAME frozen net (iter-200) under old and new
targets, same seeds. `training/distributed/shardstat.mjs` both; record actuals as the
acceptance baseline. Expected direction (measured old-target baseline in
parentheses): meanTop1 DOWN (0.599), meanTargetEntropy UP (1.72), support flat
(0.995), topTieFraction still < 0.05. **PASS = all four directions hold.** If
top1 barely moves, D1 is mis-wired — stop and debug before burning GPU-days.

### V3. The signature test (15 warm iterations per arm, ~45 min each)

The defect's observable is monotone support/entropy decay under warm start.
Four arms, all from iter-200, all on the a1 recipe except the design delta:

| arm | design |
|---|---|
| b1-paper | D1 + D2, no Dirichlet (the faithful Gumbel recipe) |
| b2-paper-dir | b1 + D3 (eps 0.25) |
| b3-az-classic | D4 (512 sims, visit-count targets, Dirichlet) |
| b4-control | current v2 recipe — the reference decay curve, re-measured concurrently |

Measured on iterations 3-15 (window fill excluded), from the runlog fields
that already exist:

- **Support slope:** control measured -0.0006/iter. PASS = slope not
  significantly < 0 (95% CI includes 0) AND total drop < 0.5% absolute.
- **H(target) slope:** control measured about -0.006/iter. Same criterion.
- **Value loss:** stays above 0.30 (control decays through it).
- **KL(target || net):** in [0.3, 1.2] — a collapse toward 0 is floor-pinning
  returning; an explosion means the target moved further than the net can
  follow (b3 will legitimately read differently; record, don't gate, for b3).
- **uniqueGameFraction** (new instrument): not monotone-decreasing.
- Guards: the health-guard policy-rise tolerance is recalibrated FIRST from
  b4's measured healthy distribution (a1 base rate: policy loss rose in 15/40
  clean iterations, magnitudes to +0.15; a4's genuine event was +0.23; set
  tolerance at control P99, env-overridable per arm) — so arms are not killed
  by from-scratch-era thresholds, which cost two arms in the last round.

### V4. Strength gate (the only verdict that counts)

Winning arm(s) run to 40 iterations with milestones at 10/20/30/40 (100 games,
breaker armed, reference semantics unchanged). Seed measured 83/76/61 —
regression-to-mean expected, so:

- **No-cliff:** fixed-reference score >= 0.60 at every milestone through 20 (the v2 recipe fell
  to 0.52 by 30 and 0.39 by 40 from this seed).
- **Hold:** by iteration 40, fixed-reference score within 5 points of the seed's TRUE level
  (estimate ~0.70 after winner's-curse correction), i.e. >= 0.65.
- **Climb (the actual goal):** any milestone > 0.76 with CI excluding 0.64
  (the from-scratch attractor) is the first evidence of a working ratchet.

### V5. Decision rules (pre-committed, so results can't be re-argued)

| outcome | conclusion | next action |
|---|---|---|
| b1 passes V3+V4 | design was right, mis-parameterised | b1 is the recipe; b2 ablation decides Dirichlet |
| b1 fails, b2 passes | qtransform necessary but not sufficient; floor required | b2 is the recipe |
| b1+b2 fail, b3 passes | pi'-iteration does not survive our data budget | say so in APPROACH.md; adopt classic; revisit Gumbel only with reanalyse-class machinery |
| all four decay | target fix insufficient — evaluation pathway is binding | trigger D5; suspect value/z/BN, not policy |
| b4 fails to reproduce decay | prior conclusions unsound; stop everything | re-examine the a1 evidence before any further change |

### V6. Mechanical gates (all pre-existing, all must stay green)

`cargo test --workspace` / clippy `-D warnings` / fmt; `npm test`; wasm rebuilt
and staged WITH a 2-iteration cluster smoke before any arm (the last rebuild
surfaced `contradictory_exploration` — every engine rebuild picks up all
intervening engine changes, not just the intended one); `shardstat` PASS on the
smoke's play shards; unified `/train` smoke unchanged.

## Sequencing and cost

1. Goldens generator + fixtures (V0 harness first — it drives D1/D2). ~half day.
2. D1 + D2 + V1 tests; wasm; V6 smoke. ~half day.
3. V2 fixed-net A/B. ~1 hour.
4. D3 + D4 + their V1 tests. ~1 day (the gamma/RNG isolation and classic mode
   are the bulk).
5. Guard recalibration from b4; launch b1-b4; V3 read at
   ~45 min; V4 on survivors (~3 h + milestones).

The measurement phase was estimated at roughly half a day, with the
interpretation of each outcome fixed before the run.

## Risks stated plainly

- v3 has NO parity bridge to v2 (search decisions change with sigma). Anything
  comparing across the boundary (driver-parity diagnostic, old checkpoints'
  self-play behaviour) compares different searches. Mitigation is V0+V1, and
  the version-split test makes silent reversion impossible.
- The v_mix formula transcribed here could be subtly wrong; that is WHY the
  goldens are the authority and the formula is not hand-verified arithmetic.
- b3 at 512 sims changes two things vs b1 (root algorithm AND budget); it is a
  control for the DESIGN question, not a clean single-variable arm. If b3 is
  the only survivor, a follow-up at matched 128 sims separates budget from
  algorithm before adoption.
- 15 iterations of leading indicators have exactly two validating episodes
  behind them. V4 exists because V3 alone is not proof, and the decision table
  binds us to that discipline.
