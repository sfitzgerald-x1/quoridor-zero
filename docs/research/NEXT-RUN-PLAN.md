# Next-run cleanup plan

Work to land before starting qz7. Companion to APPROACH.md, which holds the
history and the evidence; this doc holds only what changes, why, and how each
change is verified. Written 2026-08-08 from the loop review; measurements cited
here were taken live against qz6 that night.

## Implementation status (2026-08-08)

| section | state |
|---|---|
| P0 | **done** — loop stopped, warm start disarmed, qz6 quarantined, diagnostic landed |
| W1 Rust (completed-Q targets) | **done** — branch `completed-q-targets`, full suite green |
| W1 observability | **done** — KL logged, target shape in the runlog, two new dashboard panels |
| W2 guards | **done** — halt marker verified against the live cluster |
| W3 runlog truthfulness | **done** |
| W4 prep (plumbing only) | **done** — `QZ_TRAIN_LR` reaches the trainer, steps scale with window fill |
| Smoke run + acceptance | **done** — `shardstat.mjs` PASS on real cluster self-play; caught 2 latent bugs |
| Run readiness | **done** — the qz7 run used the updated WASM engine and trainer |
| Phase A | **done** — attractor moved to ~65/62/48 vs the old 52/44/32 (15 milestones) |
| Phase B | **done** — LR probe re-run on clean targets; 2e-4 selected |
| Phase C | warm start from iteration 183 (seed iter-180) — decayed, breaker halted at 193; superseded by the anchored-window arm |
| Phase D (opponent pool) | **not started** — revisit once C's strength trend is measured |


Pre-fix baseline (all 40 shards of qz6 iteration 13, `training/distributed/shardstat.mjs`):

    meanLegal 41.0   meanNonzeroTarget 8.3   supportRatio 0.20
    meanTargetEntropy 1.50   topTieFraction 0.72   VERDICT: FAIL

The same tool is the acceptance gate for the new targets. Run it against a
`play/` directory — never `boot/`, whose one-hot distillation targets fail these
thresholds by design.

## The findings this plan exists to fix

1. **The policy target discards the search's decision.** `policyTarget` is the
   normalised visit distribution of the Gumbel considered set, and under
   sequential halving visit counts are set by the *schedule*, not by move
   quality: at sims=128 / considered=16 the rounds spend 16×2, 8×4, 4×8, 2×16,
   so the two finalists get 30 visits each regardless of which one won or by
   how much. Measured on a live qz6 iter-013 shard: the commonest target is the
   literal schedule ladder `[.2344, .2344, .1094, .1094, .0469, .0469]`;
   **top1 == top2 exactly in 75.5% of positions**; 8.2 nonzero targets against
   40.4 legal moves. Policy CE is pinned at the ladder's entropy (~2.26 nats
   for m=16) — every training-loss number across qz4-qz6, and the entire LR
   probe, sits at that floor. The plateau is not a data-volume, sims, or LR
   problem: each iteration's data simply contains almost no policy-improvement
   signal, and 4000 steps from random absorbs all of it. That fixed point is
   the 52/44/32 attractor.
2. **Warm start adds memory without adding signal.** With the floor-pinned
   policy objective providing no restoring force, three things compound:
   thin-window over-replay right after a restart (4000×256 ≈ 11-15 epochs at
   constant Adam 2e-3 when the window holds one iteration), the z-only value
   objective converging on degenerate self-consistent outcomes (games 71→53
   plies, value loss pinned 0.12-0.18, draws→0), and search Q inheriting the
   wrong values. From-scratch training escaped this only because
   re-randomising every iteration is an accidental trust region. qz6's live
   iteration 1 warm-started the seed **on the seed's own games** and still
   collapsed to 0/1/0 by iteration 10 — so this is the objective, not (only)
   a weak-teacher effect. Answers open question 1 in APPROACH.md.
3. **No safety system can stop the loop.** The data-health guard HALTED twice
   on 2026-08-08 (23:47:04Z, 00:04:55Z). The loop restarted about 10 seconds
   later each time. Since `HEALTH_STRIKES` lived in memory, each restart
   reset the count. The 3-consecutive-failures STOPPING at 19:05:16Z was
   relaunched the same second. Milestones are measured every 10 iterations and
   wired to nothing: the iteration-10 milestone read 0/1/0 while promotion
   continued unconditionally.

---

## P0 — before touching anything

The collapsed run stopped at 00:20Z. The run marker prevented accidental resumption and preserved all 13 checkpoints. The next run began cold. The shard diagnostic sampled across every shard and returned a failing status on malformed or degenerate targets.


## W1 — completed-Q policy targets (the fix that moves the attractor)

Train the policy toward the Gumbel improved policy instead of visit counts,
i.e. the policy-update half of the paper whose selection half is already
implemented (Danihelka et al. 2022):

    π′(a) ∝ exp( logit(a) + σ(completedQ(a)) )   over ALL legal a
    completedQ(a) = Q(a)        if the root edge was visited
                  = root value  otherwise
    σ(q) = (c_visit + max_b N(b)) · c_scale · q   — sigma() as already written

- [x] `rust/normal-duel-core/src/puct.rs`: extend `PuctResult` with the
      improved policy over all root edges (priors, per-edge Q, root value, and
      max visits are all present in `result()`). Note `logit(a)` here is
      `js_log(prior.max(POLICY_FLOOR))` — same floor as `seed_candidates`.
- [x] `rust/normal-duel-core/src/selfplay.rs` `complete_move`: write π′ as
      `policyTarget` instead of `effective_visit_counts()`. The played move is
      unchanged (still the halving winner / temperature sample); only the
      recorded target changes.
- [x] Bump `PUCT_SEARCH_VERSION`. Decide: update the JS reference search to
      match, or freeze it and scope the parity suite to the frozen version.
      Either is fine; silent divergence is not.
- [x] Trainer contract check: π′ is a distribution over legal codes, so the
      loader's sums-to-1 / zero-on-illegal validation passes unchanged.
      `TARGET_SMOOTH` becomes obsolete — leave the flag at 0 and note it.
- [x] Temperature-phase sampling (`sample_visit_temperature`) now samples from
      π′ rather than the visit ladder. That is the paper's own recommendation
      for the played move at low budgets; accept, and note it in APPROACH.md.
- [x] Rebuilt wasm; parity/property suites green; `train.py --overfit` green.
      `cargo test --workspace` 128 passed / 0 failed, `cargo clippy -D warnings`
      and `cargo fmt --check` clean, `npm test` 198 passed / 0 failed (includes
      the wasm wrapper parity against the freshly built candidate).
      Landed on branch `completed-q-targets`, one commit, main untouched.

Acceptance, on the first shard of a smoke run (`training/distributed/shardstat.mjs`):
mean nonzero ≈ mean legal; top1==top2 fraction < 5%; target entropy varies by
position instead of clustering at ladder constants.

**MET.** Smoke run `qz7smoke` iteration 2 — real cluster self-play, 8 PUCT
shards at sims=128 / maxConsidered=16, evaluated on the GPU inference server:

| | qz6 iter-013 (before) | qz7smoke iter-002 (after) |
|---|---|---|
| mean legal | 41.0 | 37.9 |
| mean nonzero target | 8.3 | **36.6** |
| support ratio | 0.20 | **0.967** |
| top1 == top2 | **0.72** | **0.000** |
| target entropy (stdev) | 1.50 (0.67) | 0.76 (1.17) |
| **KL at end of training** | **~0, floor-pinned** | **0.835** |
| `shardstat.mjs` verdict | FAIL | **PASS** |

The KL is the one that matters: the policy loss now has a substantial learnable
component instead of sitting at the target's own entropy. Everything else in
that iteration also behaved — `outcomes {win: 63, draw: 1, ongoing: 0}` and
`drawRate 0.0156` are the first non-zero outcome numbers any PUCT iteration has
ever reported (the W3 fix), publish confirmed `serving qz7smoke-iter-002`, and
the iteration closed OK.

While in there, make the floor visible forever after:

- [x] `train.py`: logs the KL gap per logged step, as
      `step N policy P value V wd D H(target) H kl KL` — the floor itself is
      logged beside the gap, since KL alone does not say where the floor sits.
      Computed only on steps that are already logged, and the four scalars go
      through one `torch.stack().tolist()`, so a logged step now costs one
      device sync instead of the three it paid before.
- [x] `finalize.mjs`: emits `meanTargetEntropy`, `meanNonzeroTarget`,
      `meanLegal`, `topTieFraction`, `targetSampled`, plus `trainKlEnd` and
      `trainWindowIters`. Sampled per shard (the z scan stays exhaustive because
      `zeroFraction` feeds a guard); `null` rather than 0 when unmeasurable.
- [x] Dashboard: two new panels — target support (`meanNonzeroTarget` vs
      `meanLegal`, gap shaded) and the target floor (`topTieFraction` with
      reference lines at the measured 0.755 and the 0.05 acceptance bar,
      `meanTargetEntropy` against the 2.26 ladder floor with policy CE beside
      it so the visual gap reads as the KL). Missing fields render as gaps, not
      zeros — this turned up a real pre-existing bug where `Number(null)` made
      absent values plot and tabulate as a confident `0.0`.

## W2 — guards that actually stop the loop

- [x] `HEALTH_STRIKES` persisted in `state.env` and restored by `load_state`.
- [x] `halt_run()` writes `${RUN_DIR}/HALTED` (run, iteration, reason, suggested
      pin) and `load_state` refuses to start while it exists, before it even
      reads the state file. Used by the health guard, the 3-consecutive-failures
      stop, and the milestone breaker. The reason string is sanitised before it
      reaches the shell. In “policy loss rose 2.08 -> 2.35”, an unquoted
      `>` would truncate a file named `2.35`. A delay limits repeated stop messages.
- [x] **Milestone circuit breaker**, reading `${RUN_DIR}/timeline.jsonl` from
      the shared volume rather than a local file — the loop is meant to be runnable
      in-cluster too. Halts and records the checkpoint to pin. Thresholds are
      `QZ_MILESTONE_DROP` (0.20) and `QZ_MILESTONE_MIN_BEST` (0.30), the latter
      so an early run that never got good cannot trip it.
      Eight cases verified the breaker. The qz6 scores (0.54/0.57/0.375 →
      0/0.01/0) tripped it on the drop against an archived reference AI, not included.
      Other cases cover an
      8-point dip below the trigger, torn JSON lines,
      a missing file, a single row, a recovery, and rows from iterations ahead
      of the current one.
- [x] Value-floor arming now reads `QZTRAIN window_iters=`, a machine-readable
      line the trainer emits, instead of the `ITER > TRAIN_WINDOW` proxy.
- [x] `EXCLUDE` markers written by finalize on a not-OK iteration and skipped by
      the window builder — with a loud fallback to the unfiltered window if
      excluding would leave nothing to train on (otherwise a run could ratchet
      into a state it cannot leave), and removal of the marker if that same
      iteration later finalizes healthy, so a reused directory cannot inherit a
      stale exclusion.

## W3 — runlog and stat truthfulness (small, do with W2)

- [x] `sp_totals` now sums both worker shapes, extracting by key name rather
      than by hand-counted character offsets — the offsets were what silently
      broke when the field names changed. `ongoing` is carried through to the
      runlog as `ongoingRate`, kept separate from draws. Verified against real
      output lines from both workers.
- [x] APPROACH.md records the z=0 stamping of ply-capped games, and the runlog
      now surfaces `ongoingRate` so the rate is watchable rather than inferred.

## W4 — warm start, re-derived (only after W1 is measured)

Sequencing is the experiment design: change one variable at a time.

- [ ] **Phase A — re-measure the attractor.** qz7 from scratch, everything as
      qz5 except W1 targets: fresh nets, steps=4000, same sims/considered/
      window. Run ≥30 iterations with milestones. Prediction on record: the
      from-scratch plateau itself moves above 52/44/32. If it does not, W1 was
      necessary but not sufficient — stop and re-diagnose before warm start.
- [x] **Phase B — DONE 2026-08-08**, from iter-180 on the live window at the
      Phase-C step budget (1200), same seed across rates. The old probe's
      signature reversed exactly as predicted — policy loss FELL at every rate
      where it previously rose at every rate:

      | lr | policy CE | KL | value |
      |---|---|---|---|
      | 2e-3 | 2.307 -> 2.163 | 1.057 -> 0.937 | 0.560 -> 0.485 |
      | 5e-4 | 2.307 -> 2.144 | 1.057 -> 0.919 | 0.560 -> 0.430 |
      | **2e-4** | **2.307 -> 2.139** | **1.057 -> 0.914** | 0.560 -> 0.419 |
      | 5e-5 | 2.307 -> 2.158 | 1.057 -> 0.933 | 0.560 -> 0.450 |

      2e-4 wins on both policy CE and KL; 5e-5 is undertrained at 1200 steps;
      2e-3 still falls but least. The old conclusion ("a 40x reduction barely
      helps, so the LR is not the mechanism") is formally void: those numbers
      were all floor values.
- [ ] **Phase C — enable warm start.** The machinery is BUILT and verified; this
      phase is now a config change plus a multi-iteration strength check.
      - [x] `QZ_TRAIN_LR` → `--lr`. Verified: `--lr 2e-4` reaches the trainer.
      - [x] Steps scaled by window fill (`QZ_WARM_STEPS_FULL` 1200,
        `QZ_WARM_STEPS_MIN` 300), applied ONLY when warm-starting so Phase A is
        untouched. Verified: a 1-of-5 window took 4000 → 300.
      - [x] `--require-init-optimizer` added whenever warm-starting, so a
        checkpoint without Adam moments fails loudly instead of silently
        starting them at zero. `QZ_REQUIRE_INIT_OPTIMIZER=0` is the escape hatch
        for seeding from a pre-optimizer-state checkpoint.
      - [x] `--require-init` from iteration 1, as already built.
      - [x] **Flipped 2026-08-08, qz7 iteration 183**, seeded from iter-180
        (milestone 67/73/39 — the fixed reference tied for the run's best; chosen over the
        latest checkpoint because milestones are measured and the from-scratch
        oscillation makes an unmeasured latest a lottery ticket).
        `QZ_TRAIN_LR=2e-4` from Phase B. BEST_WEIGHTS rolled back to iter-180
        AND iter-180 republished to the inference server before resuming, so
        self-play and the warm start read the same net from the first
        iteration. Verified live at iterations 183-184: steps 4000 -> 1200
        (window 5/5), `init: optimizer state restored, lr forced to 0.0002`,
        and 184 warm-started from 183 — the ratchet is chaining. First
        persisted iteration: policy 2.465 -> 2.251, KL 0.942, value 0.533,
        all healthy. The multi-iteration strength check is now running; the
        milestone at 190 is the first warm-started measurement, and the
        breaker's reference for it is 180's 67/73/39.
- [ ] **Phase D — opponent pool** (echo-chamber anchor), once B/C are stable:
      15-25% of games against a checkpoint sampled from the last K promoted
      nets. Two implementation options, decision open:
      (a) two-session routing in the batched worker — needs the wasm batch to
      expose each slot's root mover so evals route to the mover's net;
      (b) dedicated pool shards driven by the milestone eval's two-backend
      game loop — no wasm change, more CPU. Record only the candidate's own
      searches as training data. Win rate vs the pool becomes the ratchet
      metric; the inference stack's version pinning (409 path) already proves
      multi-version serving is close.

## Two latent bugs the smoke run caught

Both would have hit qz7 on its first PUCT iteration, and neither is caused by
the completed-Q change itself — they are pre-existing mismatches that only
surfaced once the wasm was rebuilt and a run was actually started.

1. **`contradictory_exploration` — every PUCT shard died at startup.** The loop
   has always sent BOTH exploration knobs: `exploration=visitTemperature`
   together with `epsilon=0.15`. The engine now rejects that combination
   outright (`PuctError::ContradictoryExploration`), deliberately — its comment
   says an old driver carrying `epsilon` and no `exploration` key must fail
   loudly rather than quietly stop exploring. The staged wasm was built
   2026-08-04 and predates the check, so the contradiction was accepted and
   ignored for every run to date. Fixed by normalising the pair in the
   orchestrator: under `visitTemperature` epsilon is forced to 0, under
   `uniformEpsilon` `T_MOVES` is forced to 0. Behaviour-neutral — neither worker
   reads the irrelevant knob in the other mode.
   **General lesson: rebuilding the wasm pulls in every engine change since
   2026-08-04, not just W1.** The remaining suite is green, but this is the
   class of thing a smoke run exists to find.
2. **The inference server pointer.** See the launch checklist above; the smoke
   run reproduced qz6's iterations 1-3 contamination exactly. Now guarded: a
   served version whose run prefix differs from the current run halts the run
   with the redeploy command, instead of degrading into a whole run of
   mislabelled data.

## Notes that came out of implementing W1

- **Parity decision: the JS reference search is frozen at `puct-az-tree-v1`.**
  `js_puct_parity.rs` compares search *decisions* — visit counts, chosen action,
  root value (bit-exact), sims used, depth, considered set — none of which moved,
  so all 1320 searches' assertions stay at full strength. Porting pi' to JS would
  mean cross-checking `Math.exp` against `f64::exp` bit for bit; `exp` is not an
  IEEE-754 operation (this is exactly why `js_math::js_log` exists, and there is
  no `js_exp`), so that is a large new correctness surface to validate a training
  target on a driver that is not the production one. A new test asserts the JS
  stays at v1 while Rust is at v2, so a silent bump either way fails.
- **`TARGET_SMOOTH` is now worse than obsolete.** Under visit-count targets it
  was a partial fix for zero-support; under pi' it would flatten the exact signal
  pi' adds. It is 0 by default in both workers and `QZ_TARGET_SMOOTH:-0` in the
  orchestrator, so it is inert. Leave it at 0.
- **Bootstrap shards are unaffected and that is correct.** `multishard.mjs`
  routes to the Rust batched worker only when `WEIGHTS_DIR` is set; bootstrap
  shards go to `cluster-selfplay.mjs`, whose target is a one-hot of the classical
  expert's move — a distillation target, never a visit ladder. So iteration 0's
  data is unchanged by W1. Corollary: **run `shardstat.mjs` against `play/`, not
  `boot/`** — a one-hot bootstrap shard fails the acceptance thresholds by
  design.
- `effective_visit_counts()` in `puct.rs` now has no callers. Left in place,
  documented as mirroring the frozen JS.

## Explicitly parked (do not bundle into this pass)

- Value-target mix (z blended with root search value) — needs a shard-format
  bump for `rootValue`; only revisit if the value floor still trips after
  W1+W4.
- `max_considered` changes. Under visit-count targets, raising it at fixed
  sims strictly flattens the ladder (m=60 gives the winner ~6% mass) — the
  opposite of the intuition in open question 3. Under completed-Q targets it
  is safe and likely mildly positive; test after Phase A, not during.
- Network size, sims, temperature schedule, window width: unchanged. KEEP_ITERS
  = 8 already accommodates a wider window later.

## Order of operations

1. [x] P0 (stop, disarm, quarantine, land diagnostic).
2. [x] W1 + its observability items. Parity handled by freezing the JS reference
   and asserting the version split, rather than porting `exp` across engines.
3. [x] W2 + W3. The breaker was dry-run against 8 synthetic timelines including
   qz6's real collapse numbers; the halt marker was verified by running the real
   script against the real cluster and watching it refuse to start.
4. [ ] Phase A (qz7 from scratch, ≥30 iterations) — measure before proceeding.
5. [ ] Phases B → C → D, each gated on the previous one's measurement.

### Generation identity before the next run

The model pointer had been configured for an earlier run. Iterations 1–3 of qz6 trained against `qz5-iter-636` despite the newer run label. A smoke run reproduced the defect: the requested generation ended in `iter-000` while the server repeatedly loaded `iter-012` from the prior run. The remedy was to require an explicit run identity, verify the served version after reload, and start new self-play only when it matched. The cold bootstrap iteration required no served network.
