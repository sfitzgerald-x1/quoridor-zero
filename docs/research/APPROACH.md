# Quoridor Zero — current approach, what has been tested, and why

Living status doc. Reflects the state of run qz6 as of 2026-08-08.

## The problem

Self-play RL for a 9x9 Quoridor-like game ("normal duel"). Strength is measured
every 10 iterations as win rate over 100 games against three fixed opponents:
`depth1` (shallow search), an archived reference AI, not included, and
`classical` (the strongest scripted engine). The archived opponent's scores
cannot be compared with the public baselines.

**The core symptom: the loop plateaus and will not exceed a fixed level.**
Measured twice, independently:

| run | regime | plateau (depth1 / fixed reference / classical) |
|---|---|---|
| qz5, iterations 30-310 | from-scratch training | 52% / 44% / 32% |
| qz6, iteration 20 | from-scratch, seeded from a 63/56/41 net | 54% / 40% / 32% |

qz6 is the informative one: it was *seeded* from a checkpoint measured at
63/56/41 and decayed to the same 52/44/32 within 20 iterations. The plateau is an
attractor, not a starting-point problem. Slopes over qz5's 280 post-bootstrap
iterations were statistically zero on all three opponents (|t| < 0.8).

## Papers we are working from

- **AlphaGo Zero** (Silver et al., *Nature*, Oct 2017). Gated self-play: a
  candidate had to beat the current best 55% over 400 games before becoming the
  self-play generator. Two networks, best and candidate. Uses Go's 8-fold board
  symmetry for augmentation.
- **AlphaZero** (Silver et al., arXiv Dec 2017; *Science*, Dec 2018). The
  successor and our primary reference. Generalised past Go to chess and shogi;
  **removed the gate**; maintains **one network updated continually**; no symmetry
  augmentation (chess and shogi have none, and neither does our engine, which is
  coordinate-absolute with no mirroring or rotation).
- **Policy improvement by planning with Gumbel** (Danihelka et al., ICLR 2022).
  Source of the Gumbel root selection + sequential halving already implemented
  here. Designed for **low simulation budgets** and proves policy improvement
  with very few sims per action. Relevant because it means our 128 sims is not
  obviously too thin, contrary to an early hypothesis in this project.

We target AlphaZero, not AlphaGo Zero: it is more recent, more general, and its
no-symmetry / single-network design matches this engine.

## Where our implementation departs from AlphaZero

**We train a fresh network from scratch every iteration.** Neither paper does
this — AlphaGo Zero trains a candidate from the best network, AlphaZero updates
one network continually. There was no resume path in `train.py` at all: no
`--init` flag, `load_state_dict` absent from the file, `build_model()`
unconditionally constructing a random net. Undocumented, and with no sign it was
deliberate.

This was the leading explanation for the plateau, and it is half right: without
carrying the network forward, the loop is a fixed-point iteration rather than a
ratchet — each net is only as good as `--steps` from random can extract from one
replay window, the games it generates are no better, and the whole thing settles
at a level.

What it does not explain is why *adding* the ratchet made things strictly worse,
twice. That took the target measurement below: from-scratch training was also
the only thing holding the run together, because re-randomising every iteration
resets both the prior that narrows the considered set and the value head that
was drifting. Warm start removes that trust region while the objective supplies
no restoring force. Both halves have to be fixed, and in that order.

## What has been tested

### Ruled out

- **Bootstrap distillation as the ceiling.** qz4 was tethered to classical-engine
  imitation at a fixed 0.25 fraction for all 246 iterations (a collapse guard
  assigned the fraction directly and `load_state` restored it). Annealed to zero
  in qz5; the plateau persisted, so the tether was not the binding constraint.
- **Measurement corruption.** Several apparent "decay" events were evals scoring
  the wrong generation. Fixed with version pinning, a row-landed guard, and a
  plausibility guard.
- **Learning rate as the cause of warm-start collapse.** Probe: one warm-started
  iteration from the same seed on the same 200-shard window at four rates.
  Policy loss ROSE at every rate — 2e-3: +0.082, 5e-4: +0.067, 2e-4: +0.055,
  5e-5: +0.058. A 40x reduction barely helps, so the LR is not the mechanism.

### Tested and failed

- **Warm start at lr 2e-3, weights only** (qz5 iteration 319). Collapsed:
  40/34/31 -> 37/24/12 -> 0/0/0, and stayed at zero for 117 iterations.
- **Warm start + Adam optimizer state carried forward, lr 2e-3** (qz6 iteration
  1). Also collapsed, reaching 0/1/0 by iteration 10. This eliminated the
  "zeroed Adam moments" hypothesis: carrying the moments did not prevent it.

### Tested, no measurable effect

- **Policy-target smoothing.** The search considers `max_considered=16` root
  actions against ~60 legal moves, so unconsidered legal moves receive a target
  of exactly zero — measured 59.7 legal but 11.4 nonzero. A 5% uniform-over-legal
  floor fixed that (support went to 59.5) but moved strength by +2.4 / -2.6 /
  +0.6 points, i.e. nothing. Note this was measured while the run was pinned, so
  it was not a live learning loop; the question is not fully settled.

### Rejected on analysis

- **A promotion gate** (only advance `BEST_WEIGHTS` if the candidate beats the
  incumbent). This is AlphaGo Zero, not AlphaZero, and it would freeze
  immediately here: the seed at 63/56/41 sits above the from-scratch attractor at
  52/44/32, so no candidate would ever pass and the run would stall while looking
  stable. Kept as a fallback only.

## Root cause (identified 2026-08-08, superseding the hypotheses below)

**The policy target discards the search's decision.** `policyTarget` was the
normalised visit distribution of the Gumbel considered set, and under sequential
halving visit counts are set by the *schedule*, not by move quality. At
sims=128 / maxConsidered=16 the rounds spend 16x2, 8x4, 4x8, 2x16, so the two
finalists end on exactly 30 visits each no matter which one the search preferred
or by how much. Measured across all 40 shards of qz6 iteration 13
(`training/distributed/shardstat.mjs`):

| quantity | measured |
|---|---|
| mean legal moves | 41.0 |
| mean nonzero target entries | 8.3 |
| **top1 == top2 exactly** | **72.1% of positions** |
| commonest target | `.2344 .2344 .1094 .1094 .0469 .0469` (= 30/30/14/14/6/6 over 128) |

Policy cross-entropy decomposes as `CE = H(target) + KL`, so with a target whose
values are schedule constants, CE was pinned at H(target) ~ 2.26 nats and the
learnable KL was ~ 0. **Every** policy-loss number in this project sits at that
floor: the from-scratch nets at 2.32-2.46, the warm nets oscillating 2.02-2.27,
and the LR probe's "policy loss ROSE at every rate". The probe's paradox
dissolves -- nothing was wrong with the rate; there was nothing left to learn.

This makes the plateau a fixed point rather than a mystery. A fresh net plus
4000 steps absorbs the entire weak signal each iteration, so net strength is a
function of the window and almost independent of the generator's strength -- a
better generator produces different tier *memberships*, not better targets.
Hence qz6's seed decaying from 63/56/41 to the attractor within 20 iterations.

The fix is the policy-update half of the very paper this project already took
its root selection from (Danihelka et al. 2022): train toward the **completed-Q
improved policy** over all legal actions,
`pi'(a) ~ exp(logit(a) + sigma(completedQ(a)))`. The repo had implemented
Gumbel root selection while keeping AlphaZero's visit-count target; the two
halves do not compose at low simulation counts. See NEXT-RUN-PLAN.md W1.

### Why warm start collapsed, in that light

Warm start adds memory without adding signal, and removes the accidental trust
region that from-scratch training was providing:

- **Thin-window over-replay.** 4000 steps x batch 256 is ~3 epochs over a full
  window but 11-15 epochs immediately after a restart, when the window holds one
  iteration -- at a constant 2e-3 on an already converged net.
- **Value-head echo chamber.** The value target is `z` only. Through qz6: games
  shortened 71 -> 53 plies, draws went to zero, value loss pinned at 0.12-0.18
  (breaching the 0.20 floor in 9 of 12 iterations). Search Q inherits those
  values, play gets more degenerate, and the fiction is self-consistent.
- **No restoring force**, because the policy objective was at its floor.

qz6 also settles the "weak teacher" question: iteration 1 warm-started the seed
on the **seed's own games** (teacher == student) and still reached 0/1/0 by
iteration 10. The teacher was not the mechanism. The objective was.

## Superseded hypothesis (kept for the record)

Training on self-play data from a **weaker** net drags a stronger net down, and
warm start compounds that across iterations while from-scratch training
accidentally resets it each time. The LR probe is consistent with this: the seed
already predicts the search targets on attractor-net data better (2.2686) than
4000 steps of fitting them achieves (2.32-2.35), at any learning rate.

Caveat: the probe's data came from nets weaker than the seed, so it cannot
separate "weak teacher" from "warm start compounds". Two prior mechanisms
(learning rate, zeroed optimizer moments) were confidently asserted and then
falsified by measurement, so this one is explicitly provisional.

*Resolved: the caveat was the right instinct. Both readings were wrong in the
same way -- they took the target for granted. The probe numbers are all floor
values, which is why a 40x change in rate barely moved them.*

## Safeguards now in place

- **Data-health guard.** Halts on three consecutive iterations of policy loss
  rising during training or value loss below 0.20. Validated by replay: no false
  positives on healthy iterations, and it strikes on the first warm-started
  iteration, so it would have caught the qz5 collapse at ~321 instead of 436.
  The value-floor half is suppressed until the replay window is full, because a
  thin window overfits legitimately. That arming now reads the window fill the
  trainer *reports* (`QZTRAIN window_iters=`), not the iteration number, which
  was wrong exactly after a prune, an exclusion or a resume.
  The original halt state lived in memory. An automatic restart cleared it.
  **FIXED 2026-08-08.** The limitation was not theoretical: on 2026-08-08 the
  guard halted at 23:47:04Z and again at 00:04:55Z and was training again within
  the minute both times, because `HEALTH_STRIKES` lived only in memory and each
  restart resumed with the count at zero. A halt now writes `runs/<RUN>/HALTED`
  on the shared volume and `load_state` refuses to start while it exists; strikes are
  persisted in `state.env`. A deliberate stop now survives a restart. Clearing is manual: delete the marker,
  or pass `--fresh`.
- **Milestone circuit breaker.** Strength was measured every 10 iterations and
  connected to nothing -- qz6's iteration-10 milestone read 0/1/0 while promotion
  continued every six minutes. A drop of more than `QZ_MILESTONE_DROP` (0.25)
  below the PREVIOUS milestone on any opponent now halts the run and records the
  checkpoint to pin for recovery. This is not the rejected AlphaGo Zero
  promotion gate: promotion stays unconditional in the healthy regime, and the
  breaker trips only far outside a 100-game milestone's ~+/-10 point noise.
- **Failed iterations are excluded from the replay window.** A not-OK iteration
  drops an `EXCLUDE` marker that the trainer's window builder skips, with a
  fallback to the unfiltered window if that would leave nothing to train on.
  qz6 iterations 1-3 generated their games against a stale served generation,
  were correctly marked failed, and were trained on five times each anyway.
- **Warm start is off by default** (`QZ_WARM_START=0`) with the collapse recorded
  at the flag.
- **Publish verification.** The loop confirms the inference server actually
  serves the generation it published, and pins the served version otherwise.
  A stale model pointer caused iterations 1–3 of qz6 to generate against `qz5-iter-636`. A smoke reproduced it: the pointer requested iteration 000 while the server returned iteration 012 of a previous run. Check the generation in the server reply.

## Key configuration

| knob | value | note |
|---|---|---|
| sims / max_considered | 128 / 16 | ~60 legal moves at mid-game |
| replay window | 5 iterations (~450k positions) | `KEEP_ITERS` must be >= window |
| steps / batch | 4000 / 256 | ~2.3 epochs over a full window; warm-started iterations scale this to `QZ_WARM_STEPS_FULL` x window fill |
| optimizer | Adam, constant lr 2e-3, no warmup or decay | until 2026-08-08 the training run omitted `--lr`, so this default was silently in charge of every run -- including every experiment whose premise was that the rate mattered. `QZ_TRAIN_LR` now reaches the trainer; unset keeps the default |
| network | 128 channels, 15 blocks | 10 input planes |
| exploration | visit-count temperature, T=1.0 for 24 plies | not uniform-epsilon |
| bootstrap | 0 | qz6 starts from a trained net |
| GPU inference | bf16 | outputs are bf16 widened to f32 on the wire |

## Data-labelling notes

- **Ply-capped games are labelled `z = 0` on every position**, exactly like a
  real draw. `outcomes.ongoing` and `ongoingRate` in the runlog now separate
  them from genuine draws so the rate is visible; currently ~4-5% of positions
  carry z=0 at `PLY_CAP=200`. Deliberate for now -- a truncated game genuinely
  has no winner -- but if `ongoingRate` grows it is a real label-noise source
  and the value head will be learning from it.
- The runlog's `outcomes`/`drawRate` read 0 for every PUCT iteration of qz5 and
  qz6. The driver summed `"win"`/`"draw"`, which only the bootstrap worker emits;
  the batched worker reports `aWins`/`bWins`/`draws`/`ongoing`. Both shapes are
  now summed. This was a reporting bug only -- `zeroFraction`, which feeds the
  collapse guard, is computed from the shard records and was always correct.

## Open questions, in priority order

1. ~~Does warm start work at all if the teacher is not weaker than the student~~
   **ANSWERED, negative.** qz6 iteration 1 warm-started the seed on the seed's
   own games and still collapsed to 0/1/0 by iteration 10. Teacher strength was
   not the mechanism; the floor-pinned policy objective was. The real question
   is now Phase B/C of NEXT-RUN-PLAN.md: does warm start work once the target
   carries signal, at a rate re-derived on uncontaminated targets?
2. Is the plateau a property of the data (self-play from a fixed-strength net
   cannot exceed that strength) rather than of the training regime? **Phase A
   answers this**: from-scratch with completed-Q targets and nothing else
   changed. Prediction on record -- the from-scratch plateau itself moves above
   52/44/32. If it does not, the target was necessary but not sufficient.
3. Does raising `max_considered` toward the ~60 legal moves change the attractor?
   ~~Free option: raise it at fixed sims~~ **Backwards under visit-count
   targets**: raising `max_considered` at fixed sims makes the visit ladder
   FLATTER (at m=60 the winner holds ~6% of the mass), so it would have made the
   target *less* informative, not more. Under completed-Q targets it is safe and
   plausibly mildly positive, because a wider considered set means more actions
   with a real Q rather than the root-value completion. Test after Phase A.
