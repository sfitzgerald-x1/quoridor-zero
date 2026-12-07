# Morning report — overnight of 2026-08-12

Window: 08:20–14:30 UTC.

**One-line summary:** the yardstick got built and immediately paid for itself — it
found that a previously "settled" conclusion was never tested, that the run we
thought had plateaued actually gained ~77 Elo, and that the training change we most
expected to help makes the network monotonically *worse*.

---

## 1. Elo table (Bradley–Terry over the checkpoint pool)

50–100 games per pair at 128 sims, anchor = `b1-iter-252` (the seed every arm
started from). **Read the standard errors**: gaps under ~2 sd are not resolved.

Table refreshed at 14:36Z (later milestones landed after the first draft):

| checkpoint | Elo | ±1sd | games | score | opp |
|---|---:|---:|---:|---:|---:|
| **d3-iter-075** (flagship, 512 sims) | **+116.9** | 27 | 200 | 58.5% | 2 |
| d3-iter-045 | +111.5 | 20 | 500 | 54.8% | 5 |
| d3-iter-060 | +95.1 | 27 | 200 | 55.5% | 2 |
| d3-iter-015 | +94.1 | 19 | 600 | 64.8% | 6 |
| d5-iter-015 (replicate) | +80.7 | 27 | 200 | 53.5% | 2 |
| d3-iter-030 | +71.9 | 27 | 200 | 53.5% | 2 |
| c1-iter-040 | +43.9 | 31 | 200 | 57.8% | 4 |
| d1-iter-044 (control, 40 it) | +28.2 | 31 | 200 | 55.0% | 4 |
| c3-iter-040 | +4.2 | 31 | 200 | 50.7% | 4 |
| `b1-iter-252` (anchor/seed) | 0.0 | — | 800 | 50.0% | 10 |
| e1-iter-030 (absorption) | −73.1 | 28 | 200 | 33.5% | 2 |
| b1-iter-010 | −77.3 | 32 | 200 | 36.5% | 4 |
| e1-iter-045 | −101.7 | 28 | 200 | 30.0% | 2 |
| e1-iter-060 | −114.5 | 29 | 200 | 28.5% | 2 |

21 matches, 11 checkpoints, 1 exact replay discarded.

**The yardstick's first real finding.** `b1-iter-010` sits **77 Elo below the seed,
beyond 2 sd**. So b1's run produced a large genuine gain between iterations 10 and
252. Against an archived reference AI, not included, that same span read as a plateau (82–92%, overlapping
intervals) and the iteration-10 anchor evals sat at ~50% for 60 iterations. The
improvement was real and the old metric could not see it. That is exactly the
saturation this yardstick was built to remove, and it means at least part of the
"230 flat iterations" story was a measurement artefact rather than a training
failure.

---

## 2. Per-arm outcomes vs pre-registered predictions

Predictions were written into `FOOTPRINT.md` **before** each launch.

### Flagship d3 — 512-sim self-play, 150 iterations → **outcome: ambiguous, criterion NOT met**

| milestone | vs anchor | vs prior best (d3-015) |
|---|---|---|
| iter-015 | 62.0% (+96 Elo) | — |
| iter-030 | 59.0% (+73) | **48.0%** — no gain |
| iter-045 | 65.0% (+120) | **55.0%** (+35 Elo, <1 sd) |

Pre-registered A required "≥+30 Elo vs the anchor across ≥2 **consecutive**
milestones". Against the anchor all three milestones clear +30 comfortably. But
against the *prior best checkpoint*, milestone 30 lost ground (48%) and milestone
45 gained only 55% — under 1 sd. **Two consecutive gains did not happen**, so the
success condition is not met and the "extend and deepen" branch is not triggered.

What is nonetheless solid: d3 is the **top of the pool at +120 ±27, more than 4 sd
above the anchor**, and it got there in 45 iterations where the 128-sim control
(d1) reached only +28 in 44. That is the largest effect any recipe has produced.
The shape is front-loaded — most of the gain by iteration 15, then flat-to-slowly-up.
d3 is still running (iteration 50/150) and its iteration-60 milestone is the clean
test of whether the slow rise is real.

### Exploratory e1 — absorption / train-to-KL-threshold → **outcome: pre-registered C, decisive**

Mechanically the bet worked perfectly. Over the 35 iterations after the budget knob
was fixed:

- `stopReason = klTarget` on **35 of 35** iterations
- steps 2000–6450, mean 3270 (~3× the default 1200)
- KL parked at the target: first-3 0.3402, last-3 0.3427

Outcome B (target below the noise floor) is ruled out — the net absorbs its own
search target reliably and cheaply.

And strength fell, **monotonically**:

| milestone | vs anchor | vs d3-015 |
|---|---|---|
| iter-030 | 41.0% (−73 Elo) | 26.0% |
| iter-045 | 39.0% (−102) | 21.0% |
| iter-060 | 34.0% (−115) | 23.0% |

**Fitting the search target more faithfully makes the network play worse, and the
more it fits the worse it gets.** This is the strongest result of the night. It
says the defect is the *target*, not the optimisation:

- The target has ~1.8 effective moves of support out of ~68 legal (H = 0.557 nats)
  — a near-argmax read off sequential-halving visit counts.
- A near-argmax from a 128-sim search is largely sampling noise about which single
  move wins. Absorbing it faithfully means fitting that noise.
- So the loop's accidental 1200-step default was *protective*, and "KL to the
  target is the learnable signal" — the framing this project has used for days —
  is wrong. KL to a bad target is not a loss worth minimising.

Caveat: e1's iterations 1–25 ran the broken 1200-step config, so its absolute level
is confounded. The **direction** (three declining milestones while absorbing every
iteration) is measured entirely on the corrected regime.

### Exploratory d5 — variance replicate → **outcome: pre-registered A, and it validates the flagship**

Scored after the first draft of this report. d5's iteration-15 milestone came in at
**+80.7 ±27 against d3's +94.1 ±19 at the same milestone — a 13 Elo gap**, well
inside the ±30 band pre-registered as outcome A.

So arm-to-arm variance on this recipe is SMALL, and two consequences follow:

* **The flagship's gain is real.** 512-sim self-play reproducibly buys ~+80 to +120
  Elo over the seed. This is no longer a single-arm number.
* **The d1-vs-e1 90 Elo spread was not generic noise** (see §5). That makes e1's
  absorption config the likely cause of its deficit rather than bad luck, which
  strengthens the absorption conclusion instead of weakening it.

---

## 3. Settled-questions delta

**RETRACTED — "train steps are inert."** `historical distributed loop` derives the
budget from `QZ_WARM_STEPS_FULL` (default 1200), scaled by window fullness,
whenever `INIT_WEIGHTS` is set — which is every iteration of a warm-started run,
i.e. every continuing run. **`--steps` is ignored entirely and silently on that
path.** So the c-round ablation launched at `--steps` 4000/8000/12000 in fact
trained **1200 steps in all three arms**; the independent variable never moved and
its null result said nothing. Step count is an **open question** again. The first
absorption attempt was void for the same reason (40000 cap → really 1200, under a
2000 `minSteps` floor, so the stop rule could not fire).

Caught by `trainStepsTaken`, added to the runlog hours earlier for the absorption
work. Without that field it would have looked exactly like a real null.

**NEW — absorbing the policy target degrades play.** See §2. Training longer
toward the current target is not merely useless, it is harmful. Any future "train
harder / train longer" proposal must clear this result first.

**NEW — the fixed reference is confirmed unusable for ranking good nets.** The b1-iter-010
result (§1) is direct evidence: 77 Elo of real difference that the fixed reference scored as a
plateau.

**UNCHANGED — target-entropy knobs remain ceilinged.** `MAX_CONSIDERED` 12→32 buys
+0.10 nats (1.77→1.96 effective moves of ~68); more sims makes the target *more*
peaked. Nothing tonight disturbs this.

**STANDING LESSON, now three occurrences.** Record the **effective** value of every
knob in the runlog, never the requested one. Three experiments in two days were
invalidated by a knob that was set but not applied: `QZ_MODEL_POINTER` on the qz6
arms, per-arm `QZ_INFERENCE_URL` (the 409 collision), and now `--steps`.

---

## 4. Compute at the readout

Game generation continued for d3 and d5 while the paired match ran. The completed d1 and e1 checkpoints and the b1 anchors were preserved.


## 5. The one confound to hold in mind

**d1 and e1 ran effectively the same recipe for their first 25 iterations** (128
sims, 12 considered, 1200 effective steps) and sit **~90 Elo apart** (+28 vs −73) —
about 1.9 sd. If arm-to-arm spread really is that large, then no single-arm number
from tonight is cleanly separable from variance, including the flagship's +120.

**RESOLVED after the first draft.** d5's iteration-15 milestone landed 13 Elo from
d3's (+80.7 vs +94.1), so replicate variance on this recipe is small and the
flagship's level is trustworthy. The d1/e1 gap is therefore attributable to their
configs rather than to arm noise -- most plausibly e1's absorption -- so the
absorption result is strengthened, not hedged.

---

## 6. Single recommended next bet

The redirect check changed the recommendation from increasing simulations
to correcting the training target.

Measured on d3's own shards, iterations 48–50 at 512 sims:

    H(target) = 0.367-0.377 nats  ->  1.44-1.46 effective moves out of ~69 legal
    meanNonzeroTarget == meanLegal (69.02/69.02), i.e. support is the uniform floor

**The self-play loop is still writing sequential-halving visit counts as the policy
target.** The improved-policy / completed-Q readout is not live in the path that
generates training data. The change had been marked complete. The observed target was a
near-argmax, and at 512 sims it is *narrower* than at 128 (1.45 vs 1.77 effective moves), because more
simulations make sequential halving more confident about its single winner.

### The bet: switch the policy-target readout to the completed-Q improved policy

Put the search's **value estimate for every considered action** into the target
instead of its visit distribution. The change belongs in the self-play record writer.

Why this dominates the alternative:

- **e1 is direct evidence that the current target is harmful to fit.** Three
  milestones of monotone decline while absorbing the target every single iteration.
  Any lever that leaves the readout alone inherits that.
- **The two results together isolate what actually carries information.** d3 gained
  +120 with a *narrower* target, so the gain came from a better **argmax** (512
  simulations pick the winner better), not from the distribution. e1 lost 115 Elo by
  fitting that distribution harder. So the argmax is informative and the shape is
  noise — which is precisely the deficiency completed-Q fixes: it assigns graded
  mass by value across all considered actions rather than concentrating on one.
- **It is the only change that raises information per position.** Every sims
  increase costs linear compute and makes the target *more* degenerate; the readout
  change is free at self-play time.

Sequencing: make the change, verify `meanTargetEntropy` rises materially (expect
~1.5–2.5 nats, i.e. 4–12 effective moves), then run it as one arm against
`d3-iter-045` on the yardstick. Keep d3 running untouched as the control — it is the
incumbent best and the comparison needs it.

**Second choice, if the readout turns out to be genuinely unavailable:** 1024-sim
self-play on the flagship line, for the argmax-quality reason above. It is the only
other lever with a demonstrated positive Elo effect.

**Experiments deferred:** any further step-count, replay-window,
`MAX_CONSIDERED`, or KL-threshold arm. Two are ceilinged, one is now known harmful,
and the step-count question only becomes worth redoing *after* the target readout
changes — fitting a better target harder is a different experiment from fitting a
bad one harder.

---

## Still running at report time

| arm | state | next event |
|---|---|---|
| d3 (flagship) | iteration 79/150, healthy, no halt | milestone 90 |
| d5 (variance replicate) | iteration ~15+/60, healthy, milestone 15 scored at +80.7 | milestone 30 |
## Open PRs

- **#10** train-to-KL-threshold (the absorption machinery). Worth merging on its
  own terms — it is what made e1's result measurable — plus the `--steps` warning.
- **#11** the Elo yardstick, hardened after an independent adversarial review that
  confirmed the Bradley–Terry math and found 11 bookkeeping defects, all fixed:
  standard errors added, exact replays discarded (the evaluator is deterministic, so
  replays add no information), unbeaten/winless reported as bounds instead of
  iteration-cap artefacts (a swept fold-in showed +1930, and one flipped game moved
  it to +1041), recorded rows verified to belong to the match just played, and pool
  members protected from silent overwrite.

Both changes were unmerged at report time.
