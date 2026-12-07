# Augmented-loop plan — put the +175 where the plateau is

Written 2026-08-23 against the 2026-08-22 research sweep and variant results. See §6 for the pre-registered
readout and §7 for the condition on the deeper-search follow-up.

## 0. The one-paragraph version

Four-fold symmetry augmentation (left-right mirror × player-swap) applied to ONE
fine-tune of h2-iter-060 produced the strongest checkpoint this project has ever
measured: **+409 ± 26 pool Elo, +188 over its parent, triangulated over 3 opponents**
(aug-g-2370; aug-g-1200 is +394 ± 23 over 4). Without augmentation the same recipe
buys +74. Augmentation also removed the dose cliff — 2 epochs no longer collapses —
because it multiplies effective data ×4. But that was a *distillation* arm on a fixed
corpus. The plateau lives in the self-play **loop**, and augmentation has never run
there. This plan runs it there, with the instrumentation to see the next plateau
coming, and gates the expensive idea (deeper search in the next corpus) on what the
loop arms say.

## 1. What is established, and what the plan leans on

| fact | number | where |
|---|---|---|
| augmentation in distillation | +173..+188 vs base, 6.4 sd | FOOTPRINT 2026-08-22 "TRIANGULATED" |
| it removes the dose cliff | 2370 steps ≈ 1200 steps with aug; 2400 without = −35 | same |
| the loop trains at lr 2e-4, dose 0.24/iter | historical experiment launcher:532; checkpoint optimizer state | R1 |
| the loop's weights random-walk | 12.5%/iter, cos(Δ_k, Δ_k+1) = −0.07; centre of ball beats last ckpt by +60 | R1, pool 074 |
| the loop's value head memorises its window | in-window MSE 0.165 vs held-out 0.769 (4.7×) | R1 |
| the one low-LR loop arm ever run | g3lowlr (1e-4): +93 ± 40 over its control | R1, never previously counted |
| deeper LABELS on the same positions | −3 ± 44 | 2026-08-20 |
| deeper search does not de-noise labels | 2048 floor 0.36 vs 512's 0.37 | R3 |
| g1 (1024-sim self-play in the loop, lr 2e-4) | +126 vs +144 seed, culled | 2026-08-12 |
| the engine staged as `release` (ce7de073) mislabels | ~40% of targets = prior minus searched moves | R2 |
| first-move advantage | A scores 0.581 over 12,700 games, every net | R4 |

Two of those bound the deeper-search question (§5) and one of them (engine) is a
prerequisite (§2).

## 2. Prerequisites

P1 forwarded the augmentation mode and recorded the effective setting returned by the trainer (PRs #29, #30 and #34). P2 checked that each arm queried its own checkpoint. An unchecked endpoint could silently train L1 on L2's evaluations. Each evaluation needed to identify the checkpoint that served it.

P3 fixed the engine identity. Build `4470335d9a6a4682` generated the historical milestone labels. Build `ce7de07339689ad6` produced the prior-cluster artifact. The first completed iteration had to record which binary actually ran. P4 verified trainer files and the symmetry permutations together and ensured that running processes loaded that trainer (PR #35).

## 2b. LAUNCHED — 2026-08-23

All four prerequisites done; PRs #27, #36 (was #28), #29, #30, #34, #32, #35, #37 merged.
The three arms ran concurrently.

**A first launch was aborted after one iteration and is worth recording, because it
completed successfully and was wrong.** The training request omitted
`augment` because the setting never reached the request builder. L1 and L2
therefore trained without augmentation. Every link downstream reported that
faithfully: no `QZTRAIN_AUGMENT` line, no `augment` in the reply, no `trainAugment` in the
runlog. Nothing failed. Had the launch line been trusted instead of the record, the plan
would have run 45 iterations with its independent variable never applied and returned a
clean null for augmentation. Third instance of this defect (after `QZ_TRAIN_KL_TARGET` and
`QZ_DOSE_OVERRIDE_REASON`). PR #37 checked each setting at the training process. The first iterations were quarantined.

Verified from the record at iteration 1 of the relaunch, not from the launch line:

| arm | trainAugment | trainDose | engineBuild | override reason | train.py's own report |
|---|---|---|---|---|---|
| L1 | group | 0.06 | 4470335d | yes | `QZTRAIN_AUGMENT mode=group elements=3` |
| L2 | group | 0.006 | 4470335d | no | `QZTRAIN_AUGMENT mode=group elements=3` |
| L3 | (absent) | 0.006 | 4470335d | no | (none — correct) |

**Note on dose.** `trainStepsTaken` is 300 at iteration 1, not 1200: the loop scales the
step budget to one epoch of the CURRENT window, and the window holds one iteration at the
start. So doses climb toward the 0.24 / 0.024 in §3 as the window fills to 15. The §3
figures describe steady state, and the dose gate sees the scaled value — which is why L1
logged `QZTRAIN_DOSE_OVERRIDE dose=0.06 limit=0.03` rather than 0.24.

## 3. The arms

All from **h2-iter-060** (pool 051, +221 ± 13 — the base every number above is measured
against), same seeds per iteration (paired by construction), 45 iterations, sims 512,
MAX_CONSIDERED 6, window 15, KEEP_ITERS 18, the h2 guards
(`QZ_POLICY_DIVERGE_TOLERANCE=0.20 QZ_VALUE_FLOOR=0.05`), engine 4470335d.

| arm | augment | lr | dose/iter | tests |
|---|---|---|---|---|
| **L1** | group | 2e-4 | 0.24 | does augmentation alone fix the loop at the production LR |
| **L2** | group | 2e-5 | 0.024 | augmentation + the distillation-peak dose |
| **L3** | none | 2e-5 | 0.024 | LR alone (R1's arm A); with h2 itself as the (none, 2e-4) control, this completes the 2×2 |

L1 explicitly exceeded the 0.03 warm dose limit. L2 and L3 used 0.024 without an override, so an unintended tenfold increase would trip the gate.

**Why seed from iter-060 and not from aug-g-2370 (+409).** The question is whether the
*loop* improves; seeding from the distillation winner would confound "the loop works"
with "we started higher". The compounding question — can the loop climb *from* +409 —
is §5's second experiment, and it is cheaper to answer once L1–L3 have said whether the
loop climbs at all.

**Window start.** Empty (h2's iter 46–60 shards were pruned). Do NOT seed it with the
h2-v2 corpus: it was generated on the artifact engine (P3). The first 15 iterations
run on a thin window with warm_min steps; h2's own restart paid the same cost, so the
arms remain comparable to h2's series.

## 4. Resource estimate

The run took about seven hours and used approximately 21 GPU-hours. A 200-iteration h2-style run would cost about 31 GPU-hours per arm.

## 5. Watching for the next plateau, and what to do about it

### 5a. Instrumentation, per milestone (all free, all already built)

1. **Pool Elo** — 3 edges per milestone checkpoint: base (051), the augmented
   distillation winner (077, so "is the loop beating the best fine-tune?" is a number),
   and one cross-lineage opponent (047). Joint fit, never a single edge.
2. **The noise-ball statistic** — cos(Δw_k, Δw_k+1) between consecutive checkpoints.
   h2 sits at −0.07 (random walk). An arm that is *learning* shows > +0.2. This is the
   earliest plateau signal available: it turns negative before the Elo flattens.
3. **Held-out value MSE** on the arm's own next-iteration shards, and the in-window /
   held-out gap. h2: 0.165 / 0.769. Augmentation should narrow it; a re-opening gap is
   the plateau's mechanism (memorisation) arriving.
4. **Symmetry-KL and |Δv| across mirror** on held-out positions. Base: 0.53 / 0.29. L1/L2
   should drive these toward 0; if they stop falling while Elo still climbs, fine; if
   Elo stalls while they are still > 0.2, the net has not absorbed the symmetry and
   more steps per iteration (not more iterations) is the lever.
5. **Polyak average of each window** as an extra pool entry at every milestone (zero
   training). If the average beats the last checkpoint by > 30, the arm is in a noise
   ball and the published checkpoint should be the average — and the LR is too high.

### 5a-RESULTS — measured 2026-08-24, all three arms at iteration 45

All CPU, no GPUs. Elo edges were still filling when these were taken; these three
instruments do not depend on them.

**Item 2, the noise ball** — cos(dW_k, dW_k+1), from `weights.bin` directly:

| arm | mean | first 10 | last 10 |
|---|---|---|---|
| L1 aug, lr 2e-4 | −0.060 | −0.020 | **−0.075** |
| L2 aug, lr 2e-5 | +0.108 | +0.225 | +0.037 |
| L3 none, lr 2e-5 | +0.116 | +0.211 | +0.062 |

L1 sits at h2's random-walk value for its whole run — it never had a direction. L2 and
L3 both start above the +0.2 "learning" line and decay toward zero, which is the
plateau arriving on schedule at a much better level than h2's.

**Item 4, symmetry-KL** — 1,941 held-out positions from h2 iter-200, which no arm
trained on:

| checkpoint | symmetry-KL | \|dv\| mirror |
|---|---|---|
| base h2-iter-060 (051) | 0.5495 | 0.2869 |
| h2-iter-195 (060) | 0.5723 | 0.3621 |
| L1 iter-045 aug | **0.1480** | 0.1952 |
| L2 iter-045 aug | **0.1861** | 0.1624 |
| L3 iter-045 no aug | 0.6809 | 0.2694 |
| L1 polyak 031-045 | **0.0842** | 0.1456 |

The base reproduces this section's recorded 0.53 / 0.29, so the instrument is sound
before anything is read off it. **Augmentation is what absorbs the symmetry**: both
augmented arms cut KL 3-4x, the unaugmented control diverged further (0.55 -> 0.68),
and so did h2 over 135 iterations. This is the causal evidence Elo could not give —
at iteration 40 L1 and L3 are indistinguishable on Elo (0.17 sd apart).

**Item 3, the value gap** — in-window vs the arm's next-iteration shards:

| arm | in-window | held-out | gap |
|---|---|---|---|
| h2 (plateaued) | 0.2422 | 0.5721 | **+0.3299** |
| L1 aug, lr 2e-4 | 0.3023 | 0.4197 | +0.1174 |
| L2 aug, lr 2e-5 | 0.2920 | 0.3517 | +0.0597 |
| L3 none, lr 2e-5 | 0.3309 | 0.2739 | **−0.0570** |

CAVEAT: this section records h2 at 0.165 / 0.769 and the measurement above got
0.2422 / 0.5721 on a different shard subset. Same shape, different numbers — the four
rows are comparable to EACH OTHER, but this is not a reproduction of the recorded
figures the way symmetry-KL was. **The learning rate is what kills memorisation**, not
augmentation: L3 closes the gap best with no augmentation at all.

**The two mechanisms are separate, and only L2 has both.** Augmentation absorbs the
symmetry; the lower LR closes the memorisation gap. L1 has the first without the second
and is in a random walk; L3 has the second without the first. L2 has both and was
genuinely learning early. So the arm with the highest Elo so far (L1) is also the least
trustworthy of the three, and the ranking these instruments imply is not the ranking
the early Elo implies.

### 5b. Pre-committed responses

- **Plateau with cos < 0 and the Polyak average winning** → optimiser noise: halve the
  LR on the SAME arm (resume, not relaunch) and continue 30 iterations.
- **Plateau with cos > 0, gap closed, symmetry-KL low** → data-limited: the net has
  extracted what 512-sim self-play offers. This is the §5c trigger.
- **Plateau with the value gap re-opened** → memorisation returned despite augmentation:
  cut steps per iteration (dose), not LR.

### 5c. Deeper search in the next-generation corpus — the honest position

Could a stronger up-front investment (deeper search when
generating the corpus) combat plateauing?

**What the ledger says against it, all measured in the data-starved regime:** deeper
labels on identical positions bought −3 ± 44; independent 512-sim searches disagree on
the argmax 18% of the time and 2048-sim searches do not disagree less (R3) — the label
noise is which root actions Gumbel sampled, not the depth; g1 (1024-sim self-play in
the loop) lost to its seed. Three independent nulls.

**Why it is nonetheless open again:** every one of those was run without augmentation,
where the net could not even absorb the 512-sim labels it had (the corpus was "spent"
after one epoch). Augmentation changed that — 2 epochs now helps — so the binding
constraint may have moved from "cannot absorb" to "nothing better to absorb". If L2
plateaus with cos > 0 and a closed value gap, that is exactly the signature of a
data-limited net, and deeper search is then the right next lever.

**Cost, stated plainly.** A 2048-sim self-play iteration costs ~4× a 512-sim one (~37 min
vs ~9; self-play is >90% of the iteration). 45 iterations at 2048 ≈ 28 h on one GPU —
4× the GPU-hours of a 512 arm for the same number of positions. The cheaper version is
KataGo's playout-cap randomisation: ~25% of games at 2048, 75% at 512, so value targets
get deeper search where it matters and the bill rises ~1.75× not 4×.

**Pre-registered design, run ONLY on the §5b data-limited trigger:** two arms from the
best L2 checkpoint, both augmented, same LR: **D1** = 512 sims (control, continuation),
**D2** = 2048 sims with playout-cap randomisation at 25%. 30 iterations each. Pass: D2
clears D1 by ≥ +40 at two consecutive milestones. Kill: D2 ≤ D1 at 30.
If instead the plateau is the optimiser's (§5b first bullet), deeper search is the
wrong lever and this experiment is not run — that is the point of the instrumentation.

## 6. Pre-registered readout (pool Elo, joint fit, anchor 000, ≥ 300 games per read)

h2's 13 milestone reads from the same seed: mean +210, sd 16, max +230. Base +221 ± 13.

- **PASS** (augmentation works in the loop): L1 or L2 at ≥ +300 on two consecutive
  milestones — above every h2 read by 4 sd and above distill-001. Then promote the
  best milestone checkpoint (and its Polyak average if better) to the play site and
  run the §5 compounding experiment from it.
- **PARTIAL**: +250..+300 sustained — real, smaller than the distillation gain; the loop
  converts augmentation into strength but loses some to its own noise. Apply 5b.
- **NULL**: all three arms inside h2's band (+185..+245) at 15/30/45. Augmentation does
  not help the loop; the loop's plateau is not data scarcity. Write it in the ledger;
  the program becomes "augmented distillation rounds on a frozen teacher", which is
  known to work, and §5c is not run.
- **HARM**: any read < +175. Kill the arm at once.
- **Attribution** (needs all three): L2 > L3 by ≥ 40 ⇒ augmentation matters at the low
  LR; L1 ≈ L2 ⇒ LR does not matter once augmented; L3 > h2 band ⇒ LR alone was worth
  something (the g3lowlr precedent confirmed).

Tripwire: any read above +450 on a single edge is suspected breakage until a second
opponent agrees (the +524 → +409 lesson is three days old).

## 7. Condition on deeper search

Use the loop diagnostics to decide whether to compare D1 and D2 under §5c.
If the plateau is optimizer-limited, the deeper-search comparison stops here.

## 8. Out of scope here, tracked elsewhere

Cross-candidate batched root (+85 Elo at equal play-time latency, measured 4.0× on the
cluster and 2.0–2.6× on the play box; Rust work in the engine repo). Engine
reconciliation of #26 into main (required before any reanalyse/relabel, NOT for the
loop). The first-move advantage as a komi-like correction (R5 T9; no evidence it
limits strength yet).
