# RECORD — how the current champion was arrived at

**Master index.** What is live, what was decided and on what evidence, what was retracted,
and where every underlying record lives. Written to be read by someone who was not here.

Scope: the augmented self-play loop campaign, 2026-08-22 → 2026-08-25. Companion to
[`AUGMENTED-LOOP-PLAN.md`](AUGMENTED-LOOP-PLAN.md), which is the plan; this is the outcome.

---

## 1. Published champion

| Item | Record |
|---|---|
| Champion | `aug-loop-001`, pool member 085 |
| Checkpoint | Uniform average of L2 iterations 31–45 |
| Lineage | `h2-iter-060` → L2, four symmetry transforms, learning rate 2e-5 → Polyak average |
| Pool rating | **+588.4 ± 32 Elo**, relative to `iter-000` (`b1-iter-252` in the pool map) |
| Release | [scottfitz/quoridor-zero-v1 on Hugging Face](https://huggingface.co/scottfitz/quoridor-zero-v1) |
| Play | [Local inference server and play UI](../../play/) |

**Verify the published checkpoint** by streaming its bytes through SHA-256. The command exits successfully only for the recorded digest.

```sh
set -o pipefail
curl -fsSL https://huggingface.co/scottfitz/quoridor-zero-v1/resolve/main/model.pt |
  shasum -a 256 | grep -Fx '5045033cfc2c2526a5b256da3e756ce4457e8de90cbec0dd99b0b664e5a1f336  -'
```

The release also includes `model.safetensors` with `config.json` and the folded float32 export as `weights.bin` with `weights.manifest.json`.

## 2. The result

Three arms from `h2-iter-060` (pool 051, +219.3), 45 iterations each, ~7h.
The fourth cell of the 2×2 is h2 itself.

| arm | augment | lr | iter-040 | iter-045 | Polyak 31–45 |
|---|---|---|---|---|---|
| **L1** | group | 2e-4 | +441.1 (2) | +450.4 (4) | **+550.1** (2) |
| **L2** | group | 2e-5 | +565.5 (1) | +509.5 (2) | **+588.4** (3) ← promoted |
| **L3** | none | 2e-5 | +449.5 (1) | +326.9 (2) | +306.0 (1) |
| **h2** | none | 2e-4 | — | +238.1 @ iter-195 (4) | — |

*(parentheses = opponent count; ratings on few opponents are provisional — see §5)*

**The scale.** h2 ran **135 iterations** from `iter-60` at lr 2e-4 and gained **+1.2 Elo**.
*(Editor's note, added when this record was published: the table's own figures, +219.3
for the seed and +238.1 at iter-195, give +18.8. The +1.2 is as originally recorded, from a
fit this record does not identify. Either way the old recipe gained under +20.)*
That is the plateau this campaign existed to break. L2 gained **+369** in 45 iterations
from the same seed on the same engine.

**Head-to-head**, 100 games each, 128 sims, 50 paired openings:

| matchup | result | win rate | implied Elo |
|---|---|---|---|
| `aug-loop-001` vs `h2-iter-60` (its own seed) | 90–10 | 90% | +382 [+270, +493] |
| `aug-loop-001` vs `distill-aug-001` (prev champion) | 73–27 | 73% | +173 [+97, +249] |
| `aug-loop-001` vs L2 iter-045 (its own final) | 61–39 | 61% | +78 [+8, +147] |

The joint fit gave the following rating differences. The third column expresses the magnitude of each difference in combined standard deviations.

| Contrast | Elo difference | Combined standard deviations from zero | Verdict |
|---|---|---|---|
| promoted − previous best | +177.3 | 4.63 | resolved |
| promoted − base | +369.1 | 10.69 | resolved |
| augmentation at matched LR (L2 − L3) | +179.5 | 3.30 | resolved |
| Polyak − its own final (L1) | +99.8 | 2.27 | resolved |
| augmentation at iter-040 (L1 − L3) | −8.9 | 0.16 | **unresolved** |

---

## 3. Decision log

Each entry: what was decided, the evidence, and what followed.

**D1 — Promote on the head-to-head, not the pool rating.**
The pool rating (+588) rested on two opponents at the time. The promotion question is
narrower — "is this better than what is being served?" — and a direct 100-game match
against weights verified sha-identical to the served checkpoint answers it without depending on
the graph. Result 73–27, Wilson 95% CI [+97, +249], excludes zero. *Vindicated:* the
anchor edge later put the joint fit at +177.3, agreeing with the head-to-head's +173 by an
independent route.

**D2 — Promote the average, not any single iteration.**
L1's Polyak average beat its own final by +99.8 at 2.27 sd, and L2's beat both its
endpoints. That is the signature of an arm bouncing in a noise ball rather than climbing,
and §5a item 5 pre-committed the response. The published checkpoint is therefore the
window average.

**D3 — Stop adding pool edges when the engine checkout was lost.**
The recorded engine combined five files matching revision `04f6dda`, two from a later revision, and a WASM-PUCT wrapper from neither. New matches on an arbitrary revision could not be pooled with those already played. The 73–27 promotion match used the verified build.

**D4 — Reconstruct the engine from surviving milestone stages.**
Three independently preserved evaluation bundles from August 22–24 agreed on all eight transitive dependencies. Their per-file digests identified the search that generated the original edges.

**D5 — Execute §5b on L1 rather than stopping.**
L1 met the pre-committed trigger (cos −0.075, Polyak winning at 2.27 sd).
The run resumed at half the learning rate (2e-4 → 1e-4) for iterations 46–75.
Completed 2026-08-24T22:47Z, 30 iterations, zero failures, dose 0.12 verified in the
runlog. **Unmeasured** — see §6.

**D6 — Do not abort on rising training loss.**
Policy loss rose on its own window for the first ~12 resumed iterations (mean +0.052).
Loss is instrumental here; strength binds. It settled back to −0.019 over the following 10,
confirming a transient. Acting on it would have been wrong.

---

## 4. Retractions

Claims made and withdrawn. Recorded because a record that only keeps the correct claims
is not a record.

**R1 — "Symmetry augmentation broke the plateau."**
Stated when only L1 and its base were measured. **Withdrawn** when L3 landed: at
iteration 040 the *no-augmentation* control sits within 0.16 sd of L1. Both augmentation
and the LR change do real work; the isolated augmentation effect is the L2 − L3 contrast
(+179.5, 3.30 sd), not the L1-vs-h2 gap.

**R2 — "Promoted and serving as default."**
Stated on `/healthz` evidence alone. **Incomplete:** the UI has its own static roster and
still listed six checkpoints with `distill-aug-001` default, so the new model was loaded
and unreachable. The discrepancy was caught by checking the UI.

**R3 — "The verdict is rendered."**
The first §6 verdict fired on a partial matrix from a job armed with the wrong wait
condition. Superseded by the fit in §2.

---

## 5. Defects found, and the guards that close them

| Defect | Consequence | Guard |
|---|---|---|
| Augmentation setting dropped before training (PR #37) | Three successful first iterations measured the wrong treatment. | Read back the trainer's effective setting for each arm. |
| Shell expansion in generated comments (PR #42) | Backticked prose executed once per iteration. | Exercise the generated script, including comments. |
| Standing dose override (PR #29) | A 0.03 ceiling effectively became 5.0 and admitted doses of 0.24 and 2.4. | Require a run-specific recorded override. |
| Monitors matched their own command lines | Completed runs looked alive and an active driver looked stopped. Eleven stale monitors were up to nine days old. | Track the worker's identity and completed artifacts. |

**The lesson that recurs.** Defect 1 was the third instance of the same class (after
`QZ_TRAIN_KL_TARGET` and `QZ_DOSE_OVERRIDE_REASON`), and was caught **only** because the
plan says to read the runlog rather than the launch line. Had it not been, 45 iterations
would have completed green and read out as a clean null for augmentation.

The first scan missed the comment-expansion bug. Its pattern assumed a line-ending delimiter and missed a delimiter followed by a pipeline.

## 6. Open items

1. **Evaluate L1 iterations 46–75.** The §5b arm completed and **no checkpoint from it has
   played a single game**, so whether halving the LR rescues a noise-ball arm is unanswered.
   CPU only, ~2–3h. L1 starts ~140 Elo behind the champion, so the likely readout is "the
   prescription is sound but the arm was already beaten" rather than a new champion.
2. **Thin ratings.** 082 sits at +565 on **one** opponent. The promotion does not depend on
   it; the table in §2 implies more precision than those rows have.
3. **§5c (deeper search) did not trigger.** It requires cos > 0 with a closed value gap;
   L1 showed the opposite signature.

---

## 7. Evidence and subsequent research

The historical joint fit used 170 match edges. Member-to-checkpoint mappings, per-iteration settings, engine digests, and aborted first iterations were recorded separately. The [augmented-loop plan](AUGMENTED-LOOP-PLAN.md) contains the pre-registered contrasts and diagnostics. The [chronology](README.md) follows the subsequent oracle, wall-phase and search experiments.

The later [search audit](Q-HEAD-PLAN.md) found that the historical pool used a depth-one root search. The pool rating and promotion margin above describe that instrument. Section 12 of the audit reports the separate full-tree comparison.
