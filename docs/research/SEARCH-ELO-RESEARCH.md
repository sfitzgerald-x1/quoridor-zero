# SEARCH-ELO-RESEARCH — is there anything left to try?
2026-09-05. Companion to NEXT-LEVERS-RESEARCH.md (2026-08-29) and Q-HEAD-PLAN.md.
Written after the 2026-09-01..05 search work (batching, cache, tree reuse, endgame solver,
width sweeps) and a literature pass. Sources at the bottom; local claims cite the doc.

## 0. The answer in one paragraph

Yes, and the first thing left to try is not a lever but a measurement. Every strength ranking
this campaign produced before 2026-09-01 — the pool Elo, the champion promotion, the −32
verdict on auxiliary value heads, and the −75 "erosion" that concluded the training loop is
dead — was a **depth-1 tournament**: the evaluation harness made ~5 network calls per position
at every sims setting (Q-HEAD-PLAN §11). The same weights play ~600 Elo stronger with the real
tree (Q7), and the plan's own text says the *ordering* of two nets need not survive tree
evaluation because depth-1 barely consumes the value head. The tree re-read (Q8) was named the
next step on 2026-08-31 and never ran. **It is running now** (§3). Until it lands, the loop's
"eight nulls" cannot be read; after it lands, the ranked list in §4 is what is left: the
self-play root width the loop never trained at, a lower-variance value target, KataGo's
playout-cap randomisation (already implemented, never armed), two trained arms that were never
rated, and three deployment-only wins measured at +50..+100 Elo elsewhere.

## 1. What has moved Elo here, and with which instrument

| lever | measured effect | instrument | ref |
|---|---|---|---|
| completed-Q policy targets (replacing halving visit counts) | from-scratch attractor 52/44/32 → 65/62/48 | fixed-opponent win rates | APPROACH.md; NEXT-RUN-PLAN W1 |
| 128 → 512 sim self-play | +80..+120 over seed; replicate arms 13 Elo apart | pool Elo, depth-1 | MORNING-REPORT §2 |
| low LR in the loop (1e-4 / 2e-5) | +93 ± 40; L2 at 2e-5 = the champion arm | pool Elo, depth-1 | AUGMENTED-LOOP-PLAN §1; RECORD §2 |
| **symmetry augmentation in the loop** | **+179.5** isolated at matched LR (3.3 combined sd from zero); +369 with the LR change | pool Elo, depth-1 | RECORD §2 |
| Polyak tail average | +78..+100 over own final; **cannot move the mean** (T8) | pool Elo, depth-1 | RECORD D2; Q-HEAD-PLAN §9 |
| distillation from reanalysed (2048-sim) targets | +296; +131 [62, 211] over base at lr 2e-5 | pool Elo, depth-1 | FOOTPRINT 2026-08-20 |
| **tree search at play** (PUCT tree vs raw policy, same weights) | **+912 [722, 1034]** | paired, real tree | Q-HEAD-PLAN §12 |
| play-time sims 512 → 2048 | +241, p = 0.012 | paired | FOOTPRINT (g1 section) |
| root width at play, 512 sims, 24 vs 6 | +154 [76, 250] | paired, real tree, ab-match | Q-HEAD-PLAN §15 |
| leaf batching + evaluation cache | 2.6× and 1.9× fewer round trips, bit-identical | wall clock | this week |

Two laws the ledger keeps confirming: **structure beats volume** (the one loop-side win added
provably-correct labels; every volume lever nulled), and **search converts value quality into
strength** (A1: the champion's advantage at stock ≤ 1 is entirely in what it *believes*, not
what it plays, and the conversion step is search).

## 2. What has not (all measured)

| lever | result | note |
|---|---|---|
| deeper self-play in the loop: g1 @1024, f1 @1600, d2 @2048 | +126 vs +144 seed (culled); no advantage at 80-Elo power; void (ran at 128) | "train at greater depth" closed |
| deeper LABELS on identical positions | −3 ± 44 | |
| 3× net capacity, cold, 1 epoch | 54–46, ns | uninformative, not null |
| 20× opening book + rotation | small-or-null | |
| 135 more iterations of the champion recipe (h2) | +1.2 Elo | |
| absorption / train-to-KL-target | −73 → −102 → −115, monotone | HARMFUL |
| dense auxiliary VALUE heads (margin, wall-map, plies) | −24 @15, −32 [−53, −11] @30 | depth-1; TD got smoother while truth got worse |
| self-play width 12 → 32 | −280 | visit-count-target era; never re-run under completed-Q |
| exact zero-stock endgame solver in the neural search | 0.0 Elo at 512/128/32 sims | fires on 25% of moves, changes 1 game in 64 |
| tree reuse (same-tree subtree carry-over) | −95..−191 at two of three configs; no time saved | |
| virtual loss > 0 | a different search; harmful before a duplicate-leaf bug fix, unresolved after | keep 0 |
| policy-target smoothing floor | null | |
| warm start under visit-count targets | collapse to 0/0/0 | fixed by the target, not by LR/moments |
| anchor corpus; a1–a4 stabiliser ablation | **no outcome recorded anywhere** | launched 2026-08-09 |

## 3. Three things that gate every conclusion above

**3a. The depth-1 instrument — Q8 DONE 2026-09-05, every ordering SURVIVES and GROWS.**
`gumbelRootSearch` evaluates each root child once: 5.06 distinct evaluations per position at
sims 8 through 2048, byte-identical play. Three comparisons were re-read with both sides on
the native PUCT tree at 128 sims / width 6 / cPuct 1.4, 512 paired seat-swapped games each,
hashed openings (`runs/qhead/q8-tree-reread/`):

| comparison | tree (Q8) | 95% CI | depth-1 said | verdict |
|---|---|---|---|---|
| erosion: wp-ctl-iter-030 vs 085 | **−137.8** | [−160, −116] | −75 | REAL, and worse: the loop at its production regime loses ~138 Elo from its own champion in 30 iterations |
| Track C: wp-aux-030 vs wp-ctl-030 | **−28.6** | [−49, −8] | −32 | CLOSED. Dense value-side heads are harmful on the tree too |
| gap: 085 vs 051 | **+498.4** | [456, 552] | +370 | pool ranking stands; the tree consumes 085's better value head |

Reading: depth-1 measurement *understated* every effect that runs through the value head. The
pool ranking, the promotion, and the eight-null ledger are all confirmed as tree results. The
erosion is the central fact of the campaign and the first thing any loop-side lever must beat.

**3b. The opening sampler.** Until 2026-09-05 `ab-match` drew `BOOK[(SEED_BASE + p) % 200]`
with a worker stride of 10000, and 10000 % 200 == 0: one arm sampled **2 of 200
openings**. Arms with different pairs-per-worker drew different opening *sets*; a 60-Elo batch
effect was read as a width effect. Fixed by hashing (94 distinct openings per arm now; guard
test in `training/distributed/q5-search-vs-prior.test.mjs`). Q10 (128/512), Q13 (256) and the 4096 sweep all
ran arms at different pairs-per-worker, so the width table shipping in the site
(`js/normal-duel-root-width.mjs`) rests on confounded reads for 128/256/512.

**The 4096 entry is now measured properly — DONE 2026-09-05.** Each width vs width 12 at equal
4096 sims on both sides, champion weights, real tree, hashed openings (~140 distinct per arm),
~250 pairs each (`runs/qhead/w4096h2h/`):

| width | pairs | score vs 12 | Elo | 95% CI | sweep/split/loss |
|---|---|---|---|---|---|
| 10 | 253 | 0.5198 | +13.7 | [−5, +33] | 30/203/20 |
| 11 | 251 | 0.5020 | +1.4 | [−12, +15] | 13/226/12 |
| 12 (control, self-match) | 249 | 0.5000 | 0.0 | — | 0/249/0 |
| 13 | 254 | 0.3740 | **−89.5** | [−114, −66] | 12/166/76 |
| 14 | 253 | 0.4348 | **−45.6** | [−66, −25] | 13/194/46 |

Reading: **12 stands.** 10 and 11 are indistinguishable from it; 13 and 14 are significantly
worse, and not monotonically (13 worse than 14), which is what a sequential-halving schedule
does with a candidate count that does not halve cleanly — the earlier "peak at 13" was the
opening artefact and nothing else. The self-match control is 0/249/0: with identical players
and a ply-keyed search seed, both games of a pair are seat-mirrors, so every pair splits
exactly; it proves the harness is symmetric, not that openings are balanced.
`rootWidth(4096) = 12` in the site is correct; `ws4096` was launched at 12. The 128/256/512
entries remain confounded and are worth the same head-to-head when a CPU window is idle.

**3c. Erosion.** Seed the loop from the champion, at the champion's exact recipe (verified:
wp-ctl ran 1200 steps × 2e-5 = dose 0.024, group augmentation, window 15 — identical to L2),
and it loses ~75 Elo by iteration 5 and sits there; Polyak-averaging the tail recovers nothing
(T8). A loop that cannot *hold* its best checkpoint cannot push past it, and every loop-side
lever since Track C was measured against that descending baseline. Whether it is real is 3a's
first row.

**3d. THE ENGINE LINEAGE BUG — found 2026-09-05 ~15:00Z, and it confounds everything since 08-30.**
FOOTPRINT (R2, ~08-27) records that the staged engine `ce7de073` — `origin/main` at #35 —
**never received PR #26**, the mctx qtransform: it labels with `(50+maxN) × 1.0 × rawQ` and
completes unvisited actions with the raw root value, which with a saturated value head makes
the completed-Q target "a coin-flip mixture". Its own CONSEQUENCE line: *"do not generate
another corpus with the `release` engine until #26 is reconciled into main alongside
#34/#35."* The champion's arm (L2) ran `4470335d`, the branch WITH #26. Then Track C
(wp-ctl/wp-aux, 08-30), the erosion measurement (Q2/Q4/T8/Q8), and all of today's arms ran
`ce7de073`. Verified today: `origin/main` has no `qtransform`, `C_SCALE = 1.0`; the branch
has `VALUE_SCALE = 0.1` + min-max rescale + v_mix; the site checkout (today's eval engine and
the live site) is on the no-#26 lineage too. So:
- the −138 "erosion" was measured on a loop generating known-defective targets. Whether the
  loop erodes at all is now an OPEN question, not a finding;
- Track C's −32 and today's width/PCR arms are relative reads inside a defective regime;
- the site plays with a Gumbel root whose σ spans ±50 (raw Q × 1.0) instead of ~5 — a more
  Q-greedy, less prior-guided root than the one the net was trained to be consumed by. A
  #26-vs-no-#26 play-time A/B at 4096 is cheap and owed.
Second finding from the same map: main's self-play DTO has no `deny_unknown_fields` and
main has zero Dirichlet code, so `ws512w24d`'s `dirichletEpsilon` was **silently dropped**
— that arm was an exact-recipe REPLICATE of `ws512w24`, and its 70-Elo divergence from it by
iteration 30 (−132 vs −201 vs 085; −33 vs −79 vs the control) is the **arm-to-arm variance**
of this loop. Any single-arm read narrower than ~±70 Elo at 30 iterations is over-claimed.

**Reads at 30 (both on the buggy engine):** `ws512w24` −78.7 [−100, −58] vs wp-ctl-030,
−200.9 [−226, −178] vs 085; replicate (`ws512w24d`) −32.7 [−56, −10] and −132.3 [−154, −111].

**Engine correction.** Combined the completed-Q transform, classic root and Dirichlet changes (PRs #26–28) with the main engine.
Eight conflicted files resolved toward v3 semantics while keeping main's schema-v2 record and
subtree-visit changes; main's superseded `completed_q`/`improved_policy`/`sigma` copies and
their unit tests removed; three golden-digest pins re-baselined with provenance notes
(`dirichlet_root`, `root_mode_classic`) and the schema-v2 fixture re-minted from the merged
build (its decisive arm re-based to seed 42 / cap 200 so the z column stays exercised — under
v3 the old options drew all eight mock games). **19 of 19 suites, 200 tests, 0 failures.**
The resulting build digest began `8f4557ccb7dcb69a`. Each arm selected its engine explicitly, so existing arms could complete on their original builds.

**Fixed-engine arms — LAUNCHED 16:37Z / 16:40Z, seeded from 085, exact wp-ctl recipe:**
`ws512w6f` (512 / width 6 — the production control on the fixed engine; the decisive erosion
re-test) and `ws4096f` (4096 / width 12 on the fixed engine). Both verified
`resumed at iteration 1` with `WASM_RELEASE=…/wasm-v3fix/release` in the iteration-1 Job; the
runlog's `engineBuild` must read `8f4557ccb7dcb69a` at iteration 1 (one-shot check armed).
`ws512w6p` (playout cap, buggy engine) STOPPED at iteration 7 as uninterpretable; `ws4096`
(buggy engine, iteration 9) kept until `ws512w6f` reads out.
**Mechanistic confirmation at iteration 1 (17:00Z), before any Elo read.** The fixed engine
reproduces the champion arm's target regime exactly, and the buggy arms' entropy is the bug:

| arm (engine) | iteration | H(target) | top-tie fraction | nonzero / legal | policy CE start |
|---|---|---|---|---|---|
| L2, the champion's arm (`4470335d`, with #26) | 1 / 2 / 3 | 0.311 / 0.316 / 0.311 | 0.000 | 70.0 / 70.0 | 1.30 |
| **`ws512w6f` (`8f4557cc`, merged fix)** | 1 | **0.309** | **0.000** | **70.2 / 70.2** | **0.92** |
| **`ws4096f` (`8f4557cc`, merged fix, 4096 sims)** | 1 | **0.201** | **0.000** | **66.9 / 70.6** | **1.18** |
| wp-ctl (`ce7de073`, no #26) | 1 | 0.858 | 0.003 | 66.9 / 71.0 | 1.66 |
| `ws512w24` (`ce7de073`) | 1 | 0.909 | 0.005 | 70.0 / 74.4 | 2.49 |
| `ws4096` (`ce7de073`) | 1 | 0.982 | 0.006 | 53.7 / 69.7 | 3.03 |

FOOTPRINT R2 predicted precisely this: the buggy target's spurious "prior restricted to the
unexamined moves" cluster inflates entropy 0.33 → 0.84, and removing it "takes corpus entropy
back to 0.33-0.36, i.e. production's number". The fixed engine's 0.309 IS production's number;
the buggy arms' 0.86-0.98 was never information. And the champion's policy fits the fixed
engine's targets at CE 0.92 — it fits the buggy targets at 1.66-3.03 — so every loop seeded
from the champion on `ce7de073` began by being pulled toward targets its own generator
would never produce. That is a mechanism for the "erosion", stated before the Elo read.
**Play-time A/B of the lineage — LAUNCHED 17:55Z** (`runs/qhead/engine-ab/`): the fixed search
(`8f4557cc`) vs the current search (`wasm-batched`, no #26) on the SAME champion weights,
512 sims / width 6 / cPuct 1.4, unbatched pump both sides, hashed openings, 256 pairs.
Pre-registered: a positive Elo for the fixed side means the site has been playing with a
Gumbel root whose σ is on the wrong scale and should switch engines; zero within ±45 means
the qtransform is a training-side matter only. Harness change to make it possible:
`ab-match` now takes `WASM_RELEASE_A/B` (per side, stamped in the summary as
`wasmReleaseA/B`) and `search-mode.mjs` keys each wasm call on its own presence — the
main-lineage build has no `policyWidth()` but does have `pendingLeafMask()`, and skipping
that call hands `submit()` an all-zero mask, a NaN softmax and `invalid_evaluation` (found
by the smoke, not by reading: a narrow grep had hidden the export).
**Play-time A/B RESULT (18:40Z): NULL.** 254 pairs, score 0.5000, **0.0 Elo [−25, +25]**,
sweep/split/loss 43/168/43 (the two sides are different programs — 86 decisive pairs —
that play equally). Every worker summary stamps `wasmReleaseA = wasm-v3fix`,
`wasmReleaseB = wasm-batched`. So the qtransform changes what the loop LEARNS FROM, not
how the net PLAYS at 512/w6: the site keeps its engine, and none of today's play-time
measurements (Q8, the width sweeps) are distorted by the lineage. The lineage bug is a
training-side bug, exactly as the ledger's R2 note framed it.
**READ 5 — `ws512w6f` at iteration 15 (19:40Z): PASS, WITH MARGIN. THE EROSION WAS THE ENGINE.**
Tree instrument, 128/w6, hashed openings, 512 pairs each:

| arm at iteration 15 | vs champion 085 | vs wp-ctl-015 (buggy engine) | sweep/split/loss vs 085 |
|---|---|---|---|
| **`ws512w6f` — production recipe, FIXED engine** | **+24.5 [+4, +45]** | **+126.4 [+105, +149]** | 134/280/98 |
| `ws512w24` — width 24, buggy engine | −169.3 [−194, −147] | −68.2 [−88, −48] | 35/210/266 |
| `ws512w24d` — replicate of the above | −171.5 [−195, −149] | −67.3 [−88, −47] | 30/218/264 |

Pre-registration required within ±40 of 085 AND ≥ +60 over the control at the same iteration:
+24.5 and +126 clear both. The champion's own recipe, seeded from the champion, on the engine
the champion was built with, is ABOVE its seed after 15 iterations, with the interval
excluding zero. On the buggy engine the identical recipe was −138 by iteration 30.
**Verdict: the loop never eroded. It was fed defective targets from 2026-08-30 onward.**
What this re-labels: Q2 (−75), Q4, T8, Q8's erosion row (−138), Track C's −32, and every
2026-09-05 read on `ce7de073` (width 24, "Dirichlet", playout cap) — all measured on a loop
training toward targets its generator never produces. The "loop is dead" program
(ratchet, Q-head reordering, equilibrium theory T2) rested on that instrument and dissolves;
the eight-null ledger is unaffected only where the nulls predate 08-30. The mechanistic
signature (§3d table above) predicted this an hour before the Elo read.
**Arms now (all fixed engine, seeded from 085, wp-ctl recipe):** `ws512w6f` runs to 30;
`ws4096f` (4096 / width 12, 71 min/iteration) is the live bet for pushing PAST the champion;
`ws512w24f` (512 / width 24, launched 19:52Z, control = `ws512w6f`) re-asks the width
question on a loop that works — the buggy-engine −65 for width 24 is void with the rest.
`ws4096` (buggy) STOPPED at iteration 12. Next reads at each arm's 15 and 30 on the tree
instrument; the pool Elo of any checkpoint that beats 085 by more than the ±70 arm variance
at 30 is the promotion question, and that read goes through `pool_elo.py` with the tree.
**READ 6 — `ws512w6f` at iteration 30 (22:20Z): HOLDS AT THE CHAMPION'S LEVEL.** vs 085
**+4.1 [−17, +25]** (128/260/122); vs wp-ctl-030 **+60.3 [+40, +81]**. Pre-registration
(within ±40 of 085 at 30) is met. Two readings, stated separately:
1. The loop on the fixed engine does not erode: +24.5 at 15, +4.1 at 30, both within the
   ±70 arm-to-arm variance of a single arm. The buggy-engine control was −138 here.
2. It does not clearly climb past its seed either at 512/w6 — which is the recipe's KNOWN
   behaviour from a champion-level seed (h2: 135 iterations, +1.2 Elo). The engine fix
   restores the loop to that behaviour; it is not by itself the lever for going past the
   champion. That question now rests with `ws4096f` and `ws512w24f`.
Note the non-transitivity: via 085 the fixed-vs-buggy gap at 30 "should" be ~+142, the
direct match says +60 [40, 81]. Same phenomenon recorded on 2026-09-04 (a 223-Elo
non-transitivity among same-net search comparisons): paired Elo is a matchup statistic,
not a scalar, and the vs-085 column is the one the pre-registration is written against.
**READ 7 — `ws512w24f` (width 24, FIXED engine) at iteration 15 (23:00Z):** vs 085
**+2.0 [−18, +22]** (117/281/114); vs wp-ctl-015 +82.3 [+61, +104]. The fixed-engine width-6
control read +24.5 [+4, +45] at the same iteration, so width 24 sits ~22 Elo below width 6 —
not resolved at single-arm power, same sign as the buggy-engine read but a fraction of its
size. On a working loop, self-play root width is not a lever either way at 512 sims. Runs to 30.
**Replicate control `ws512w6f2` launched 23:01Z** (identical recipe to `ws512w6f`, fixed
engine, verified resumed at iteration 1 on `wasm-v3fix`): it measures the fixed-engine
arm-to-arm variance directly and gives `ws4096f` a two-arm control mean at 15 and 30.
**`ws512w6pf` launched 2026-09-06 01:36Z** after `ws512w24f` reached iteration 30: playout-cap
randomisation (25% of shards at 4096 over a 512 base) at the production width on the FIXED
engine — the KataGo value-data lever, now with a clean two-arm control (`ws512w6f`,
`ws512w6f2`). Verified resumed at iteration 1 with `SIMS_HI=4096 SIMS_HI_FRACTION=0.25` and
`WASM_RELEASE=wasm-v3fix` during self-play. ~49 min/iteration; reads at 15 and 30.
**READ 8 — `ws512w24f` (width 24, fixed engine) at iteration 30 (01:20Z): +42.6 [+21, +64] vs 085.**
The first fixed-engine checkpoint whose interval EXCLUDES ZERO against the champion
(160/252/97 vs 085; +131.9 [+112, +153] vs wp-ctl-030). Read it against its own trajectory
and the variance, not on its own: width 24 went +2.0 at 15 → +42.6 at 30, while the width-6
control went +24.5 → +4.1. The two arms cross, the gap at each milestone (−22, then +38) is
inside the ±70 arm-to-arm variance measured from the accidental `ws512w24`/`ws512w24d`
replicate pair, and this is a SINGLE arm. It is a candidate, not a result: `ws512w6f2`
(replicate control) is what turns it into one, and a promotion needs pool Elo.
Standing rule from this campaign: an effect smaller than the replicate spread is a
hypothesis. What IS established: on the fixed engine no arm erodes, and two of four
milestone reads sit above the champion.

**Interrupted runs, September 6.** The scoring workers finished all 512 pairs in both comparisons, including the +42.6 result. Workers resumed from iterations 8, 15 and 1. An obsolete arm advanced its iteration counter from 310 to 311 without writing data. Its last usable weights were iteration 309.
**Resume gotcha, found while recovering from the restart:** `--iterations` is a count from
the RESUME point, not a target total, so a relaunched arm runs longer than its counterpart —
the paired-A/B length divergence this project has recorded before. `ws512w6f2` (resumed at 15)
was stopped by hand at 30 complete and its GPU released; `ws512w6pf` (resumed at 1) lands on 30;
`ws4096f` (resumed at 8) will be stopped when its iteration-30 milestone fires.
**READ 9 — THE REPLICATE CONTROL, and it resizes every single-arm claim (2026-09-06 05:00Z).**
`ws512w6f2` is `ws512w6f`'s recipe exactly, different seed, same fixed engine. All vs 085:

| | @15 | @30 |
|---|---|---|
| `ws512w6f` (control) | +24.5 [+4, +45] | +4.1 [−17, +25] |
| `ws512w6f2` (replicate) | **−16.6 [−38, +4]** | **−36.8 [−58, −15]** |
| spread between them | **41.1** | **40.9** |
| `ws512w24f` (width 24) | +2.0 | +42.6 [+21, +64] |

**Fixed-engine replicate spread ≈ 41 Elo, at BOTH milestones** — so a single arm's sd is
~29 and each within-arm CI (±21) is HALF the real uncertainty. The buggy-engine pair gave 69;
41 is the honest figure for this recipe.
Re-reading the two live claims against it:
1. **No erosion — confirmed, and now on two arms.** The four fixed-engine width-6 readings are
   +24.5, −16.6, +4.1, −36.8, all within ~37 of the champion, against −138 for the identical
   recipe on the buggy engine. That verdict does not depend on one arm.
2. **The loop does not CLIMB either.** The two-arm control mean at 30 is **−16.4**, slightly
   below the seed. "Holds its champion" is supported; "improves on it" is not.
3. **Width 24's +42.6 is +59.0 above the two-arm control mean — about 1.7σ of arm noise
   (σ_diff ≈ 35). Suggestive, NOT resolved.** `ws512w24f2` (replicate, same seed-085 start,
   fixed engine) launched 05:03Z on the GPU `ws512w6f2` released; it is the only thing that
   turns this into a result. Standing rule, now measured rather than asserted: an effect
   under ~41 Elo between arms is a hypothesis.
Also visible here: `ws512w6f2` is 41 Elo BELOW `ws512w6f` against 085 yet 133 ABOVE it against
wp-ctl-030 (+193.6 vs +60.3). Same non-transitivity as 2026-09-04 and READ 6 — the vs-wp-ctl
column is a matchup statistic, not a yardstick. Read the vs-085 column; that is what the
pre-registration is written against.
The width-24 replicate stopped between iterations with its state intact. Recovery used the remaining iteration count and verified the engine build before resuming.
**READ 10 — BOTH WIDTHS NOW HAVE TWO ARMS AT ITERATION 15 (2026-09-06 08:30Z).** All vs 085:

| | arm A | arm B | mean | within-pair spread |
|---|---|---|---|---|
| width 6 | +24.5 [+4, +45] | −16.6 [−38, +4] | **+3.9** | 41.1 |
| width 24 | +2.0 [−18, +22] | **−6.8 [−27, +13]** | **−2.4** | 8.8 |

**Width effect at iteration 15: −6.3 Elo. Nothing.** Four independent arms, same seed
checkpoint, same fixed engine, all land within ±25 of the champion with a grand mean of
+0.8. That is the plateau stated cleanly: the loop reproduces its seed and neither erodes
nor climbs, and root width does not move it.
Note on the variance estimate itself: the width-6 pair spread 41 and the width-24 pair
spread 8.8, pooled 25. With two arms per cell the spread is very poorly determined, so
"±41" from READ 9 was one noisy draw. Treat the honest single-arm uncertainty as roughly
10 to 40 Elo and require a replicate for anything inside that band. The one open number is
`ws512w24f`'s +42.6 at iteration 30; its replicate reaches 30 in about 2.5 hours and will
either confirm it or return it to the band.
**READ 11 — WIDTH 24 REPLICATES AT ITERATION 30, AND THE TRAJECTORY IS THE RESULT
(2026-09-06 11:00Z).** The four fixed-engine arms, all seeded from 085, all vs 085:

| | arm A | arm B | mean | within-pair spread |
|---|---|---|---|---|
| width 6 @15 | +24.5 | −16.6 | +3.9 | 41.1 |
| width 24 @15 | +2.0 | −6.8 | −2.4 | 8.8 |
| width 6 @30 | +4.1 | −36.8 | −16.4 | 40.9 |
| **width 24 @30** | **+42.6 [+21, +64]** | **+39.5 [+19, +61]** | **+41.1** | **3.1** |

The prediction was that the replicate would fall back into the band. It reached +39.5 against +42.6,
three Elo apart, both intervals excluding zero against the champion.

**The trajectory is the cleaner statistic, and it separates perfectly.** Each arm is its own
control, so the arm-level offset carrying the ±41 spread cancels:

| arm | 15 → 30 |
|---|---|
| width 6, A | **−20.4** |
| width 6, B | **−20.1** |
| width 24, A | **+40.6** |
| width 24, B | **+46.3** |

Within-cell agreement is 0.3 and 5.7 Elo; the between-cell difference is ~64. A tenfold
separation, on four arms, with the sign consistent inside each cell. **Width 6 declines from
iteration 15 to 30. Width 24 climbs.** At iteration 15 alone the width effect is −6.3, i.e.
nothing: this is a difference in what the loop DOES over iterations, not a level offset.

**What this changes.** It is the first positive training-side signal since symmetry
augmentation, and it directly contradicts the READ 1 verdict ("width 24 self-play erodes
FASTER; search width is NOT the erosion fix") — that read was on the broken engine, where a
wider root only gathered more of a defective target. It also vindicates Q10 from the other
side: width 24 at 512 sims is +154 Elo better AT PLAY, and training at the better search
width eventually pays, but only after ~15 iterations and only once the targets are correct.
The plateau answer in §0 needs amending: the loop is not inherently unable to climb. At the
production width it declines; at the width its own search is strongest, it climbs.

**Caveat, stated plainly.** Two arms per cell. A strict t-test on 2 degrees of freedom is
far too wide to call this significant on the levels alone. The evidence is the paired
design plus the within-cell agreement, not the interval. The confirming experiment is
extension, not more pairs: if width 24 is genuinely climbing it should keep climbing past 30.
**Resume defect.** The inference server published updates in memory while its restart pointer still named the seed. Restarting could silently undo every training iteration. The fix persisted the latest weight identity and compared it to the served version.

**READ 12 — THE 4096 ARM AT ITERATION 15, AND THE SINGLE VARIABLE BEHIND EVERY ARM
(2026-09-06 12:00Z).** `ws4096f` (4096 sims, width 12) reads **−64.5 [−86, −44]** vs 085,
60 to 90 Elo below every other fixed-engine arm at the same milestone. Lining all five up
against the target statistic their own runlogs report over iterations 1-15:

| arm | visits/candidate | mean H(target) | support (nonzero/legal) | outcome |
|---|---|---|---|---|
| 512 / width 24 | 21 | **0.370** | 71.2 / 71.2 | **+41 at 30, climbing** |
| 512 / width 6 | 85 | 0.314 | 70.9 / 70.9 | −16 at 30, declining |
| 4096 / width 12 | 341 | **0.203** | **66.0 / 69.5** | −64.5 at 15, worst |

**Monotone in target ENTROPY, and inverted in visits per candidate.** More resolution per
candidate produces a sharper target and a worse loop. The 4096 arm is the only one that has
lost full support: 66.0 nonzero entries against 69.5 legal, so a deep, narrow search
underflows part of the tail to exactly zero and discards which non-argmax moves are
plausible. The argmax it buys instead is nearly the same one 512 simulations already found.

**This is the campaign's oldest finding, restated.** The original plateau at 52/44/32 was
caused by a degenerate target: visit counts with 8.3 nonzero entries of 41 legal and
top1 == top2 on 72% of positions. Completed-Q fixed it by giving full support. The variable
was never "how good is the search"; it is **how much of the search's opinion survives into
the target**. Every arm in this campaign now falls on that one axis, and so does the
attractor that started it:

    8.3/41 support   (visit counts)      -> plateau at 52/44/32
    66/69.5, H 0.20  (4096 sims, w12)    -> -64.5 and falling
    71/71,   H 0.31  (512 sims, w6)      -> holds, drifts down ~20 per 15 iterations
    71/71,   H 0.37  (512 sims, w24)     -> CLIMBS ~+43 per 15 iterations

It also explains the three deeper-search nulls (g1 at 1024, f1 at 1600, d2 at 2048) without
appeal to noise: deeper search sharpens the target, and sharper targets are worse here.
Depth is worth a great deal AT PLAY (+912 for the tree, +241 for 512 -> 2048) and negative
IN TRAINING, which the ledger had recorded as a puzzle and is now one fact.

**`ws4096f` continues to iteration 30 rather than being cut now.** The width verdict turned
on the within-arm 15 -> 30 trajectory, not on levels, and the width-24 arms were flat at 15
before climbing. Judging this arm on its level at 15 would repeat exactly the error that
trajectory analysis corrected. Its remaining cost is ~15 GPU-hours; the answer is worth it,
and if it declines further it kills training-side depth for good rather than leaving a
fourth ambiguous null.
**READ 13 — THE CHAMPION-REFERENCED INSTRUMENT DEGRADES WITH DRIFT, AND THE WIDTH RESULT
SURVIVES ANYWAY (2026-09-06 17:30Z).** Two findings, and the second only became trustworthy
once the first was understood.

*The instrument.* `ws512w24f2` read +189.9 vs 085 at iteration 45 and +205.2 at 60, which
would make it the strongest checkpoint this project has produced. Its replicate `ws512w24f`
read +65.9 at 45. Head to head on fresh openings, **arm B LOSES to arm A by 45.7 [−66, −26]**.
Both fixed references agree with each other and disagree with reality, and they agree for a
reason: 085 is the champion and wp-ctl-030 is a descendant of 085, so they are the same kind
of opponent. An arm that drifts into beating that family scores as "stronger" without being
stronger.

| reference | arm A @45 | arm B @45 | implies B − A |
|---|---|---|---|
| vs 085 | +65.9 | +189.9 | +124 |
| vs wp-ctl-030 | +86.6 | +294.9 | +208 |
| **direct A vs B** | | | **−45.7 [−66, −26]** |

The distortion GROWS WITH DRIFT: at iteration 30, where the arms are close to their seed, the
champion column overstates the width gap by about 1.5x; by 45-60 it is off by 170 Elo and has
the sign of the arm comparison backwards. **Reads at 15 and 30 are usable with that caveat;
reads at 45 and beyond are not.** Direct matches paired two contemporary checkpoints from the campaign.

*The width result, re-measured on a contemporary opponent.* Width 24 against width 6, both at
iteration 30, one match per replicate pair, independent seed bases:

| pair | width 24 − width 6 | 95% CI |
|---|---|---|
| arm A vs arm A | **+18.3** | [−3, +39] |
| arm B vs arm B | **+59.6** | [+38, +81] |
| mean | **+38.9** | |

Both positive; one interval excludes zero, the other marginally includes it. Against 085 the
same gap read +57.5. **So the width effect is real and the champion column overstated it by
roughly half.** The honest number for "train at width 24 instead of width 6" is **about +39
Elo at iteration 30**, on two replicate pairs, measured without an 085 descendant anywhere in
the comparison.

*What is NOT established.* That any arm is transitively stronger than 085. Beating the
champion can be exploitation, as arm B proves, and the arms have only been compared to each
other and to the 085 family. A promotion claim needs the pool: `pool_elo.py` fits
Bradley-Terry over a round-robin of many opponents, which is exactly the design that is robust
to single-opponent exploitation, and no arm checkpoint has been folded into it.
**Pre-registered (kept for the record):** `ws512w6f` within ±40 of 085 at 15 and 30 (where wp-ctl was −138 at 30)
→ the erosion was the lineage bug, the loop is alive, and the whole "loop is dead" program
dissolves; ≤ −100 → erosion is real even on the fixed engine; between → the bug explains part
of it and arm variance (±70) bounds the rest. An old launch record caused the first 4,096-simulation replicate to fail at startup.

## 4. What is left to try — ranked

> **Status 2026-09-07.** The search-conditions campaign below CLOSED: on the corrected instrument
> (book 200, batch 64, head to head vs both control replicates at iteration 30) width 24 = +4.4 / 0.0,
> playout cap = +15.3 / −2.0, 4096 sims at width 12 = −20.4 [−37, −4], Dirichlet never ran. Tier 1 A
> and C and Tier 0 are answered in the negative; every read taken 2026-09-06 was single-position
> (READ 14–15) and its CI is void. The current ranking of levers that do NOT distil search is
> `NET-LEVERS-RESEARCH.md`; where the two documents disagree, that one is current.

Ranking = (measured mechanism it addresses here) × (literature evidence at small budget) ÷ cost.
Each has a kill test. Nothing below should be launched loop-side before 3a reads out.

### Tier 0 — running

- ~~Q8 tree re-read~~ DONE (3a): erosion real (−138), aux heads closed (−29), gap +498.
- **Corrected 4096 width head-to-head** (3b). ~3 h. Replaces the shipping width table.
- **Training at the product's search conditions — LAUNCHED 2026-09-05 08:02Z.**
  Two arms from 085, 30 iterations, otherwise the exact wp-ctl recipe (1200 steps, lr 2e-5,
  dose 0.024, group augmentation, window 15, keep 18, engine ce7de073 = wp-ctl's):
  `ws4096` = **4096 sims / width 12** (`QZ_SELFPLAY_TIMEOUT=14400`: the 1-h default would have
  timed out every ~75-min self-play stage and proceeded on partial shards) and `ws512w24` =
  **512 sims / width 24** (the cheap cousin that separates sims from width). Effective knobs
  verified from the iteration-1 Job specs, not the launch line. Control = wp-ctl (−138 at 30).
  Pre-registered on the tree instrument (128/w6 paired, 512 pairs, hashed openings) at
  iterations 15 and 30: PASS = arm-030 within ±40 of 085 or above AND ≥ +60 over wp-ctl-030;
  PARTIAL = erodes but by less than −100; FAIL = ≤ −100 like the control.
- **Follow-up arms — LAUNCHED 2026-09-05 08:15Z.** Same seed,
  recipe and node; each is `ws512w24` plus ONE lever, so `ws512w24` is their control and wp-ctl
  the production baseline. Both env-only, both self-verifying from the record:
  `ws512w24p` = **playout-cap randomisation**, 25% of games at 4096 sims over a 512 base
  (`QZ_SIMS_HI=4096 QZ_SIMS_HI_FRACTION=0.25`; proof = `simsDeep` in the shard stats, the field
  that exposed the never-armed "deep" arms; `QZ_SELFPLAY_TIMEOUT=7200`). Mechanism under test:
  value-data starvation (KataGo 1.37×; STABILIZERS §2's ELF ratio cliff).
  `ws512w24d` = **Dirichlet root floor** ε 0.25 / α 0.15 (`QZ_DIRICHLET_EPS=0.25`; verified in
  puct.rs that noise enters `root_selection_priors` only — the completed-Q target reads the raw
  prior, so the target is not noised). Mechanism under test: exploration starvation (T6; the
  b2 arm ran 34 iterations in August and was never rated).
  The planned milestone reads at iterations 15 and 30 used tree search against 085 and against
  wp-ctl at the matching iteration.
  Measured per-iteration wall time (first 3–16 iterations): `ws4096` **57 min** (30 iterations
  ≈ 28 h), `ws512w24` 8.9, `ws512w24d` 9.0, `ws512w24p` **49 min** — the playout cap is per
  SHARD, so the stage waits on its deep shards and costs nearly the full-4096 rate rather than
  KataGo's ~1.75×; the hash selects 13 of 38 shards (34%) at fraction 0.25. Arming proof is
  mechanical (unit test on the shipping selector + `SIMS_HI=4096` in the worker env + identical
  staged worker): the `simsDeep` stamp is printed to shard stdout at shard end and the workers are
  reaped before it can be read, and the runlog records only `sims`. A per-shard `simsDeep`
  tally in the runlog is the small orchestrator change that would make this a record, not an
  inference. First tree-instrument read launched: `ws512w24` at iteration 15 (`runs/qhead/
  ws-reads/ws512w24-015/`).
  **READ 1 — `ws512w24` at iteration 15 (2026-09-05 ~11:00Z): FAIL.** Tree instrument, 128/w6,
  hashed openings: vs 085 **−169.7 [−194, −147]** (511 pairs, 35/209/266); vs wp-ctl-015
  **−64.8 [−85, −45]** (480 pairs, 60/271/148). Width 24 in self-play makes the loop erode
  FASTER than width 6 — the production control at 15 is ~65 Elo ahead of it. So the loop's
  problem is not a handicapped search width; a wider completed-Q target (24 candidates at ~21
  visits each instead of 6 at ~85) is a noisier target, and the loop absorbs the noise.
  "Structure, not volume" again, from the search side this time. `ws512w24` runs to 30 to
  complete the record (cheap).
  Consequence for the stacked follow-ups: both were on width 24. `ws512w24p` (playout cap on
  w24) was STOPPED at iteration 3 and re-based as **`ws512w6p`** — the same lever on the
  production width, so its control is wp-ctl (already measured at 15 and 30); launched
  10:37Z, seeded from 085, knobs verified in the iteration-1 Job (`MAX_CONSIDERED=6
  SIMS_HI=4096 SIMS_HI_FRACTION=0.25`). `ws512w24d` (Dirichlet on w24) is cheap and finishes
  within ~2 h; its read vs `ws512w24` still isolates the Dirichlet effect, and if positive it
  is re-run on width 6.
  Incident, recorded so it is not repeated: the first `ws512w6p` launch attempt piped the
  launcher through `grep` for its success lines; the launcher had refused (GPU still held by
  the terminating server) and printed nothing that matched, and the locally started loop then
  ran an UNSEEDED iteration-0 bootstrap. Caught within a minute from the loop's own first log
  line and killed before any training. Rule: never filter a launcher's output, and a loop is
  not launched until its log says `resumed run '<arm>' at iteration 1`.
  Decision tree for the NEXT follow-ups (pre-registered): if `ws512w24` ≥ +60 over wp-ctl at
  15 → width is live at production cost; queue the value-target mix (z + root q; needs the
  shard `rootValue` bump) on top of it. If the 4096 head-to-head moves the optimum off 12 with
  CI excluding 0 → relaunch `ws4096` at that width (it is cheap to restart early). If neither
  follow-up beats `ws512w24` at 30 → PFSP (Phase D) is the remaining erosion lever.
  **READ 2 — `ws512w24d` (Dirichlet ε 0.25 on width 24) at iteration 15: NULL.** vs 085
  −171.5 [−195, −149]; vs wp-ctl-015 −67.5 [−88, −47] — against −169.3 / −68.2 for the same
  arm without noise. Dirichlet effect ≈ **+0.8 Elo** through the common control. Root
  exploration noise does not touch the erosion at this dose; T6 (exploration starvation) is
  not the mechanism, or not one Dirichlet reaches. Runs to 30 for the record (cheap).
  **Outcome branch taken (READ 1):** width is NOT live at production cost — the opposite. So:
  (i) the value-target mix (z blended with root q) proceeds on its own merits, on width 6 —
  it needs the shard `rootValue` bump and a trainer change, i.e. a PR, not an env flip;
  (ii) PFSP moves up; (iii) `ws4096`'s iteration-15 read (~11 h out) now carries the whole
  "train at the product's search" question, since its width-12 target has 341 visits per
  candidate — the precise-target regime, not the noisy one that just failed.

### Tier 1 — cheap, and directly indicated by a measurement here

**A. Self-play at the measured root-width optimum, under completed-Q targets.**
Production generates every training target at 512 sims / width 6. Q10 measured that exact
configuration ~154 Elo below what the same compute buys at width 24. The one width-in-self-play
arm on record (12 → 32, −280) ran under visit-count targets, where a wider root strictly
flattens the target; under completed-Q targets width changes what gets a *real* Q instead of the
root-value completion (NEXT-RUN-PLAN "parked": "safe and likely mildly positive"). h1 (width 6
vs 12 at 512) read +25, 1.5 SE, unresolved. Never run at the optimum. *Cost:* env var.
*Kill:* arm ≤ control at 30 iterations on the tree instrument.
*Caveat:* the optimum itself is being re-measured (3b); use whatever the corrected sweep says.

**B. Value target = mix of z and the root search value.**
The plan's own diagnosis is that value is the binding constraint and "one terminal bit
supervises ~50 wall-phase plies" (WALL-PHASE-PLAN §1). Dense value *heads* made the value
function smoother and worse; a lower-variance value *target* is a different intervention — it
changes the label, not the function class. Three small-budget board-game results point the same
way: Willemsen et al. (Connect Four / Breakthrough at 100 sims: MC-z "learns significantly
slower ... final performance is worse" than root-value targets), Abrams' Connect Four (averaging
z and q, or annealing z → q, "significant improvements over either alone"), and Lc0's q_ratio.
KataGo's short-term value heads are the same idea as auxiliaries. Parked in NEXT-RUN-PLAN for a
shard-format bump (`rootValue`). *Cost:* store root q per record, one line in the loss;
start z-heavy and anneal. *Kill:* value |err| vs the A1 oracle does not improve, or Elo ≤ control.

**C. Playout-cap randomisation — implemented, never armed.**
`training/distributed/playout-cap.test.mjs` exists; Q-HEAD-PLAN §13 records that the arms which claimed it
never had it on. KataGo's ablation: 1.37× (the fixed-600 run "overfit for lack of data" — the
mechanism is value-data starvation, which is not Go-specific); with Gumbel the fast searches are
still policy-improving (Danihelka: learns at 2 sims), which PUCT at 16 sims is not. This is the
cheap form of "more games per iteration" that the ELF ratio cliff (STABILIZERS §2) asks for.
*Cost:* env vars. *Kill:* value loss / oracle |err| unchanged at matched wall-clock.

**D. Rate the two arms that already exist.**
b2 (Dirichlet root floor ε = 0.25, 34 iterations) and b3 (classic full-width PUCT root, 512
sims, 30 iterations) ran in the b-round and have **zero pool matches**. Root exploration is the
lever STABILIZERS ranked #4 for erosion and T6 (exploration starvation) never got its instrument.
*Cost:* CPU pairs only, on the tree instrument. *Kill:* n/a — it is a read.

**E. Deployment-only, no training:**
1. *Mirror-averaged root evaluation.* The net is not equivariant (symmetry-KL 0.19 after
   augmentation, `train.py:87-90`); averaging the mirrored pair is variance reduction the
   evaluation cache already pays for once. AGZ sampled a random symmetry per leaf; KataGo
   offers root averaging. *Cost:* ~30 lines in the pump; halves root throughput. *Kill:* paired
   A/B ≤ 0.
2. *LCB (lower-confidence-bound) root move selection.* "+100 Elo or more at similar numbers of
   visits" in match play (KataGo/Leela); consistently *worse* as a self-play generator, so
   eval/site only. *Cost:* a few lines at the root. *Kill:* paired A/B ≤ 0.
3. *Visit-scaled cPUCT.* AZ's c_base/c_init schedule; KataGo's dynamic variance-scaled cPUCT is
   +50..+75 but needs an uncertainty head. The constant 1.25/1.4 here was never swept on a real
   tree at 4096. *Cost:* one parameter sweep. *Kill:* flat curve.

### Tier 2 — moderate cost, literature-backed, untried here

**F. Opponent-next-move auxiliary POLICY head.** KataGo's generic 1.30× (opponent-move
prediction, no Go content). Distinct from the value-side heads that hurt: it densifies the
*policy* signal, which the campaign's own instruments say is the healthy head (raw policy correct
at 466/466 solved decision points). *Cost:* one head, target = next record's action. *Kill:*
Track C's gate battery on the tree instrument.

**G. Start-state archive / search control (the plan's own D2).** Go-Exploit: 63–65% head-to-head
over AlphaZero at 100–400 sims with 10-block nets; RGSC (2026): +77 Elo average over AZ and
Go-Exploit on 9×9 Go / 10×10 Othello / 11×11 Hex. Mechanism: shorter trajectories from archived
mid-game states = more independent value targets in exactly the under-sampled phase (after
T_MOVES = 24 play is argmax, Dirichlet off — NEXT-LEVERS §3f). A3's gap map already says where.
*Cost:* archive + sampler in the self-play driver. *Kill:* ≤ control at 30 iterations.

**H. Opponent pool / PFSP.** Never run (Phase D since 2026-08-08). The AlphaStar evidence is
anti-forgetting (min win-rate vs past 46% for pure self-play vs 71% with PFSP); the Tablut
reproduction got +135 from 25% past-checkpoint games in a forgetting-limited run. Run it only if
3a confirms erosion; then it is the direct remedy. `ab-match` already plays two nets per game;
self-play needs per-side model routing. *Kill:* erosion arm still ≤ −40 with the pool on.

**I. Q-head — learned Q(s,a) consumed by search.** The plan's #1 after Track C. Its four
supporting instruments were all depth-1 (Q-HEAD-PLAN §15), and Q1 (the oracle-Q ceiling probe:
does *perfect* per-move valuation help where truth exists?) was never run. Run Q1 first; it is
CPU-only and bounds the payoff. *Cost:* Rust Q emission + a 209-way head. *Kill:* Q1 ceiling ≈ 0.

**J. Path-consistency loss (PCZero).** Forces values along a search path to agree; 13×13 Hex vs
MoHex 84 → 94% at 900k games, aimed explicitly at limited self-play. Structure, not volume — the
only *loss-side* idea on this list that matches the 8-for-8 law. *Cost:* a day. *Kill:* value
|err| vs oracle unchanged.

### Tier 3 — strategic

- **P4, size-invariant net trained where truth exists** (Polygames-style; solved 5×5 / 7×4
  boards). The only route to an absolute gap-to-optimal for the wall phase, where no 9×9 oracle
  can exist (PSPACE). Highest epistemic value; architecture change.
- **A bigger net, trained properly.** The capacity test was cold, 1 epoch, uninformative. Jones'
  scaling law (Hex): ~500 Elo per 10× compute, and 10× train compute removes ~15× test compute —
  relevant to a 512-train / 4096-deploy split. KataGo's nested bottleneck blocks give ~b60
  strength at ~b40 cost. *Kill:* matched-compute A/B on the tree instrument.
- **ResTNet-style residual+attention hybrid** (+6–8 pp over ResNet on 9×9 Go / Hex; pure
  transformers *lose* to CNNs at ~10M params).

## 5. What not to spend on (closed with evidence)

- Deeper self-play search in the loop (three arms; play-time depth does not transfer to targets).
- Training harder toward the current target (absorption −115).
- Dense value-side auxiliary heads — *pending 3a*; if the tree re-read confirms −32, closed.
- Exact endgame solver inside the neural search (0.0 Elo; Lc0's certainty propagation is +10).
- Tree reuse; virtual loss > 0 (bit-identity is worth more than the batch it costs).
- More iterations of the same recipe; capacity without a proper training budget; opening books.
- Transformers at this parameter count.

## 6. Recommended sequence

1. Read Q8 (3a) and the corrected width sweep (3b). Re-label §2 accordingly.
2. Rate b2/b3 (D) on the tree instrument — free information about root exploration.
3. If erosion is real: H (pool) and C (playout cap) as the two erosion levers, one arm each, on
   the tree instrument, judged on leading indicators (value loss, target entropy) then Elo.
   If erosion is an artefact: A (self-play width) immediately — the loop is alive and it has
   been training on a handicapped search.
4. B (value-target mix) regardless — it attacks the diagnosed binding constraint at trivial cost.
5. E (deployment-only) on the site in parallel; none touches training.
6. F/G/J after the loop-side reads; I only if Q1 shows a ceiling worth paying for.

Every arm on the tree instrument, with hashed openings, paired seat-swapped, pre-registered.

## 7. Sources

Local: APPROACH.md, NEXT-RUN-PLAN.md, STABILIZERS.md, MORNING-REPORT.md, AUGMENTED-LOOP-PLAN.md,
RECORD.md, NEXT-LEVERS-RESEARCH.md, WALL-PHASE-PLAN.md, Q-HEAD-PLAN.md, FOOTPRINT.md.

- Wu, "Accelerating Self-Play Learning in Go" (KataGo), arXiv:1902.10565; KataGoMethods.md
- Danihelka et al., "Policy improvement by planning with Gumbel", ICLR 2022; mctx defaults
- Schrittwieser et al., "Online and Offline RL with MuZero" (Reanalyse), arXiv:2104.06294; ReZero arXiv:2404.16364
- Willemsen, Spronck, Plaat, "Value targets in off-policy AlphaZero", ALA 2020 / NCA 2021
- Abrams, "Lessons from AlphaZero part 4: improving the training target" (Connect Four)
- Vinyals et al., AlphaStar league training, Nature 2019
- Wu et al., MiniZero / progressive simulation, arXiv:2310.11305
- Go-Exploit, arXiv:2302.12359; RGSC (regret-prioritised start states), arXiv:2602.20809
- PCZero, "Efficient learning for AlphaZero via path consistency", ICML 2022
- ResTNet, arXiv:2410.05347; AlphaViT, arXiv:2408.13871
- Jones, "Scaling scaling laws with board games", arXiv:2104.03113
- Winands, Björnsson, Saito, "Monte-Carlo Tree Search Solver", CG 2008; Lc0 certainty propagation PR #700
- Tablut AZ reproduction, arXiv:2604.05476
- Cazenave et al., Polygames, arXiv:2001.09832
