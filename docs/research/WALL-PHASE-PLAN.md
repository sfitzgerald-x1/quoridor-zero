# WALL-PHASE-PLAN v2 — attacking the last ~370 Elo, with matched controls

2026-08-29. Successor to AUGMENTED-LOOP-PLAN.md and P0-ORACLE-PLAN.md (both committed
alongside this doc). v2 = v1 amended per independent adversarial review (11 findings:
3 blocking, 3 major, 5 minor — all applied; review verdict: sound after fixes).

## 1. Diagnosis (measured, not assumed)

The binding constraint is the VALUE function:
- P0 mechanism: 051's endgame blunders were SEARCH blunders on correct-policy plies —
  a wrong-signed value steers sequential halving (MAX_CONSIDERED=6) off winning moves.
  085 showed the mirror (raw error, search-corrected). Value quality decides whether
  search helps or hurts.
- Value heads are wrong-signed on 2.9% (085) / 5.1% (051) of exactly-decided positions
  even where play is perfect. In the wall phase, one terminal bit supervises ~50 plies.
- Deeper search nulled twice; augmentation's +369 was a value-generalisation event.

## 2. Experimental controls

Paired arms shared hardware, engine and seeds. Match CPU thread counts to the actual allocation. Oversubscription slowed these workers by about 10×.

### 2b. Engineering rules (paid for four times this campaign)

- Record each option’s effective value in the first iteration. Treat an absent or
  empty optional setting as its documented default. Check that disabling an
  intervention reproduces the control byte for byte.
- Verify hashes for the trainer inputs and the actual engine binary before a run.
- Pin each evaluator’s model version on every request. Abort a match on a
  version mismatch (HTTP 409).
- Validate the measurement before training an experimental arm.

## 3. Workstream dependencies

A2 builds the transition corpus and census. A3 maps the strength gap, and B1–B3
implement and test the auxiliary targets. The census determines the scope of
the stock oracle (A1). The paired experiment (C) needs A2 and B1–B3. Its result
determines whether to pursue an action-value head, mined starts or a PUCT-V test.

## 4. Task specifications

**A2 — frozen transition corpus + TD profile + domain census.** Generate the P0-style
workload once (both nets, versions pinned), logging EVERY ply:
netValue, per-ply stock, walls-remaining. Outputs: (i) a FIXED frozen (s_t, s_{t+1})
corpus — every net is later evaluated on the SAME transitions so generator policy
quality is common-mode and TD differences isolate value smoothness (raw
|v(s_t)+v(s_{t+1})| conflates value error with move suboptimality — a weaker net
inflates it twice, so the raw form is NOT arm-comparable); (ii) TD-by-ply/stock
profile; (iii) the stock-stratum census that sizes A1's domain. INSTRUMENT VALIDATION:
correlate per-position |v − v*| against oracle truth on P0-solved plies — NOT the
085>051 ordering (any strength-correlated metric passes that; it is circular).
Until validated, TD is a DIAGNOSTIC, not a gate.
The estimate for 400 games was based on P0. Halving the game count was the lower-cost option.

**A3 — gap map.** Fresh mixed games (shard dirs beyond QZ_KEEP_ITERS=8 are pruned, and
surviving shards sample 085's visitation only — pre-registered bias caveat). Measure =
RAW policy/value forwards divergence of both nets on shared positions, by ply and
walls-remaining (search-chosen divergence is ~100x the compute; run it only as a
follow-up probe on the top-divergence cells). Output: the coordinates of the 370 Elo.

**A1 — stock≤1 oracle (rescoped).** Scope = TOTAL stock ≤ 1: strata (0,1)/(1,0) only.
(1,1) is out of v2 scope: each (1,1) config needs placements² stock-0 child tables —
CPU-hours per config — and is deferred until A2's census proves the stratum matters.
Algorithm (stated plainly, not "one lookup"): pawn edges stay INSIDE the stratum, so
this is a full stratified retrograde over the ~13k-node stratum graph whose placement
edges are pre-labeled exits into ~40-70 already-solved stock-0 child tables (one per
legal placement), with distance propagated across the boundary and the symmetric
horizonValue seam preserved. Touches stateFor (stock hardcode), validateState
conservation, buildTable's non-pawn throw. Same gold-rollout + engine-generated test
pattern as P0. PRE-REGISTERED READING: this oracle reaches ~2 plies into the wall
phase; a null (no blunders there) does NOT clear the wall phase — it only pushes the
gap's lower bound deeper.

**B1 — aux targets at the source.** Per record: final distance-MARGIN, final WALL-MAP
(128 slots = 2x8x8, matches the policy tail), plies-to-end.

MECHANISM — SETTLED BY MEASUREMENT 2026-08-30, and the v1 note here was WRONG. The wasm
boundary does NOT expose "only takeRecords/outcomes/pliesPlayed": it also publishes a
per-record meta block, `recordMetaPtr()`/`recordMetaLen()`, 4 int32 per record --
(gameIndex, ply, turnIsB, actionCode) -- which batched-selfplay.mjs simply never reads.
Layout asserted on the STAGED production engine: recordFloats 1232, metaFields 4,
stateFields 3, recordVersion 2. So segmentation is READ, not inferred, and the planned
wasm-boundary fallback is not needed.

Measured, 30 games / 1673 records: records are game-contiguous in game order and
ply-ordered within a game; full JS replay is BIT-EXACT (every record's 810-float block
equals encodeState of the replayed state, 0 mismatches), so the terminal position is
available in JS. Targets: plies-to-end = pliesPlayed[g] - ply; wall-map = replay to
terminal, encodeAction(wall) - 81 per wall; margin = planes 8 and 9 already carry
wall-aware per-cell distance, read at the two pawn cells (equal to an engine BFS on
400/400 states, worst deviation 4.8e-7).

THE GUARD THAT MATTERS, and it is not the obvious one. The `.repwin` row-count
cross-check would NOT have caught the failure mode: a constant-offset segmentation rule
(k=3) reproduces the record count EXACTLY while misassigning 60 records -- rows wearing a
neighbouring game's targets, and the totals still add up. The sidecar writer must
therefore cross-check PER RECORD against the meta gameIndex, and on v2 also against the
in-record ply column (a second independent statement of the same fact). Row-count
agreement is necessary and nowhere near sufficient.

Also settled: the final action code is load-bearing and must come from meta field 3 --
non-final actions are recoverable from the next record, but the final action has no
successor, and filtering by (outcome, pliesPlayed) alone left 1 game in 60 ambiguous
between two legal finals with DIFFERENT margins. Wall OWNERSHIP is not in the planes or
in the engine position at all; only per-player spent counts recover, so the wall-map
target is ownership-free.

TARGET SEMANTICS: ply-cap-truncated games are written as `ongoing` -- aux loss weight 0
for ALL records of such games. `z` is 0 for both draws and ongoing, so outcomes() is what
separates them and must be consulted; z alone cannot. Repetition draws: margin = actual
final margin, plies-to-end = actual, wall-map = final config.

**B2 — heads + losses.** Three small heads on the trunk behind QZ_AUX_TARGETS
(per-head weights; off = bit-identical). Pre-registered defaults: margin = Huber on
normalized margin, weight 0.1; wall-map = mean BCE over 128, weight 0.1; plies-to-end
= normalized regression, weight 0.02. FEASIBILITY ITEMS (all with tests, all found in
review): (i) filtered partial state-dict load — champion checkpoint has no aux params
and model.load_state_dict is deliberately strict; loader must accept champion-shaped
(iter 1) and aux-shaped (iter 2+) checkpoints, fresh Adam moments ONLY for new params;
(ii) zero-init final aux layers (converged trunk + fresh heads = large initial
gradients the dose gate never calibrated for) + policy-loss non-regression check over
iterations 1-3; (iii) forward()/ONNX contract unchanged — export test proving an
aux-on checkpoint still exports the 2-output policy+value graph (server contract is
exactly P+1 floats and inference-server.py imports train.py IN-PROCESS — aux code must
be flag-gated and import-clean or it takes down serving on restart).

**B3 — verification.** Unit + mutation (targets mis-shifted one ply; sidecar
missing/miscounted; off-is-off byte check; partial-load test; export test); effective configuration checked during training and self-play; `auxTargets` stamped in runlog and verified
from the iteration-1 record.

**C — the A/B.** Two arms from the champion seed, 30 iterations, same seeds: aux vs
control. Estimated duration: ~7h. GATES (pre-registered, decidable):
  - PRIMARY: direct aux-vs-control PAIRED match — seat-swapped, shared seeds, 128
    sims, >=1000 games per read, read at milestones 15 and 30. PASS = arm delta with
    95% CI excluding 0 and point estimate >= +25 Elo at milestone 30. Anchor edges
    (051, 000) are sanity-only — NOT the primary read (both arms sit ~370 above the
    anchors where per-edge variance balloons; arm-vs-champion reads ~50% by seat
    compression; the paired design is the only read with power here).
  - Oracle regression: NOT SIGNIFICANTLY WORSE than champion — Fisher exact vs 0/304,
    i.e. <=1 blunder per ~300 decision points (0 is a point estimate, not a floor).
  - Mechanism (only if A2's instrument validated against oracle truth): fixed-corpus
    TD median reduction >=5% on the aux arm. Otherwise TD is reported as diagnostic
    and the Elo + oracle gates decide alone.
  - Hygiene: all rows via QZ_RR_OUT to runs/pool/wallphase-ab.jsonl (arm rows at 128
    sims would otherwise pass the depth guard into the main results file); arm
    checkpoints NEVER registered under runs/pool/weights/ (members() would round-robin
    them forever); sidecars verified from iteration-1 records.

**D3 — PUCT-V** (whenever idle): variance-aware selection in the JS search harness
only; 085-vs-085 paired A/B at fixed sims, CPU pair. No training change.

## 5. Conditions for promotion

Keep the auxiliary targets in a sidecar and verify the engine digest if the
interface changes. Evaluate the trained checkpoint against the gates in §4
before promotion.

## 6. Sources & evidence chain

KataGo arXiv:1902.10565 (aux-target ablations; start-state sampling) · AZAL
arXiv:2607.08984 · Three-Head NN (Hex, action-value head) OpenReview BJxvH1BtDS ·
Regret-guided search control arXiv:2602.20809 · PUCT-V arXiv:2512.21648 ·
plies-remaining aux arXiv:2504.14636. In-repo: P0-ORACLE-PLAN.md,
NEXT-LEVERS-RESEARCH.md (committed with this doc — v1 cited them dangling),
AUGMENTED-LOOP-PLAN.md §6 (the readout-standard precedent). On the shared volume:
runs/p0-oracle/REPORT.json, FOOTPRINT 2026-08-29 entry.

## 7. Status log

**2026-08-30 — A2 instruments landed (PR #59) and the TD metric was validated against
truth, not against itself.** The oracle is used AS the value function in the test and the
identity is required to hold exactly: 0 across an optimal transition, 2 across a thrown
win. That caught a live bug -- the side to move is `state.position.turn`, and the first
draft read `state.turn`, which is undefined, so every terminal outcome came back -1 while
the summary stayed entirely plausible.

**2026-08-30 — CENSUS: A1 IS GO, and the wall phase is confirmed as the whole problem.**
204 champion games (11,047 plies) and 102 051-games (6,520 plies), all decisive, none
ply-capped:

| stratum | 085 | 051 |
|---|---|---|
| total stock 0 (P0's reach) | 9.94% of plies, 92/204 games | 12.56%, 61/102 |
| total stock 1 (A1 adds) | 8.95%, 141/204 games reach <=1 | 10.71%, 85/102 |
| wall phase (beyond both) | **81.1%** | 76.7% |

A1 roughly doubles the oracle's reach (9.9% -> 18.9% of plies; games touched 45% -> 69%),
so the extension is worth building -- and it remains true that four plies in five are
beyond ANY exact instrument we can build, which is what the pre-registered reading in
section 4 already said. The champion also finishes faster (54.2 plies/game vs 63.9),
which is itself a small piece of evidence about where its advantage is spent.

First TD read (smoke, 2 games) shows the shape the P0 verdict predicts: median TD ~0 at
0-3 walls remaining, rising through the wall phase to 0.2-0.53 at 12-20 walls. The full
2x2 read (each net on each corpus) is running.

**2026-08-30 — A2 COMPLETE. The TD instrument passed its exam, so it is promoted from
diagnostic to gate.** 10 minutes elapsed. Four reads, each net on each
frozen corpus (identical transitions within a column):

| read | TD median | wall-phase median | oracle: pearson(TD, \|v-v*\|) | wrong-sign |
|---|---|---|---|---|
| net085 on corpus-085 | **0.057** | **0.065** | **0.841** | 21/1006 = 2.1% |
| net051 on corpus-085 | 0.116 | 0.090 | 0.720 | 41/1006 = 4.1% |
| net085 on corpus-051 | **0.043** | **0.065** | 0.582 | 55/758 = 7.3% |
| net051 on corpus-051 | 0.133 | 0.210 | 0.570 | 101/758 = 13.3% |

Three things follow.

1. THE INSTRUMENT IS VALID, and validated the non-circular way. Against oracle ground
   truth, TD correlates with true value error at r = 0.57-0.84, and the separation at the
   median is total: TD on wrong-signed positions is 0.45-1.37, on right-signed positions
   it is 0.000 in all four reads. "The stronger net scores better" was never going to show
   this; solving the positions did.

2. THE GAP IS A PROPERTY OF THE NET, not of the distribution. On identical transitions the
   champion's median TD is 2-3x lower, and it holds in BOTH directions -- on 051's own
   games as well as its own. That is what the frozen corpus was built to establish, and it
   is the first direct measurement of the 370 Elo as a value-quality difference.
   Independently, the wrong-sign rates replicate P0 (2.1%/4.1% here, 2.9%/5.1% there) on a
   fresh sample.

3. A CAVEAT THAT MUST RIDE WITH THE GATE. TD is minimised by a value head that says
   nothing: a constant-zero value function scores 0.000 everywhere and is useless. In the
   opening, where both nets are near zero, 051 actually posts the LOWER TD (0.133 vs
   0.181) -- that is informativeness, not accuracy, and it would be a misreading to call
   it better there. So the Track C mechanism gate uses WALL-PHASE TD, never the aggregate,
   and it is never the only gate: flattening the value head would improve TD while
   destroying oracle sign agreement, which the oracle regression catches. Elo remains
   primary.

Artefacts: runs/a2/{corpus,census,td}-*.jsonl and REPORT.json.

**2026-08-30 — A3 COMPLETE. The 370 Elo has coordinates: it is spent on the FIRST few
wall placements.** Both nets asked the same 17,567 frozen positions; disagreement bucketed
by walls remaining. The two corpora agree, so this is a property of the pair, not of who
generated the games.

| walls remaining | argmax disagreement | policy JSD (median) | value gap (median) |
|---|---|---|---|
| 20 (no wall placed yet) | 24-28% | 0.082-0.116 | 0.056-0.063 |
| 19-16 (first walls) | **31-92%** | **0.098-0.178** | **0.12-0.24** |
| 15-8 (mid wall phase) | 19-54% | 0.036-0.098 | 0.03-0.43 |
| 3-0 (endgame) | 4-8.8% | 0.0002-0.015 | 0.0000-0.06 |

Policy divergence falls by a factor of ~500 from the opening to the walls-exhausted
endgame (JSD 0.116 -> 0.0002), and the value gap collapses to zero over the same span.
The two nets converge to the same play exactly where P0 proved both are at ceiling --
which is the strongest available cross-check that these instruments are measuring the
thing they claim to measure, since P0 and A3 share no code path.

Read argmax disagreement with care: opening positions have many near-equivalent moves, so
argmax flips cheaply there. JSD is the robust statistic and it peaks in the same place, so
the conclusion does not rest on the fragile metric.

CONSEQUENCE FOR THE LEVERS. The target is now specific: early wall-placement decisions,
roughly the plies with 14-20 walls in hand. That is where the aux heads must pay --
the WALL-MAP target speaks directly to it (where do walls end up), and the MARGIN target
supervises the race those placements are shaping. It also sharpens D2 (search control):
mined starts should be drawn from this band, not from the whole game.

**2026-08-30 — margin normalisation calibrated from data, not chosen by eye.** Terminal
distance-margin over all 306 corpus games: |margin| min 1, p50 5, p90 22, p99 31, max 36,
mean 8.3. A scale of 8 -- the value that looked natural for a 9x9 board -- would have
saturated the top decile of every game into a constant target. B2 therefore uses
tanh(margin / 16). The same pass independently confirms the sign convention: the winner
has the shorter remaining path in 306 of 306 games.

**2026-08-30 — TRACK B COMPLETE and verified end to end on the cluster, not just locally.**
A real shard generated on the production v2 engine with the knob on, then read by the
trainer:

- runlog stamps `"auxTargets":true,"auxGames":6,"auxAudited":6` -- read from the RECORD,
  which is the only place this campaign accepts an answer from;
- sidecar is exactly 296 bytes for 6 games (32-byte header + 6 x 44), beside a 1.79 MB
  shard;
- the trainer's cross-check PASSED against the real v2 in-record ply column. This closes
  the residual B1 flagged: locally the engine is v1, so that check had only ever run
  vacuously;
- margin and z agree in sign on 363 of 363 weighted rows -- the convention verified on
  production data rather than on a fixture;
- twelve training steps on that shard: all three auxiliary losses fall, and the wall-map
  loss starts at 0.6931 = ln 2, which is exactly a zero-init head predicting 0.5 on every
  slot.

TWO WIRING BUGS were caught by guards on the way, both of the campaign's signature class:

1. The run supplied AUX_TARGETS while the worker reads the prefixed spelling. Every
   shard would have been written with no sidecar while every log upstream said aux was on.
   A regression check required each declared setting to appear under its exact name in a worker.
   The mismatched name failed that check.
2. The COMMENT explaining bug 1 spelled out another knob by name, and historical experiment launcher
   decides "does the loop read this knob?" by grepping the orchestrator -- so the comment
   turned the passthrough guard green on a name it exists to refuse. Reworded to describe
   rather than name.

Track C is ready to launch: code, data path, plumbing and gates are all in place.

**2026-08-30 — A1 SHIPPED, and TRACK C IS RUNNING.**

A1 (training/distributed/p1-stock1-solver.mjs) extends the exact oracle from "both stocks empty" to
total stock <= 1 by stratified retrograde: pawn edges stay in-stratum, placements are
exits pre-labelled from P0-solved child tables with distance propagated as child+1, and
the symmetric ply-cap horizon is applied once at the queried ply. ~25s per stratum, one
stratum per game, ~1 CPU-hour at census scale -- inside budget. P0's answers are
unchanged, proved by diff against HEAD over 2001 probes on 667 states and 30 wall
configurations. Two real distance bugs were found by gold rollouts and a whole-table
Bellman audit, four of five mutants watched failing, the fifth reported as inert rather
than vacuously killed.

Track C: wp-aux vs wp-ctl, both seeded from the champion (pool-085), both on
one machine, 30 iterations, sims 512, steps 1200, lr 2e-5, augment=group. The ONLY
difference is QZ_AUX_TARGETS=1. Verified from the RECORD at iteration 1, not the launch
line: the aux server logs "auxiliary heads start fresh (zero-init)", "6 parameter(s)
start without Adam moments", and "QZTRAIN_AUX=1 1280 games, 68671 of 68671 records
weighted"; the control logs none of it, and writes no sidecars.

SEVEN BUGS between "launch" and "running", every one of them found by a guard, a probe or
a record rather than by reading the code. Listed because the pattern is the lesson:

1. `-- QZ_AUX_TARGETS=1 $COMMON` from zsh arrived as ONE assignment -- zsh does not split
   unquoted expansions -- so MAX_CONSIDERED swallowed six knobs and the engine rejected
   the search options two layers away. The launcher now refuses a value carrying whitespace
   AND '='.
2. The net was built with `aux=(aux_weights is not None)` forty lines before aux_weights
   was parsed. UnboundLocalError on every /train, in BOTH arms, nine minutes in.
3. The serving copy is built without heads and was handed the full training state dict:
   unexpected-key refusal AFTER training succeeded.
4. The server's own warm start was still strict, so an aux arm could not seed from the
   champion.
5. Adam's state covers six fewer tensors than an aux net has -- the mismatch that hides
   behind a successful model load.
6. The reply sanitiser flattened the aux-loss sub-dict to null: losses computed, applied,
   and erased from the only record anyone reads.
7. knobEnum treated only `undefined` as unset, so the CONTROL arm -- which correctly does
   not set the knob and received an empty string -- stopped at shard 0
   while the treatment arm ran. The worst asymmetry available to an experiment.

Bugs 2-6 were found by ONE probe: a real /train against a live arm server with the knob
on, two steps, instead of waiting for an iteration to fail. That probe is the cheap habit
worth keeping.

**2026-08-30 (later) — Track C restarted clean after a workstation crash, and three more
bugs of the same family.**

Memory pressure interrupted wp-aux at 03:27, mid-iteration. The control
continued to iteration 7, leaving the paired arms at different training lengths.

1. **Recovery lost the trainer tools.** Recovered workers needed the same tools to record effective settings.
2. **Relaunching an arm silently restarts it.** Seeding rewrites state.env to iteration 1
   while leaving the weights and runlog in place, so the loop re-runs iterations 1..N on
   top of the old ones and one runlog holds two lineages. wp-ctl reported "resumed at
   iteration 1" with weights/iter-007 beside it; the data survived only because the launch
   was stopped inside a minute. The launcher now refuses to seed over a progressed run, and
   `--fresh` moves the old one aside rather than deleting it.
3. **trainAux broke the aux arm only.** The weights were emitted as JSON into a YAML flow
   mapping, whose quotes terminate the scalar. The aux arm finished self-play AND training
   for iteration 1, then failed while serializing its final metrics. The control succeeded because
   its value is empty. Now quote-free key=value, with the scrape lifted verbatim by its
   test and watched to fail against the JSON form.

Both arms were then restarted FRESH rather than resumed, so they are equal-length and
single-lineage; the partial runs are kept as `.superseded-*`. Now verified from the
RECORD, which is the whole point of the trainAux field:

| | wp-aux | wp-ctl |
|---|---|---|
| trainAux | `{"margin":0.1,"plies":0.02,"wall_map":0.1}` | (absent) |
| trainAugment | group | group |
| iteration 1 | ok, 1280 games, 502s | ok, 1280 games, 541s |

The aux heads cost nothing measurable in wall-clock, and the two arms differ in the record
by exactly one field.

## 8. A1 VERDICT (2026-08-30) — the ceiling is one ply thick, and search is what breaks

96 games per net, total stock <= 1, every position solved exactly (unsolved 0):

| | 085 (champion) | 051 |
|---|---|---|
| decision points | 264 | 248 |
| blunders (search) | 4 = **1.52%** | 4 = **1.61%** |
| blunders (raw policy) | **0** | 1 |
| category | 4/4 win->loss | 4/4 win->loss |
| value \|err\| | **0.104** | 0.211 |
| value sign agreement | **96.9%** | 90.0% |
| repetition-tainted rows | 0 | 15 |

Three findings, and the first two were not predicted.

1. **"The endgame is at ceiling" holds only at stock 0.** P0 measured the champion at 0
   blunders over 304 exactly-solved decision points. ONE PLY OF WALL WIDTH earlier, the
   same net blunders at 1.52%. The ceiling is not a region, it is a boundary.

2. **At stock <= 1 the two nets are indistinguishable on MOVES.** 1.52% vs 1.61%, on 264
   and 248 decision points -- Wilson intervals of roughly [0.6, 3.8]% and [0.6, 4.1]%,
   almost entirely overlapping. Whatever the ~370 Elo buys, it is not better decisions
   here. But they are NOT indistinguishable on VALUE: the champion's error is half
   (0.104 vs 0.211) and its sign agreement is 96.9% against 90.0%. The champion's
   advantage at this depth is entirely in what it BELIEVES, not yet in what it PLAYS.

3. **Every one of the champion's blunders is a SEARCH blunder.** Its raw policy was
   correct in 4 of 4 cases and search converted each into a loss -- the P0 mechanism
   (a wrong-signed value steering sequential halving off a winning move) reproduced with
   the champion itself as the victim, at a depth where P0 saw it only in 051.

CONSEQUENCE. This sharpens the plan rather than redirecting it. The value function is
still the binding constraint -- more clearly than before, since value is the ONLY axis
separating the nets here. But it adds a claim the plan did not make: better value has not
yet converted into better play at stock <= 1, and the conversion step is search. That is
an argument for the Q-head (D1) alongside the value-side heads, and it makes the Track C
oracle-regression gate more informative than expected -- it should now be read at stock
<= 1, where there is room to move, and not only at stock 0, where the champion has
nowhere to go but down.

Artefacts: runs/a1-stock1/REPORT.json and decisions-*.jsonl.

## 9. The Track C readout apparatus (built 2026-08-30, ahead of milestone 15)

`training/distributed/ab-match.mjs` is the primary gate's instrument, and it had to be built: neither
existing tool can answer "is arm A better than arm B". pool-roundrobin ranks ONE pool by
Bradley-Terry; the milestone evaluator plays fixed reference opponents, with `selfprev`
resolving inside a single run. Anchoring the arms against 051 or 000 would put the
comparison where both score ~0.9 and per-edge variance balloons; anchoring against their
shared seed puts it at ~50% by construction.

Two design points, both of which change the answer:

- **Seat-swapped pairs.** Every pair plays the same seed twice with the seats exchanged,
  so the first-move advantage -- 0.581 in this game, larger than any effect being hunted
  -- cancels inside the pair instead of being averaged over.
- **The interval is over PAIRS, not games.** The two games of a pair share an opening and
  are not independent. Scoring per-game divides by about twice the effective sample size
  and narrows the interval by roughly sqrt(2), manufacturing significance at exactly the
  margins this experiment exists to resolve. The test pins it: on identical evidence a
  per-game standard error comes out smaller than the honest per-pair one.

VALIDATED against a known quantity before it is trusted on an unknown one: 085 vs 051 at
128 sims returned 13-3 over 8 pairs, +255 Elo with a 95% interval of [+95, +607], flagged
significant. The pool's ~370 Elo for that pair sits inside the interval, and the width is
what 8 pairs licenses.

Gate wiring for milestone 15 and 30, per section 4-C: >=500 pairs (1000 games) at 128
sims, PASS on the interval excluding an even split AND a point estimate >= +25 Elo; the
oracle regression read at **stock <= 1** rather than stock 0 (section 8 -- the champion has
room to move there and none at stock 0); and the fixed-corpus TD profile as the mechanism
check.

## 10. Blunder anatomy (2026-08-30) — a correction to the mechanism claim

Section 1 and the P0 verdict both assert the mechanism as "a wrong-signed value steers
sequential halving off a winning move". Read against the eight A1 blunders themselves,
that is right for 051 and mostly WRONG for the champion.

| | 085 | 051 |
|---|---|---|
| wrong-signed value, all scored plies | 32/1045 = 3.1% | 126/1257 = 10.0% |
| blunders with a wrong-signed value | **1 of 4** | 3 of 4 |
| winning options at each blunder | 1/2, 1/48, 1/3, 1/60 | 1/64, 1/2, 1/3, 1/59 |
| winning-option fraction, median decision | 0.500 | 0.333 |

**All eight blunders, both nets, happen at positions with EXACTLY ONE winning move**, while
the median decision point has a third to a half of its options winning. That is a far
tighter common factor than value sign, which was correct in three of the champion's four.
Wrong-signed value is neither necessary (3 of 4 champion blunders had the sign right) nor
sufficient (32 wrong-signed plies produced 4 blunders).

The better description: **blunders happen where the win is unique**, and the champion's
value is right about WHO is winning while its search fails to locate the single move that
keeps it so.

AND THE PART THAT SHOULD BE ARGUED WITH. At stock <= 1 the champion's RAW POLICY blundered
0 times over 264 decision points and its SEARCH blundered 4 times. Search corrected
nothing and cost four wins -- in this domain it is a net negative against its own prior.
That is the campaign's standing red flag ("search losing to its own prior") appearing in
the champion, at a depth P0 could not see.

Read this narrowly. n = 4, one domain, 264 decision points; it says nothing about search
overall, which was measured at +10 points against FoulPlay over the raw net. What it does
say is that the lever should improve MOVE DISCRIMINATION IN NARROW POSITIONS, which is the
Q-head (D1) far more directly than the value-side heads Track C is testing -- per-move
values are exactly the signal a root that must find 1 winning move in 60 is missing. It
also gives D3 (variance-aware PUCT) a concrete target rather than a literature citation.

Track C is unaffected and continues: its heads densify the value signal, which is still
the axis that separates these nets. But if C comes back null, this section says where to
go next, and it says it from measurement rather than from the plan's priors.

## 11. Root width is not the problem (2026-08-30) — and how the first answer was wrong

Section 10 found every blunder sits where exactly ONE move wins. The obvious suspect is
root coverage: Gumbel sequential halving considers MAX_CONSIDERED actions, and 1-in-60
looks like a sampling problem.

**First attempt, and it was confounded.** Fresh games at widths 6 / 16 / 32 gave 4 / 1 / 0
blunders -- an apparently clean dose-response. It was an artifact. A different root width
plays different moves from the first ply, so the games diverge and the position sets are
not the same; the DENOMINATORS moved with the numerators (264 / 211 / 100 decision
points). Nothing about that comparison was paired, and the trend was not significant
under Fisher's exact test in any case.

**Properly paired: replay the SAME recorded positions at each width.** The A1 rows carry
both the position and the exact per-action values, so the row is its own oracle.

| width | positions | blunders | all at unique-win? | mean states evaluated |
|---|---|---|---|---|
| 2 | 264 | **4** | yes | 3.39 |
| 6 | 264 | **4** | yes | 4.72 |
| 32 | 264 | **4** | yes | 10.84 |

Identical at every width. The evaluation counts are instrumented precisely so this cannot
be read as an inert knob: width 32 really does evaluate 3.2x the states width 2 does, and
still picks the same wrong move.

**Root coverage is not the mechanism.** The winning move is being CONSIDERED and
MISVALUED -- consistent with A1's finding that the raw policy already ranks it first in
all four cases. What fails is the value the search attaches to it, not whether it looks.

This is the strongest argument yet for the Q-head (D1): per-move value estimates are
exactly the signal that is wrong here, and neither more width nor more root sims addresses
it. It also means the cheap product-level fix (raise eval-time MAX_CONSIDERED) does NOT
exist, which is worth knowing before someone tries it.

Recorded with the wrong answer left in, because the wrong answer is the instructive part:
a confounded design produced a clean-looking dose-response that a paired design erased.

## 12. Double-writer incident (2026-08-30 07:28-07:36) — caught, contained, not repeated

The wp-aux runlog came back interleaved: iterations 1,2,3,4,5,10!,11!,6,12!,7,8,9. Reading
the timestamps rather than the order settles it -- the file IS chronological, and two
loops were writing the same run between 07:28 and 07:36.

An orphaned launcher from an earlier attempt survived: the kill loop that was supposed to
clear it died partway (exit 144) after stopping only one of two processes, and the
surviving wp-aux loop went on running against the run directory that a later `--fresh`
then moved aside and recreated underneath it. It sat stuck inside its own iteration 10 for
3,610 seconds producing zero games, failed 11 and 12 in seconds each, and halted itself on
three strikes at 07:36.

DAMAGE: none to the data. Its failed iterations produced no shards, and iterations 1-9 of
the live run each hold exactly 40 shards with orderly mtimes 9-10 minutes apart. No stray
EXCLUDE markers -- exclusion is directory-based and is removed on a healthy iteration, so
it self-heals for the iteration the live loop is now re-running.

WHAT IT LEFT: a HALTED marker written at 07:36 by the dead loop, naming an iteration 13
that the live run has not reached. The marker is only read at STARTUP, so the running loop
never saw it -- but it would have refused the NEXT restart, which is exactly the kind of
landmine that surfaces at the worst moment. Cleared, with a copy kept as
HALTED.stale-oldloop-*. The three stale runlog rows are LEFT IN PLACE: they are a true
record of what happened, nothing consumes them (the trainer reads EXCLUDE files, the gate
reads checkpoints), and rewriting a log to make it tidier is how records stop being
records.

The proposed fix was a heartbeat checked before each iteration. A stale
process would stop when it saw that a successor owned the run. The change
was deferred until Track C finished because the shell reads a running script
incrementally. Two edits during these runs had already exposed that risk.

## 13. MILESTONE 15 GATE (2026-08-30) — the aux arm is significantly WORSE

512 seat-swapped pairs, 1024 games, 128 sims, both arms at iteration 15:

| | value |
|---|---|
| aux wins / ctl wins / draws | 475 / 546 / 3 |
| aux score | 0.4653 |
| 95% interval (pairs) | [0.4354, 0.4953] -- **excludes an even split** |
| Elo delta (aux - ctl) | **-24.1**, CI [-45.2, -3.3] |

Against the pre-registered gate this is NOT PASSED, and not marginally: PASS required the
interval to exclude an even split AND a point estimate of at least +25 Elo. The interval
does exclude it -- in the wrong direction. At iteration 15 the auxiliary heads are costing
roughly 24 Elo.

Read it for what it is. This is an interim gate; the plan reads at 15 and again at 30, and
the arms run on. Early harm from an auxiliary loss is not unheard of -- three fresh heads
pull on a converged trunk before they carry any information, and the run may recover. But
the honest summary at this point is that the campaign's top-ranked lever, chosen from the
KataGo and AZAL precedents and from our own value-gap evidence, is behind its control by a
resolved margin.

It also lines up uncomfortably well with what sections 10 and 11 found by other means. The
champion's blunders are not value-CALIBRATION failures (three of four had the value sign
right) and are not root-COVERAGE failures (identical at every width). They are per-move
valuation failures. Densifying the value signal -- which is exactly what these heads do --
was aimed at the axis that separates the two nets, but section 10 showed that axis has
already stopped converting into better play at stock <= 1. Three independent lines now
point at the same place, and it is not the value head.

The iteration-30 read decides it. If it confirms, the ranked levers in section 3 should be
reordered: the Q-head (D1) moves to the top on the strength of sections 10, 11 and this,
and the value-side heads move to "tested, negative".

Artefacts: runs/wallphase-gate/iter-015/.

### 13b. The rest of the milestone-15 gate — and why the TD caveat earned its keep

| reading | wp-aux | wp-ctl |
|---|---|---|
| paired match (primary) | **-24.1 Elo**, CI [-45.2, -3.3] | -- |
| oracle blunders, stock <= 1 | 3/247 = 1.21% (raw 5) | 2/311 = 0.64% (raw 1) |
| oracle value \|err\| vs truth | **0.1576** | 0.0963 |
| oracle value sign agreement | **92.7%** of 1163 | 97.2% of 1690 |
| wall-phase TD median | **0.0852** | 0.1135 |

The aux arm is worse on every reading that touches ground truth: it plays worse, it
blunders more often against the exact oracle, its raw policy blunders five times where the
control's blunders once, and its value is further from the solved truth on both error and
sign.

AND ITS TD IMPROVED BY 25%. The heads did exactly what they were built to do -- the value
function got SMOOTHER along trajectories -- while getting further from the truth.

That dissociation is the reason the TD caveat was written into section 4-C before any of
this ran: "TD is minimised by a value head that says nothing... the gate reads wall-phase
TD only, and never alone." Had TD been the mechanism gate on its own, this arm would have
been read as a success: 0.0852 against 0.1135 is a clean 25% improvement in exactly the
phase the campaign cares about. It is measuring smoothness, and smoothness is not accuracy.
A flatter value function is smoother and worse.

So the auxiliary heads are not failing to do their job. They are doing it, and their job
turns out not to be the one worth doing -- which is a more useful negative than "the lever
did nothing", because it closes the hypothesis rather than leaving it untested.

## 14. FINAL VERDICT — Track C complete, the lever is NEGATIVE

Both arms ran all 30 iterations, in sync, single-lineage. 512 seat-swapped pairs at
iteration 30:

| reading | wp-aux | wp-ctl | verdict |
|---|---|---|---|
| paired match | 464-558-2, score 45.4% | -- | **-32 Elo, CI [-53, -11]** |
| oracle blunders, stock <= 1 | 1/302 = 0.33% | 4/289 = 1.38% | not significant (Fisher p = 0.21) |
| oracle value \|err\| | 0.1213 | 0.0977 | aux worse |
| oracle sign agreement | 95.4% | 97.0% | aux worse |
| wall-phase TD median | 0.0844 | 0.0917 | aux 7.9% better |

**NOT PASSED.** The gate required the interval to exclude an even split AND at least +25
Elo; the interval excludes it at -32.

It did not recover. At milestone 15 the gap was -24 Elo; at 30 it is -32. Twice the
training, slightly more harm.

Two honest caveats, neither of which rescues it:

- The ORACLE flipped sign between the two reads -- aux was worse at 15 (3/247 vs 2/311)
  and better at 30 (1/302 vs 4/289). A measure that reverses between milestones on counts
  this small is noise, and Fisher's exact test agrees (p = 0.21). It should not be read as
  the aux arm winning the endgame any more than the milestone-15 numbers should have been
  read as losing it. The value-quality columns beside it, which have far more data behind
  them, are worse for aux at BOTH reads.
- The TD improvement shrank from 25% to 7.9% while the Elo gap widened. The proxy and the
  truth moved in opposite directions across the whole run, not just at one point.

### Consequence: section 3 is reordered

- **(1) Action-value Q-head (was 2).** Four independent lines now point here: blunders are
  at unique-win positions (10), root width changes nothing (11), better value has stopped
  converting into better play at stock <= 1 (8), and densifying the value signal actively
  hurts (13, 14). The failure is per-move valuation, which is exactly what a Q-head
  supplies and nothing else tested does.
- **(2) Search-control from mined positions (was 3).** Unchanged in rank but better
  targeted: section 10 says mine unique-win positions specifically, not the whole wall
  phase.
- **(3) PUCT-V (was 4).** Now has a concrete target rather than a citation.
- **TESTED, NEGATIVE: dense value-side auxiliary heads (was 1).** -32 Elo over 30
  iterations against a matched control, on the production regime, with the mechanism
  measured. This is the campaign's eighth null-or-negative lever and the first with a
  mechanism attached: the heads did what they were built to do -- the value function got
  smoother -- and smoother was not better.

The one lever that has ever paid in this campaign remains symmetry augmentation (+369),
which added guaranteed-correct STRUCTURE. Everything that added volume or breadth --
deeper search twice, capacity, opening book, time, and now denser value targets -- has
returned null or worse. "Structure, not volume" is now 8 for 8.
