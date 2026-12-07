# Q-HEAD-PLAN — per-move valuation, and the theory board after Track C

2026-08-31. Successor to WALL-PHASE-PLAN.md (sections cited by number below). The experiments use
the artifact checks, pinned evaluator versions and measurement criteria in §2 of that plan.

## 0. Where Track C left the board

The aux-head arm lost to its matched control by -24 Elo at iteration 15 and -32 at 30
(CI [-53, -11]), while its TD proxy IMPROVED at both reads. The heads did their job —
the value function got smoother along trajectories — and smoother was worse. Eighth
null-or-negative lever; symmetry augmentation (+369, guaranteed-correct structure)
remains the only lever that ever paid. Structure-not-volume is 8 for 8.

What the campaign now knows about the champion-051 gap, each point from a different
instrument:

- P0: the endgame is at play-ceiling, and 051's endgame blunders were SEARCH blunders on
  plies where its raw policy was CORRECT — a wrong-signed child value steered sequential
  halving off the winning move.
- §10: blunders concentrate at UNIQUE-WIN positions (exactly one move wins). Three of
  four had the value sign right at the root — not a calibration failure.
- §11: root width changes nothing (MAX_CONSIDERED sweep, knob proven live from the
  record). It is not how many moves are considered; it is how they are ordered and
  evicted.
- §8/A2: value quality separates the nets (TD, |err|, sign vs oracle) — but §13/14 show
  improving value-smoothness does not improve play. The axis that separates the nets has
  stopped converting into strength.
- A3: policy divergence peaks at the FIRST wall placements (19-16 walls remaining,
  argmax disagreement 31-92%) and falls ~500x by the endgame.

## 1. The Q-head hypothesis, stated precisely

**Claim.** The binding failure is per-move valuation INSIDE sequential halving. Gumbel
search orders and evicts candidates on completed-Q values assembled from few-visit
subtrees whose leaves are the (noisy) value head. At a unique-win position, evicting the
one winner IS a blunder; a single wrong-signed child value in an early round does it,
and no amount of root width (`11) or value smoothing (`13) repairs the ordering.

**What a Q-head changes.** A learned Q(s,a), trained on the search's own root
completed-Q values (the three-head Hex precedent), gives halving a per-action ordering
BEFORE any visit: round-0 seeding and the completion value for unvisited actions come
from a trained estimate instead of a prior-weighted scalar v. This is the critical
design difference from Track C, and the reason its negative does not condemn this
lever: **the aux heads changed only the LOSS; a Q-head changes what search CONSUMES.**
A train-only Q-head would be as pointless as the aux heads — the entire point is
consumption at search time.

**What would falsify it.** If protecting the raw-policy argmax from eviction (no
training at all) does not remove the §10 blunder class, eviction is not the mechanism.
If handing search EXACT per-move values (the solver's actionValues, available in
stock<=1) does not improve play where truth exists, per-move valuation has no payoff
even at its ceiling. Both are testable this week on CPUs, and both run BEFORE any
training code is written.

## 2. Four cheap decisive probes (all CPU, all parallel)

**Q0 — policy-lifeline probe (no training).** JS-harness search variant: the raw-policy
argmax is exempt from eviction until the final halving round. A structural guarantee,
not a heuristic — the class of change that has paid 8-for-8. Readings: (a) the P0/P1
oracle suites for 051+lifeline (P0's mechanism note predicts its 3 search blunders
vanish, since the raw policy was correct on those plies) and 085+lifeline (must stay at
ceiling — the lifeline may never CAUSE a blunder: 085's one raw blunder was
search-corrected, and the lifeline must not resurrect it); (b) 512-pair seat-swapped
self-match, X+lifeline vs X, at 128 sims, both nets. Uses the gate's sharded-match
machinery. If (a) clears and (b) is >= 0, the lifeline is a candidate product setting
on its own.

**Q1 — oracle-Q ceiling probe (no training).** In stock<=1 the exact Q(s,a) exists
(p1 solver actionValues). Harness variant: at in-domain nodes, child evaluations are
replaced by horizon-adjusted solved values. This is perfect per-move valuation where
truth exists — the CEILING of the Q-head. Readings: blunders (must go to ~0 modulo
repetition taint), and a paired match 085+oracleQ vs 085 restricted to games that enter
the domain. If the ceiling is ~0 gain, a learned Q cannot beat it, and the hypothesis is
dead in its only checkable region.

**Q2 — is the loop even alive?** One read this campaign has never taken: wp-ctl
iter-030 (30 more vanilla iterations on the production regime) vs the champion 085,
512 pairs. If ~50%, the loop is at equilibrium and EVERY training-side lever has been
fighting a dead regime — which reinterprets all six nulls at once and shifts the program
toward eval-time interventions. A Q-head survives that verdict better than most: its
trunk may be at equilibrium, but the head learns a quantity nothing currently at
equilibrium predicts, and its effect is applied at inference. If ctl > 085, the loop
still moves and Track C's -32 was harm against a moving baseline.

**Q3 — gap decomposition by start position.** ab-match gains --start-corpus: paired
seat-swapped games from frozen A2-corpus positions sampled at walls-remaining bands
(20, 18, 14, 8), 085 vs 051. A3 showed where the nets DISAGREE; this measures where the
gap is DECIDED. If the 370 Elo collapses when games start past the first placements,
strength is decided in a ~4-ply window — D2's mining targets exactly that band, and the
Q-head's deployment phase is known. If the gap persists from every band, it is
distributed and no opening-targeted lever can capture it (consistent with the book
null).

Costs: Q0/Q1 are harness work plus CPU pairs; Q2 is one gate-style match (~1.5h); Q3 is a small harness extension plus ~2h of pairs. All four probes used CPU capacity. The plan required no engine or trainer changes.

## 3. The Q-head build (gated on Q0/Q1)

Proceeds only if Q0 confirms eviction as the mechanism AND Q1 shows a real ceiling.

- **Targets at source.** Root completed-Q per considered action, emitted BY THE SEARCH
  during self-play. The record does not carry them and cannot: Q exists only inside the
  search. This is a Rust engine change (emit per-record sparse (action, q) pairs for
  visited root actions) staged via the engine path — the one place the wall-phase plan's
  wasm-fallback survives. Sidecar `.qtgt` reuses the .auxtgt machinery verbatim,
  including the per-record ply cross-check (the k=3 lesson: row counts prove nothing).
- **Head.** 209-dim Q through the policy-plane geometry (the wall-map trick), tanh
  range. Loss masked to actions with real visits, per-sample weight by visit share;
  zero-init; verify the effective QZ_QHEAD setting in training and self-play; off bit-identical.
- **Serving.** The P+1 float contract is asserted by every consumer. Additive only:
  a client sending X-Want-Q: 1 receives P+1+209; everyone else receives today's bytes.
  Consumers to touch when eval-side lands: JS harness only. Self-play consumption (Rust
  search reading its own head) is a second stage, taken only if eval-side pays.
- **Order of deployment.** (1) train head offline on reanalysis-emitted Q targets over
  the existing replay window — no new self-play; (2) consume at EVAL search only, A/B
  vs no-Q at 128 sims, gate battery; (3) only then a loop arm. Each stage can kill the
  lever before the next spends more.
- **Gates.** Unchanged battery: paired match >= +25 Elo with CI excluding an even split;
  oracle non-regression by Fisher; TD reported as informational ONLY — Track C is the
  standing demonstration of why it never decides.

## 4. The theory board — every live theory, its evidence, and its killing test

| # | theory | supporting data | killing test | status |
|---|---|---|---|---|
| T1 | Per-move valuation / halving eviction | P0 mechanism; `10 unique-win; `11 width null; §13 smoothing negative | Q0, Q1 | LEAD — this plan |
| T2 | The loop is at equilibrium; training-side levers face a dead regime | time null, LR null, capacity null, book null, aux negative — six nulls are one fact if the baseline is stationary | Q2 | one read, never taken |
| T3 | The gap is DECIDED at the first wall placements | A3 divergence peak 19-16 walls; champion finishes 10 plies sooner | Q3 | book-null cuts against the training-side version; eval-side untested |
| T4 | Value's useful axis is CONTRAST at decision points, not trajectory smoothness | TD improved while truth and play worsened (§13b); unique-win fragility | contrast instrument: \|v(child_best) - v(child_2nd)\| vs oracle margins in stock<=1; champion should exceed 051, and the aux arm should show COMPRESSED contrast | instrument only; if confirmed, replaces TD as the value-side gate |
| T5 | Any extra gradient harms a converged trunk (Track C as interference, not smoothing) | aux -32 with correct plumbing; dose 0.006/iter | Q2 first; distinguishable from T4 by the aux arm's contrast signature; weight-ablated rerun ONLY if the Q-head fails with the same shape | interpretive guard |
| T6 | Exploration starvation: self-play at equilibrium revisits one manifold, so absorption has nothing left to absorb | all-decisive self-play (draws 0/1280), book null (start diversity did not help) | positionKey-overlap instrument across iterations of wp-ctl's window; high overlap = starved | instrument only; the lever it implies (root noise) is predicted null by the structure law — measure before touching |
| T7 | Oracle value labels as structure (P1 revival) | the only guaranteed-correct labels we can make; structure is 8-for-8 | offline value fine-tune of ctl-030 on solved-domain labels, then gate battery | DEPRIORITISED: P0 predicts null (play is at ceiling where labels exist) — run only if T1 dies |

Reading order: Q2 and Q0 first (each can reinterpret everything below it), Q1 and Q3
beside them, T4's contrast instrument alongside since it reuses Q1's solver plumbing.

## 5. Sequence, and the one stop

Week 1, CPU only, all four probes in parallel: Q0+Q1 (one harness
branch), Q2 (gate machinery as-is), Q3 (ab-match --start-corpus), T4 contrast
instrument. Then a decision point ON THE RECORD before any build.

Use the probe results and the §3 gate to decide whether to emit per-action Q,
extend the serving contract and train the new head.

## 6. Pre-registered decision table

- Q0 removes the 051 blunder class AND self-match >= 0 → mechanism confirmed;
  lifeline ships as an eval setting; Q-head proceeds to §3 with a measured floor.
- Q0 null on blunders → eviction is not the mechanism; Q-head demoted before a line of
  training code exists; PUCT-V and T4 rise.
- Q1 ceiling ~0 → per-move valuation has no payoff even when perfect; T1 falsified in
  its checkable region; pivot to T3/T6 instruments.
- Q2 ctl ≈ 085 → declare the equilibrium finding; all future levers must state whether
  they act through training or through inference, and training-side levers need a story
  for why equilibrium does not apply to them.
- Q3 collapse past the first placements → D2 mining targets 19-16 walls; if no
  collapse, delete T3 from the board.

Any probe that produces the OPPOSITE of its prediction is written up before the next
lever is touched — Track C's value was that it closed a hypothesis; these are cheaper
and should close faster.

## 7. PROBE RESULTS (2026-08-31)

### Q2 — the loop's fixed point is BELOW the champion

wp-ctl iter-030 is 30 vanilla iterations of the production regime, seeded from the
champion and trained with nothing unusual. Against its own seed, 512 seat-swapped pairs:

| | |
|---|---|
| ctl-030 vs 085 | 401-619-4 over 1024 games |
| score | 0.3936 |
| Elo | **-75.1**, CI [-98.0, -52.8] |

The loop does not stall from the champion. It walks DOWNHILL, and fast: 30 iterations cost
75 Elo. Not equilibrium — descent.

This is the most consequential number the campaign has produced, because it is not a fact
about a lever, it is a fact about the MEASURING INSTRUMENT every training-side lever has
been read on. "Seed from the champion, run N iterations, compare" does not measure whether
a lever helps. It measures whether a lever descends more slowly. Six nulls and one negative
were all read that way.

It also reconciles two things that looked contradictory. The L2 arm that PRODUCED 085 ran
45 iterations at this same lr 2e-5 and gained; the same regime from 085 loses. Both are
true if the loop has a fixed point somewhere below 085: it climbs toward that point from
underneath and descends toward it from above. The campaign has independent evidence for
exactly this shape (the 2026-07-17 flat-twin collapse: no held LR was stable under ep7 +
entropy bonus at equilibrium), and this is the same finding measured directly.

**What it does NOT overturn.** Track C's -32 Elo stands as a relative comparison: both arms
descended, and the aux arm descended faster. The oracle and value-quality readings there
were absolute and remain so. What is no longer safe is reading any of this campaign's
training-side nulls as "the lever did nothing" -- the honest reading is "the lever did not
change the descent enough to resolve".

### Q0 — selection is dead; the two blunders are both final-rank

320 games each, oracle cross-referenced (stock 0 domain):

| | 051 | 085 |
|---|---|---|
| oracle decision points | 466 | 231 |
| blunders | 2 (0.43%) | 0 |
| raw policy was right | **466 / 466** | **231 / 231** |
| argmax not considered | 0.4% | 0.5% |
| argmax evicted | 14.9% | 12.6% |
| argmax survived but lost | 17.4% | 17.4% |
| argmax won | 67.3% | 69.5% |

Three things, in descending order of confidence.

1. **SELECTION IS NOT THE MECHANISM.** The policy argmax is absent from the considered set
   0.4-0.5% of the time. That independently corroborates the section 11 width null from a
   different direction: widening the root cannot help when the move is already in the set
   99.6% of the time.
2. **THE RAW POLICY IS RIGHT AT EVERY SOLVED DECISION POINT** -- 466/466 and 231/231. In
   this domain the policy is not the weak link at all; every blunder is search discarding
   an answer the network already had.
3. **Both of 051's blunders are `survivedLost`** -- the winning move survived every halving
   cut and lost the FINAL comparison. That is the per-move-valuation bucket, which is what
   a Q-head addresses. **But n = 2.** Two events cannot carry a program. It is consistent
   with T1 and with P0's mechanism note, and it is not evidence a lever should be built on.

Also worth recording because it cuts against the naive story: search plays something other
than the policy argmax about 30% of the time, and it is almost never a blunder (2 in 466).
Search overriding the policy is normal and usually right. Only the tail is the problem.

### Consequence: the plan's own kill rule fires on Q2

Section 6 pre-registered: "Q2 ctl ~= 085 -> declare the equilibrium finding; all future
levers must state whether they act through training or through inference". The result is
worse than the trigger, so the rule binds harder:

- **No training-side lever should be launched until the regime is fixed.** That includes
  the Q-head loop arm in section 3. A lever measured on a descending baseline is measured
  on noise plus a slope.
- **The Q-head's eval-side stages survive intact** (section 3, deployment order 1 and 2:
  train the head offline on reanalysis targets, consume at EVAL search only). Those read
  strength at fixed weights and are immune to the descent. This is the sequencing the plan
  already chose, for a different reason, and it is now the only part that can be trusted.
- **A new probe, Q4, takes priority over the Q-head build**: find the loop's fixed point.
  Read ctl-005/010/015/020/025/030 against 085 in one sharded match set. The shape says
  whether this is a cliff (a specific iteration broke it) or a slope (steady descent), and
  those have different causes -- a cliff points at an event, a slope at the dose/LR
  regime. Cheap: the gate machinery already does this, and the checkpoints all exist.

## 8. Q4, AND THE OPTION SPACE AFTER IT (2026-08-31)

### Q4 — the drop is front-loaded, not a slope

128 pairs per point (CI ~ +-40), iter-030 from Q2 at 512 pairs:

| ctl checkpoint | score vs 085 | Elo |
|---|---|---|
| iter-005 | 0.398 | -72 [-116, -30] |
| iter-010 | 0.412 | -62 [-102, -23] |
| iter-015 | 0.416 | -59 [-101, -19] |
| iter-020 | 0.434 | -46 [-89, -5] |
| iter-025 | 0.441 | -41 [-84, +1] |
| iter-030 | 0.394 | -75 [-98, -53] |

The entire loss is present BY ITERATION 5, and the trajectory then wanders in a noisy
band around -40..-75 with no downward trend. That is not a steady descent (a slope would
read roughly -12/-25/-37/-50/-62/-75), and it is not an event at a specific later
iteration. It is a fall INTO A BAND, immediately, followed by stationarity.

### The reading that fits: the champion is an average, and the band is the trajectory

A fact this campaign established and then forgot to apply to itself: **pool-085 is a
polyak average of L2's iterations 031-045**. The champion is not a point the loop ever
visited -- it is the variance-reduced mean of fifteen points. Seed the loop AT the mean
and the weights walk back onto the trajectory manifold within a few iterations; the
measured -70-ish gap is then simply the height of the mean above its own band, not
damage. Under this reading (T8):

- the loop is STATIONARY, not descending;
- "seed from the champion and improve" was always going to read as a 70-Elo loss,
  for every arm, before any lever effect;
- the fresh 512-pair matches exclude the winner's-curse alternative (085's edge is real
  on new games, not stale selection noise);
- and the two levers that ever paid in this campaign -- symmetry augmentation (+369) and
  the averaging that MADE the champion -- are the same kind of thing: exact structure
  and variance reduction. No lever that injected new signal has ever paid; the only
  wins removed noise.

**The decisive test is running (qz-t8-polyak): average ctl's own last fifteen
(016-030), the champion's exact construction, and match it against 085.** Recovers to
~085 -> T8 confirmed, the regime is healthy, and the outer loop should become a RATCHET
(train N, average the tail, gate against the incumbent average, promote only on >=).
Partial recovery -> both effects real; measure each. No recovery -> genuine erosion,
and the forensics ladder below localises what erodes.

Standing note either way: the campaign's arm-vs-arm readings (Track C, 5b/5c, E1/E2)
survive -- both sides of each comparison lived in the same band. What dies is only the
absolute instrument "seed from champion, run, compare to champion".

### The option tree as it now stands

**Bucket 1 — understand/repair the loop (CPU, this week):**
- T8 polyak recovery (running) -- decides everything below it.
- Q5, never measured here: does 512-sim search BEAT the raw policy for 085 on fresh
  games? Paired match, search-player vs argmax-player, same net. If search <= prior at
  equilibrium, the loop's targets are noise around the prior and the band is the noise
  floor -- the mechanistic root of stationarity, and the strongest argument for
  target-side work (below).
- Erosion forensics on the existing ctl ladder: oracle |err|/sign + TD + phase-KL vs
  085, per checkpoint. All instruments exist; tells WHAT moves inside the band even if
  T8 recovers (BN drift? value calibration? wall-phase policy?).
- Target support width, pre-registered for later: completed-Q targets have support
  <= maxConsidered = 6 on positions with ~70 legal moves, resampled by gumbel noise
  each iteration -- a rotating sharpening pressure largest exactly where A3 located the
  gap. Distinct from section 11 (which read EVAL width). Training-side, so parked
  behind the ratchet.

**Bucket 2 — strength without the loop (all still live):**
- The ratchet itself, if T8 confirms: iterate train->average->gate->promote. The first
  genuinely new mechanism since augmentation, and it is variance reduction again --
  on-law.
- Weight soups across arms (aux + ctl + L2 tail share a basin by construction) --
  piggybacks on T8 tooling, nearly free.
- Q-head eval-only: alive but WEAKENED by Q0 (n=2 final-rank blunders; policy already
  right at every solvable decision point; search overrides mostly benign). Its
  remaining case is the un-oracled wall phase, read by paired match. Hold until Q5,
  which measures the same joint (search-vs-prior) more directly.
- PUCT-V eval-only: unchanged, cheap, queued behind Q5 for the same reason.

**Bucket 3 — instruments not yet run:** Q3 start-band gap decomposition; T4 contrast;
T6 visitation overlap. Q3 rises if T8 confirms (a healthy loop makes "where is the gap
decided" actionable again for mined-start training on the ratchet).

**Old absolute nulls to re-test ONLY on a ratchet:** deep-search labels (5c) and
capacity -- both were read, at least in part, against the descending-looking absolute
instrument.

### Priority order

1. T8 (running) - decides the frame.
2. Q5 search-vs-prior - the mechanism read for the band.
3. Forensics ladder - localise what moves.
4. Soup across arms - free upside while 1-3 run.
5. Q-head/PUCT-V eval A/Bs - after Q5 says whether search consumption is even the
   binding joint.
6. Ratchet construction + re-tests - after T8.

## 9. T8 REFUTED — the erosion is real (2026-08-31)

The averaged net was built exactly as the champion was: polyak over wp-ctl iterations
016-030, the same tail-15 construction that produced pool-085 from L2's 031-045. 512
seat-swapped pairs against 085:

| | |
|---|---|
| ctl-polyak-016-030 vs 085 | 398-625-1 over 1024 games |
| score | 0.3892 |
| Elo | **-78.3**, CI [-100.3, -56.9] |
| raw iter-030, for comparison | -75.1, CI [-98.0, -52.8] |

Averaging recovered NOTHING. The averaged tail is indistinguishable from a single late
checkpoint, and both sit ~75 Elo below the seed.

**The section-8 hypothesis was wrong, and it is worth being precise about why**, because
the failure mode is instructive. Averaging reduces variance AROUND a local mean; it cannot
move the local mean. Q4 showed the trajectory falls into its band within five iterations
and stays there, so iterations 016-030 are all drawn from a region that is already ~40-75
Elo below the seed. Their average lands in that region too. "The champion is a mean above
its own band" would only explain the gap if ctl's band still contained 085 -- and it does
not. The loop did not walk back onto a manifold that includes the champion; it walked OFF
one and into a worse one.

So the erosion is real. Seeded from 085, this loop makes the net worse by ~75 Elo within
about five iterations and keeps it there, and no amount of tail averaging in the new region
recovers it.

**What survives from section 8, and what dies.**

- DEAD: the instrument-artefact reading, the ratchet's central premise (averaging as the
  recovery mechanism), and the tidy story that the only two levers which ever paid were
  both variance reduction. Augmentation's +369 stands on its own; the champion's averaging
  is no longer demonstrated to be a general recovery tool. A soup across arms is now much
  weaker a priori and drops down the queue.
- ALIVE, and now the central question: **why does training on its own search output make
  this net worse?** That is not a lever question, it is a mechanism question, and the
  campaign has never measured the joint it depends on.

**Q5 is now the critical experiment, not a queued one.** The loop's targets are
512-sim search outputs. If, at 085's strength, search does not beat the net's own raw
policy, then every iteration trains the policy toward a target worse than itself and
erosion is the arithmetic consequence rather than a bug to hunt. Q0 has already put a
thumb on this scale from the oracle side: the raw policy was correct at 466/466 and
231/231 solved decision points, while search overrode it on ~30% of decisions. Those
overrides were almost never blunders in the solved endgame -- but the solved endgame is
where P0 says both nets are at ceiling, and it is not where the loop's targets are formed.

If Q5 shows search <= prior at 512 sims, the program changes shape entirely: the fix is
not a better head or a better target, it is that self-play improvement has terminated for
this architecture at this strength, and further gains must come from eval-time search
quality or from a different training signal altogether.

## 10. Q5 — THE POLICY IMPROVEMENT OPERATOR HAS TERMINATED (2026-08-31)

512-sim search versus the SAME net's raw policy argmax. Same served weights on both
sides; the only difference is whether the move comes from the search or from the network
itself. 192 pairs each (interim; the run is still adding pairs):

| net | search wins | prior wins | score (search) | Elo | significant |
|---|---|---|---|---|---|
| **085 (champion)** | 179 | 205 | 0.466 | **-23.6**, CI [-52.4, +5.0] | **no** |
| 051 | -- | -- | 0.199 | **-241.7**, CI [-290, -200] | yes |

**For the champion, 512-sim search does not beat the network's own policy.** The point
estimate is negative and the interval's upper bound is +5 Elo, so whatever benefit search
still provides is bounded near zero. For 051 search is catastrophically worse than its own
policy -- which is coherent rather than surprising: 051's value head is wrong-signed on
5.1% of solved positions, and a tree built on a bad value function actively misleads.

### This is the mechanism the whole campaign has been circling

AlphaZero's engine is one assumption: **search improves on the prior**, so training the
prior toward search output moves it toward optimal. Every part of the loop is downstream
of that. At 085's strength, with this net and these settings, the assumption is false.

The loop is therefore not "failing to improve" -- it is training the policy toward targets
that are not better than the policy that generated them. Gradient noise then does what
gradient noise does. That single fact accounts for, without further hypotheses:

- **the erosion** (Q2, -75 Elo) and its **fast onset** (Q4, present by iteration 5) and
  its **stationarity** (a noise equilibrium, not a descent);
- **T8's refutation** -- averaging cannot recover what was never a variance problem;
- **eight null-or-negative levers**, all of which tried to improve the inputs to a process
  whose output signal is zero. A better value head, a wider eval root, denser targets,
  more data, more time: none of them can matter if search is not beating the prior;
- **P0's mechanism note** (051's blunders were SEARCH blunders on plies where the raw
  policy was correct) and **Q0's 466/466 and 231/231** -- the policy already had the
  answer, and search discarded it. Q5 is the same fact measured in Elo.

Three independent instruments, built months apart for different purposes, agree.

### Which ceiling this is, and which it is NOT

- **NOT the game.** 9x9 with 20 walls is PSPACE-hard; the solved instances in the
  literature are area <= 28 cells against our 81. Nothing here is near game-theoretic
  optimum.
- **NOT model capacity.** 4.45M parameters (128x15) is small by AlphaZero standards, and
  the one capacity test this campaign ran was a single epoch and recorded as
  uninformative. The architecture demonstrably expresses a 370-Elo range (085 vs 051), so
  it is not saturated at this strength.
- **NOT search depth per se.** 512 sims is a real budget. But it is spent through a root
  that considers 6 of ~68 legal moves.
- **IT IS the improvement operator**, and that is a property of the SEARCH CONFIGURATION
  and the value function it rests on -- both of which are knobs, not laws.

### The recoverable hypothesis, and its test (Q6)

Gumbel sequential halving considers `maxConsidered` root actions -- 6 here, out of ~68
legal. That is 9% of the branching factor. Gumbel AlphaZero's guarantee is policy
improvement in expectation over the SAMPLED subset; with 6 of 68 resampled by noise each
visit, the improvement over a policy that is already good may simply be too thin to
measure, while the value noise inside those 6 is enough to make the choice worse.

Section 11 tested root width at EVAL and found nothing -- but it read blunders in the
solved endgame, where Q0 now shows the policy is already correct 100% of the time and no
widening could possibly help. **The question Q5 raises has never been asked: does search
beat the prior at a WIDER root?**

Q6: search-vs-prior for 085 at maxConsidered 6 / 12 / 24 / all-legal, and at
ROOT_MODE=classic (full-width PUCT, which the loop already supports as a knob). Cheap,
CPU-only, and decisive in a way nothing else queued is:

- **search > prior at some width** -> the improvement operator is RECOVERABLE. Restart the
  loop with that self-play configuration; every previously-null training lever becomes
  re-testable on an instrument that can finally see it.
- **search <= prior at every width** -> self-play improvement has terminated for this
  architecture at this strength. Further gains must come from eval-time search quality, a
  larger model trained on existing data (which separates loop-ceiling from
  capacity-ceiling without needing the loop), or a different training signal entirely.

Q6 outranks the Q-head build, the forensics ladder and everything else on the board.

## 11. THE EVAL HARNESS HAS NO TREE (2026-08-31) — read this before section 10

Does width without more sims
degrade the search, and could you set sims=1 and get the same performance?

The answer to the second is **yes, near enough**, and the reason invalidates a class of
this campaign's conclusions.

`gumbelRootSearch` -- the search EVERY evaluation harness in this campaign uses -- expands
the root children and evaluates each exactly once. `childValue` is one network call on the
child, negated; `simulate()` caches it on first visit and every later visit re-adds the
same cached number, so `qhat = valueSum / visits` is constant. Measured over 240
engine-generated states:

| sims | distinct network evals / position | chosen move vs sims=512 |
|---|---|---|
| 1 | 1.99 | 43.8% |
| **8** | **5.06** | **100%** |
| 32 | 5.06 | 100% |
| 128 | 5.06 | 100% |
| 512 | 5.06 | 100% |
| **2048** | **5.06** | **100%** |

sims=8 and sims=2048 produce byte-identical play. Above ~8 the parameter is inert: it
feeds only `maxVisits` into sigma, a scale on the value term that saturates once the
halving schedule stabilises.

The engine says so itself, in the header of the module nobody wired up:

> `js/normal-duel-gumbel-search.mjs` expands the root children and evaluates each exactly
> once: a depth-1 horizon with no tree behind it. A network distilled from the classical
> engine still lost 0-24 against that engine, which runs alpha-beta to depth 3+.

And `js/normal-duel-puct-search.mjs` -- a real tree, in the same directory -- scales as a
tree should: 8.78 / 29.09 / 91.30 evals per position at 8 / 32 / 128 sims.

### Two different searches, and we have been measuring the wrong one

- SELF-PLAY (training targets) runs the RUST PUCT: `expand`, `backup`, resumable descent,
  3,282 lines. A real tree.
- EVAL (every match, gate, oracle probe, pool Elo, promotion decision) runs the JS gumbel
  root search: depth-1.

### What this invalidates

- **Q5 and Q6 measured the wrong search.** "Search does not beat the prior" is true of a
  depth-1 lookahead over 6 of ~68 moves. It says nothing yet about the tree that actually
  produces the loop's targets. The improvement-operator verdict in section 10 is
  WITHDRAWN pending a re-run on `puctSearch`.
- **The deep-search null (5c, 2048 eval sims, run twice) was not an experiment.** The
  independent variable provably does nothing in this search. Two arms, days of compute,
  measuring a parameter with no effect.
- **The eval root-width null (11)** was read on the depth-1 search.
- **P0's and Q0's "search blunders" are depth-1 search blunders** -- still real, still
  correctly measured, but they describe a player with no lookahead rather than the tree.

### What survives

Every RELATIVE Elo number, because both sides of every match used the same depth-1 search:
085 vs 051 = 370, Track C's -32, Q2's -75, Q4's shape, T8's refutation, the pool ranking,
the champion promotion. They are all valid depth-1-tournament results.

### What it opens

The product plays with a depth-1 search while a tree search sits unused in the same
directory. That is not a research question, it is wiring, and it is the largest
unexploited lever on the board:

- **Q7 (immediate):** paired match, same champion weights, `puctSearch` at 512 vs
  `gumbelRootSearch` at 512. Measures what the tree is worth at eval, in Elo.
- **Q5-redo:** search-vs-prior using `puctSearch`. THIS is the improvement-operator
  question, asked correctly for the first time.
- Only after those does the section 3 lever ordering mean anything.

## 12. Q7 — THE TREE IS WORTH ~600 ELO, AND IT BEATS THE PRIOR BY ~900

Same champion weights on both sides. The only difference is which search plays the moves.

| comparison | record | score | Elo | CI |
|---|---|---|---|---|
| puct@128 vs gumbel@512 | 186-6-0 | 0.969 | **+596** | [492, 863] |
| puct tree vs raw policy | 191-1-0 | 0.995 | **+912** | [722, 1034] |

Two conclusions, both large enough that the confidence intervals are irrelevant to the
decision.

**1. The improvement operator is alive and enormous.** Section 10 concluded it had
terminated -- search failing to beat the prior at 085's strength -- and built a whole
program on that. That conclusion was an artefact of measuring a depth-1 lookahead. Given
an actual tree, search beats the raw policy by ~912 Elo. AlphaZero's central assumption
is not merely intact here; it is the strongest effect anyone has measured in this project.
**Section 10 is retracted in full.**

**2. Every strength number this campaign produced was measured with a player ~600 Elo
weaker than the same weights can play.** Not a systematic offset that cancels: a depth-1
player and a tree player make different KINDS of mistakes, so the ORDERING of two nets
under depth-1 eval need not survive under tree eval. A net with a better policy prior
flatters itself at depth 1; a net with a better value function is rewarded only when a
tree gets to use it.

That last point puts every load-bearing comparison in the campaign back in question:

- **ctl-030 vs 085 = -75 Elo** (the erosion) -- measured depth-1. The loop trains a value
  head that only a tree can exploit, and then we graded it with a search that cannot.
- **Track C, aux vs ctl = -32** -- the aux arm's whole thesis was a better VALUE function.
  Depth-1 eval barely uses value: it is one negated child evaluation per candidate. This
  is the single most likely verdict in the campaign to reverse.
- **085 vs 051 = 370**, the pool ranking, and the champion promotion itself.

**Q8 re-reads all three with `--search puct`.** Until it lands, no ranking in this
campaign should be treated as settled, and the eight-null ledger cannot be interpreted at
all -- several of those levers were value-side, and value was the thing depth-1 eval was
least able to see.

The one thing that does NOT change: self-play always used the Rust PUCT, a real tree. The
training data was never generated by the crippled search. Only the measurements were.

## 13. WAS THE MODEL DISTILLED FROM THE WRONG SEARCH? — no. Audit of every target path

The obvious fear after section 11: if evaluation used a depth-1 search, did TRAINING use it
too? Then the champion would be a distillation of a depth-1 lookahead and the whole net
would be built on sand. Audited every path that can write a training target:

| path | search | targets? |
|---|---|---|
| `batched-selfplay.mjs` (production shard worker) | Rust PUCT over wasm | yes -- **tree** |
| `cluster-selfplay.mjs` (JS shard worker) | Rust/wasm | yes -- **tree** |
| `reanalyse.mjs` (re-searches the training window) | "the production wasm at `--sims`" | yes -- **tree** |
| DISTILLATION-PLAN (512-vs-4096 sims) | production wasm | yes -- **tree**, and sims genuinely scale there |
| `ab-match`, `p0-blunder-run`, `a2-corpus`, `q0-mechanism` | gumbel depth-1 | no -- measurement only |

**No training target this project ever produced came from the depth-1 search.** The damage
is confined entirely to measurement. That is the good news, and it is most of the news.

### Two casualties that are NOT just "measurement", though

- **The frozen A2 corpus was generated by `a2-corpus.mjs`, which plays with the depth-1
  search.** Every position in it comes from depth-1 play. A2's TD profiles, A3's gap map,
  and Track C's mechanism gate all read nets on that corpus. As A-versus-B comparisons
  they survive (both nets answer the same questions), but the QUESTIONS are drawn from a
  distribution the loop does not train on and the product would not reach. The gap map in
  particular located "where the 370 Elo lives" on depth-1 games.
- **P0's and Q0's blunder rates are depth-1 blunder rates.** "The champion is perfect over
  304 exactly-solved decision points" means perfect WITH A DEPTH-1 SEARCH. More search
  should only help, so the ceiling claim is if anything conservative -- but P0's mechanism
  note ("051's blunders were SEARCH blunders on plies where the raw policy was correct")
  describes the depth-1 search discarding the answer, not the tree.

### One earlier claim, checked rather than assumed

Section 11 called the 5c deep-search null "not an experiment". Verified: d1 and d2 ran
self-play at **sims=128** for all 86 and 24 iterations respectively, with `simsDeep` null
throughout. The 2048 figure was an EVAL depth, and eval is the gumbel search where sims
above ~8 are inert. The claim stands. (It also explains the 3.28x cost that bought
nothing: the harness replay loop is bounded by `SIMS + 8`, so a 2048-sim eval spins the
halving loop 16x more times per ply while making the same 5 network calls.)

### What this promotes

The distillation program's own headline -- **"search picks a different best move on 19% of
positions" at 512 vs 4096 sims** -- was measured on the real tree, and reads very
differently now that Q7 has priced the tree at +912 Elo over the prior. A 19% decision
change between two tree depths is a large, real, and already-measured signal about where
additional search converts into strength. That plan deserves re-reading before anything
else is built.

## 14. EVAL COST: measured, and the batching fix does NOT work (2026-09-01)

Per-turn cost of the real tree in the JS harness against a live CPU server, champion
weights, maxConsidered 6:

| sims | evals/turn | sec/turn | ~sec per 55-ply game |
|---|---|---|---|
| 8 | 16.5 | 0.42 | 23 |
| 32 | 113 | 2.48 | 136 |
| 64 | 228 | 4.83 | 266 |
| **128** | **527** | **13.6** | **746** |
| 256 | 1203 | 29.3 | 1610 |
| 512 | 2500 | 75.3 | 4143 |

**128 sims costs ~13.6 s per turn**, so a single 55-ply game is ~12 minutes and a
512-pair match is ~8 CPU-days. That is the number that makes a sims ladder expensive.

For contrast, PRODUCTION self-play (Rust PUCT + batched ONNX) at sims=512 runs 64,566
positions in 565 s across 38 shards: **~0.33 s per turn**, ~40x cheaper per turn at 4x the
sims. Its instrumented split at sims=16 is `onnxSeconds` 57.42 versus `rustSearchSeconds`
0.17 -- the tree is 0.3% of production time.

### The batching hypothesis was wrong, and the measurement says why

`/infer` has always accepted `N * 810` and every harness sent N=1, so batching looked like
free money. Implemented it (`training/distributed/infer-batch.mjs`, batch capped at 64 because a request
larger than the server's own `max_batch` is a 503, not merely slow -- the server
pre-allocates one staging tensor and can only requeue an oversized item, never split it).

Result at 32 sims: 2.48 -> 3.22 s/turn. At 64: 4.83 -> 5.99. **Batching made it slower.**

Splitting the clock at 64 sims explains it:

| | |
|---|---|
| client-side JS tree search | **21.6 s (61%)** |
| server inference | 13.8 s (39%) |

The harness is CLIENT-bound. `puctSearch`'s `evaluate` is synchronous, so each ply is
replayed until the search asks for nothing new -- about 10 rounds per turn at 64 sims --
and every round re-runs the ENTIRE tree from scratch. Batching optimises the 39% and adds
a little latency to the 61%.

The engine already says so, in the header of the module nobody wired up (again):

> `puctSearch` spends most of its time in move generation, not in the network: at 128
> simulations a ply the JS tree costs milliseconds per simulation. The Rust core does the
> same search; this module is the pump that lets JS keep owning the network.

`js/normal-duel-wasm-puct-search.mjs` drives the native tree, calls out once per leaf, and
needs no replay loop. Its equivalence to `puctSearch` is proven by a parity test in the
Rust crate (visit counts, action code, bit-identical root value).

### Consequence

Before the sims ladder, wire `wasm-puct` as a third search mode. Expected: it removes the
61%, and the remaining inference cost is the part batching actually helps. The ladder then
costs roughly what production pays rather than 40x that. The batched evaluator is kept --
it is correct, tested, and becomes useful the moment the client stops being the
bottleneck -- but it is not the fix on its own, and this section exists so nobody re-runs
that experiment expecting a win.

## 15. Q10 — THE SATURATION WAS THE ROOT WIDTH, AND IT IS FIXABLE (2026-09-01)

Same champion weights, same sims, native tree; only `maxConsidered` differs.

| sims | width | Elo (wider - narrower) | CI |
|---|---|---|---|
| 128 | 24 vs 6 | **-129** | [-180, -82] SIG |
| 512 | 24 vs 6 | **+154** | [76, 250] SIG |
| 512 | 68 vs 6 | **+104** | [34, 184] SIG |

The sign FLIPS with the budget, and that is the whole answer:

- At 128 simulations a wider root is much worse. Spread over 24 candidates instead of 6,
  each gets too few visits to resolve, and depth-per-candidate is what matters.
- At 512 it is much better. There is enough budget to explore 24 properly, and the
  six-move ceiling becomes the binding constraint instead.
- All-legal (68) is worse than 24 (+104 vs +154), so the optimum is interior: a real
  breadth/depth trade with a peak near 24, not "wider is better".

**So the ladder's plateau was not a property of search. It was maxConsidered=6.** The
ladder measured 128 -> 512 as flat AT WIDTH 6; at width 24 that same budget increase is
worth about +154 Elo. The right operating point is not "128 sims" but "512 sims at
maxc 24", which should stand roughly 620 Elo above the 8-sim baseline against 470 for
128@6.

**This reaches self-play, not just eval.** Production generates its training data at 512
sims with MAX_CONSIDERED=6 -- precisely the combination Q10 shows is ~154 Elo below what
the same compute buys at maxc 24. Every target the loop has ever trained on came from a
search handicapped in exactly the regime it runs in. That is a candidate explanation for
the loop's behaviour that costs nothing to test: rerun a control arm at maxc 24.

### And it settles the two probes built on the depth-1 search

- **Q5 needs no re-run: Q7 already did it.** Q5 asked "does search beat the prior" and
  measured a depth-1 lookahead (-24, CI [-52, +5], null). Q7 asked it of the tree: **+912
  Elo**. Section 10 was retracted on that basis and stays retracted.
- **Q6 needed a re-run and this was it, and it REVERSES.** Q6 swept width on the depth-1
  search and found nothing anywhere -- unsurprising in hindsight, because in a search with
  no tree, width is the only dimension and there is no depth to trade it against. The
  question "does width pay?" has no meaning there. On a real tree the answer is a clear,
  budget-dependent yes.

### What still carries depth-1 contamination

- **Q0's mechanism decomposition** was built on a lifeline FORK of the depth-1 search, so
  its buckets (selection 0.4%, eviction 15%, survived-lost 17%) describe a player nobody
  runs. Its headline -- the raw policy was right at 466/466 solved decision points -- is
  a property of the NET and survives; the search decomposition does not.
- **P0's mechanism note** ("051's blunders were SEARCH blunders on plies where the raw
  policy was correct") likewise describes the depth-1 search discarding the answer.
- **Track C's aux verdict (-32 Elo)** is the most exposed of all: the arm's entire thesis
  was a better VALUE function, and depth-1 eval is the instrument least able to see one.
  Section 12 flagged this as the most likely verdict in the campaign to reverse; it is
  still unmeasured on a tree and should be the next re-read after the promotion lands.
