# Distilling stronger search into a cheaper net — plan and gates

2026-08-15. Companion to APPROACH.md (history), STABILIZERS.md (the decay era),
TRAINING-DESIGN-FIX.md (the qtransform round). This reviews the three-bet
distillation program (completed-Q readout / fixed-data 512-vs-4096 / value
distillation), corrects two analytical framings in its first findings, and
pre-commits the decision sequence so results cannot be re-argued after the
fact. Written against ground truth verified on 2026-08-15; the working tree was
live (h2 mid-run) so all checks were read-only.

## Verified ground truth this plan is built on

1. **Production h2 = 512 sims over considered=6, v3 qtransform targets.** The
   target concentration everyone keeps re-measuring is closed-form arithmetic,
   not a phenomenon: the qtransform boost span is `(50 + maxN) * 0.1`, halving
   at 512/6 gives the survivor maxN ~ 230, span ~ 28 -> prior ratios scaled by
   up to e^28. Predicted H ~ 0.3, top1 ~ 0.9; measured live at iteration 84:
   **H = 0.316, nonzero = legal = 70.4**; the distillation smoke shard read
   H = 0.308, top1 = 0.892. Model and measurement agree to two decimals.
2. **The "smoothing floor" attribution is wrong; the effect is real.**
   `TARGET_SMOOTH` is 0 on main. Full support comes from the pi-prime PRIOR
   floor (`js_log(prior.max(POLICY_FLOOR))` gives every legal move a floor
   logit). The spirit of the note stands — mass on ~65 of 70 moves is floor,
   not search evidence — but anyone grepping for a smoothing knob will find it
   off. `meanNonzeroTarget` is support-by-construction under pi-prime and
   carries no information; stop reading it as a health signal.
3. **h2's launch line carries a dead knob.** `--steps 4000` is replaced by
   warm-step scaling (`QZ_WARM_STEPS_FULL` default 1200 at full window;
   steps=1200 observed at iteration 84). Harmless here — no KL target armed —
   but it is the same precedence that silently disabled e1's absorption
   experiment. Rule: any launch line's step budget must be read back from
   `trainStepsTaken`, never from the command.
4. **The strongest checkpoint ever (h2, +281 provisional) has the sharpest
   targets ever.** Together with the breadth arm that lost ~280 Elo, this
   retires the "target concentration is the bottleneck" hypothesis. Sharp
   targets and strength co-occur at the top of every ladder we have.

## Two framing corrections to the first distillation findings

### Depth: the metric hid the signal

The contrast was scored as KL between the 512-sim and 4096-sim TARGET
DISTRIBUTIONS (0.107 nats, "6.5% of label information") and read as "depth
barely moves the target." Distillation value does not live in distributional
mass; it lives in DECISION FLIPS, and the same measurement found **deeper
search picks a different best move on 19% of positions**. At ~50 plies per
game, a 19% per-position flip rate touches essentially every game.

The flat agreement from 4096 to 8192 (81.0% -> 81.3%) is evidence FOR depth,
not against: it means 4096 has converged relative to 8192, so the flips
against 512 are systematic corrections rather than search noise. "Does not
grow with depth" is what convergence looks like from the inside.

### Breadth: KL-contrast is not teacher quality

Widening considered 12 -> 32 raises KL against the same baseline (0.401 vs
0.107) and support (9.1 -> 25.6 moves) MECHANICALLY — a wider set gets real Q
values, so the target changes shape. A different-shaped teacher is not a
better teacher. The apparent conflict with prior evidence (breadth arm -280
Elo; h2 best at considered=6) is not a tension to be explained: it is the
Elo evidence falsifying the KL-contrast proxy. Teachers are chosen by
student outcome, or by the endorsement test below — never by how different
their targets look from the incumbent's.

## The decision sequence (gates, in order, cheapest first)

### G1 — rerun the depth contrast at considered=6 (cheap; agreed as stated)

The historical training run used width 6. The contrast used width 12,
and width changes target concentration. The pipeline takes `--considered`. Record at 6: flip rate
(512 vs 4096), KL, entropy delta.

### G2 — the endorsement test (free; decisive for the depth hypothesis)

On the positions where 512 and 4096 disagree on the best move, count how often
**8192 endorses the 4096 move**. The 8192 data already exists; this is a join,
not a run.

| endorsement of 4096 on flip positions | conclusion | action |
|---|---|---|
| >= 80% | flips are real corrections; depth teaches | proceed to G3/G4 |
| 60-80% | ambiguous | extend the flip sample (positions are cheap), re-read |
| <= 60% | flips are search noise at this shape | write depth off at these budgets, in the ledger, as settled; Bet 3 becomes the program |

### G3 — reprice data generation on the cluster (before any 8.8h claim gates anything)

The 0.38-0.41 s/position figure was measured against the LAPTOP MPS server,
which holds one lock per forward — the report's own batching result (343 ->
11,686 pos/s) shows the bottleneck was serving, not search. The cluster batch
server does ~31M evaluations per self-play iteration in ~15 minutes as routine
business; production-scale distill data (~76k positions x 4096 sims ~ 310M
evals) is hours of ONE cluster GPU, not 8.8 laptop-hours. Generate on the
cluster; keep the laptop for interactive probes.

### G4 — Bet 2 proper, gated on G2 >= 80%

Fixed corpus, 4096-sim targets at considered=6, student trained from the
current best checkpoint. Note what this buys strategically: a FIXED teacher on
FIXED data is pure supervised learning — the accumulate regime — and sidesteps
the iterated-self-distillation decay mechanism entirely. The sims ladder
already proved search converts compute into strength (~85 Elo per doubling to
128); distillation is the conversion of that strength back into the cheap net.
This is the safest compute->strength path this project knows about.

### Head-to-head protocol (applies to every student-vs-teacher comparison)

- Never buy 10-Elo resolution in a screen. Screen at ~300 games (~±40 Elo) to
  kill clear losers.
- Finals by SPRT (sequential testing), not fixed-N: expected games fall far
  below the ~4,900 fixed-N figure unless the true difference is tiny — and a
  tiny difference does not change any decision this plan makes.
- All results into the joint Elo fit with provisional labels until the fit
  settles, per the roster discipline already in place (which is good — keep
  the practice of restating stale values to the current joint fit, dated).

## Bet 1 needs one disambiguating sentence before deployment

Production already records pi-prime (verified: full support, live). "Completed-Q
readout" therefore means one of two very different things, and the ledger must
say which in one sentence before the staged engine deploys:

- **(a) Record pi-prime instead of visit counts** — already merged and running;
  re-deriving it would repeat the documented stale-premise episode of
  2026-08-09. If this is the reading, stand the bet down.
- **(b) Record the per-action completed-Q VECTOR as additional labels** —
  novel and valuable: Q-vector labels give the value head per-action
  supervision (the richest signal available), compose directly with Bet 3,
  and every decay episode this project has had implicated the value head.

The isolated-path staging, distinct hash, and hermetic parity guard around the
staged engine are the right discipline either way — as is gating deployment on
a copied orchestrator rather than an in-place edit (the h1 lesson, and the
same lesson this project learned live on 2026-08-08).

## Bet 3 should not wait behind two policy bets

Value distillation from search root values attacks the historically guilty
component. Every decay episode signature ran through the value head (z-only
training, echo-chamber predictability, value loss below floor while strength
fell). If Bet 1 is reading (b), Bets 1 and 3 are one program: policy labels
from pi-prime, value labels from completed-Q — both from the same deep-search
pass over the same fixed corpus, at zero marginal search cost.

## Ledger additions (non-negotiables and settled questions)

- **Stop the intended process by PID.** A pattern-based kill matched the
  invoking shell's own command line twice. Read the process ID from its PID
  file and verify it before sending the signal.
- **The instrument reading "on" is not the experiment being on.** e1 ran 17
  iterations with its threshold structurally unfireable; h2's launch line
  advertises a step budget it does not run. Any arm's operative config is read
  back from the runlog (`trainStepsTaken`, `trainStopReason`, milestone
  `sims`), never from the launch command. Add to the launch checklist.
- Settled (dated 2026-08-15): target concentration at production shape is
  closed-form qtransform arithmetic, not a tunable mystery; KL-contrast
  between teachers is not a valid teacher-selection metric; `meanNonzeroTarget`
  is uninformative under pi-prime.

## What good looks like

By the next review: G1 and G2 numbers in the ledger with their pre-committed
readings applied; the 8.8h figure replaced by a cluster-measured one; either a
G4 student training with a screen date, or depth written off as settled and
Bet 3 promoted — and in both worlds, a one-sentence Bet 1 disambiguation on
the record before its engine deploys.
