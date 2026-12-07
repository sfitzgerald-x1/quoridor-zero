# P0 — exact-oracle instrument: how far from optimal is the champion?

2026-08-29. The discriminating measurement from NEXT-LEVERS-RESEARCH.md: five consecutive
small/null results are ambiguous between "levers dead" and "near ceiling", because paired
Elo compresses to 50% as decisive-game agents approach optimum. An oracle metric is not
subject to that compression. Precedent: Haque & Müller, "On the Road to Perfection?"
(Lc0 vs endgame tablebases, ACG 2021); AZAL (arXiv:2607.08984) — a "superhuman"
Connect-Four AZ matches oracle moves only ~78.5%.

## 1. Claim under test

In the walls-exhausted phase (both stocks 0 — the natural endgame of every Quoridor game),
the champion's play is / is not measurably suboptimal. Output is an absolute number:
BLUNDER RATE against exact play, plus value-head calibration against exact values.
If blunder rate ≈ 0 there, the remaining headroom is confined to the wall-fencing
midgame, and the nulls read as ceiling-adjacent; if it is large, the levers were dead for
another reason and cheap Elo exists in the endgame (P1: perfect-label rescoring).

## 2. Why walls-exhausted, and what "exact" means here

With both stocks 0 the move set is pawn-only; the position graph for a FIXED wall set has
at most 81×81×2 nodes. The solver is RETROGRADE ANALYSIS **on the real engine**:
`legalActionCodes` generates every edge, a move onto the mover's goal row is the win
condition as the engine defines it, and backward induction labels WIN/LOSS with exact
minimax distances; the remainder is DRAW, correct because a position where neither side
can force a win ends, under the real rules, in a repetition-3 or plyCap draw: 0 either
way. The plyCap seam is SYMMETRIC: a forced win OR loss longer than the plies remaining
is exactly a draw under the cap (the cap truncates decided games; it cannot create
wins), so the oracle is exact at the cap with no exclusions. Carried repetition history
is the one seam the table cannot see: rows whose real state already holds a repetition
count >= 2 are FLAGGED, the tainted fraction is reported, and a nonzero fraction is
re-verified separately rather than trusted. (An earlier memoized-negamax design was
correct and uselessly slow.) No feature inversion anywhere: positions come from fresh games
played by the engine itself, so full state (ply included) is in hand.

## 3. Method

1. **Generate**: G self-play games (default 400/checkpoint), engine `gumbelRootSearch`
   at the PRODUCT settings — sims=128, maxConsidered=6 — with `evaluate()` = HTTP POST to
   the serving CPU inference server, model version pinned via X-Require-Model-Version
   (409 on generation change, the codebase's own convention). Deterministic seeds.
   Record per ply: state, chosen action, net root value, net policy.
2. **Filter**: plies where both stocks are 0 (plus optional stock<=1 extension later).
3. **Solve**: v* = solve(state); for the CHOSEN action, v_after = -solve(child); same for
   the RAW POLICY argmax action. Blunder = v_after < v* (strict), categorised
   win->draw / win->loss / draw->loss.
4. **Report** per checkpoint: the PRIMARY denominator is DECISION POINTS (plies where
   legal moves span >= 2 distinct exact values; ~74% of in-domain plies are trivial
   and the trivial fraction is checkpoint-dependent, so an all-plies rate dilutes AND
   confounds -- it is reported secondary). Every JSONL row carries the full position,
   chosen action, per-action value multiset, dist, and the repetition-taint flag, so
   re-analysis, including cross-scoring 051 on 085's decision states, needs no
   re-generation. Also: blunder rates (search vs raw-policy),
   category counts, value calibration (mean |v_net - v*|, sign agreement on decided
   positions), unsolved rate, repetition-draw incidence. JSON + JSONL of every decision
   at runs/p0-oracle/.

Checkpoints: 085 (champion, primary) AND 051 (the seed) in the same run. 051 is the
instrument's own validation: it must blunder MORE than 085, or the instrument is broken.

## 4. Solver self-checks (no cluster; training/distributed/p0-solver.test.mjs)

- Every test state is produced BY THE ENGINE (random stub self-play): hand fixtures
  are fantasy -- stock 0/0 requires twenty walls on the board, and validateState
  enforces the conservation. Rule-derived assertions replace distance arithmetic.
  Rollout length must equal the solved dist exactly; a solver DRAW rolled out
  both-sides-optimal must end by repetition/cap, never a win.
- THE GOLD CHECK: K random walls-exhausted positions; play BOTH sides with
  solver-optimal moves THROUGH THE ENGINE; assert the terminal outcome equals the solved
  value. Catches any adjudication or perspective error.
- Blunder classifier: a constructed win->loss move flags as such.
- Determinism: same position solves identically twice (memo soundness smoke).


KNOWN RESIDUAL MUTANT, documented rather than vacuously killed: "draws scored as +1"
survives the suite because no harvested board contains a drawn position (review probe:
0 of 889 queried states; race draws exist in this game family -- the solved 8x3 board
has a forced draw -- but evidently not on chaotic 20-wall boards). Blast radius if it
were ever real: only vStar=0 rows, i.e. the drawToLoss blunder category and calibration
on drawn positions; the horizon-produced draws are separately unit-tested (that mutant
IS caught). If the run reports a nonzero draw fraction, add a real draw fixture then.

## 5. Semantics caveats, stated up front

- Repetition and plyCap are ENGINE-adjudicated inside the solve, so values are exact
  under real rules; the memo key carries ply+repcount so history effects cannot alias.
  Cost, not correctness, is the risk; the node budget converts cost blowups into
  reported UNSOLVED rather than silent wrongness.
- The oracle covers one phase. A zero blunder rate here does NOT mean optimal overall;
  it localises the remaining gap to the wall phase. That is the point.

## 6. Execution

- Code: training/distributed/p0-race-solver.mjs, training/distributed/p0-blunder-run.mjs, training/distributed/p0-solver.test.mjs
  (training repo, PR + tests + mutations as usual).
- Pin evaluator versions to 085 and 051. Game generation and solving were each estimated at 15–25 minutes.
- Verify from the record before trusting: the report's own header carries model_version
  echoed by the server, games count, and the 051>085 blunder ordering check.

## 7. Cost

CPU only. ~1-2 h wall on one node. No GPUs.
