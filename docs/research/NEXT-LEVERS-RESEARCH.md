# NEXT-LEVERS-RESEARCH — what we tried, what we learned, what the literature offers
2026-08-29. Companion to AUGMENTED-LOOP-PLAN.md (the campaign) and RECORD.md (the outcome
ledger in the training repo). Sources at the bottom.

## 1. The intervention ledger

| # | intervention | arm(s) | result | verdict |
|---|---|---|---|---|
| 1 | distillation from reanalysed targets | distill-001 | +296 pool | paid (pre-campaign) |
| 2 | + symmetry augmentation in distillation | aug-g-2370 | +409 pool | paid |
| 3 | **symmetry augmentation in the LOOP** | L2 | **+369 over seed in 45 iters** → champion aug-loop-001 | **the big win** |
| 4 | lower LR alone in the loop | L3 | climbed then fell back | partial, does not hold |
| 5 | augmentation at production LR | L1 | random walk (cos −0.075) | null (dose too high) |
| 6 | halve LR on a noise-ball arm (§5b) | L1 resume | +17, 0.39 sd | null |
| 7 | 4× deeper self-play search (§5c) | D2 vs D1 | 51-49 @128; 48.5% @512; 3.3× cost | null, both eval depths |
| 8 | 3× net capacity (cold, 1 epoch) | 095 vs 094 | 54-46, ns; both undertrained | uninformative |
| 9 | 30 more iterations of the champion recipe | D1, drift test 093v089 | 49-51 | null — "drift" was noise |
| 10 | 20× opening book + per-iteration rotation | E1 vs E2 | implied +21 via common opponent; direct edge landing now | small-or-null (pending) |

## 2. The three laws the campaign measured

**Two regimes.** Absorption (cos(dW_k,dW_k+1) > 0.2): fast learning, +8 Elo/iter. Drift
(cos ≈ 0.03): nothing works — every lever tested there (6,7,9, likely 10) nulled. The
regime is measurable BEFORE spending GPUs (noise-ball.mjs); levers must be tested where
learning is live, or paired with something that re-opens it.

**Structure, not volume.** The one intervention that paid injected guaranteed-correct
STRUCTURED signal (exact symmetry: 4× data with provably right labels; symmetry-KL fell
0.55→0.19 while the unaugmented control went 0.55→0.68). Approximate-label improvements
(deeper search ×2 eval depths) and more-of-the-same positions (book, time-in-loop)
did not pay. Refinement after E1/E2: "changes the position distribution" is NOT
sufficient — the signal has to carry structure the net can exploit.

**Elo compresses near a decisive optimum.** Draw rate ≈ 0.002, seat-A advantage 0.581,
and the solved-small-boards pattern (even-height boards are first-player wins; odd-height
flip to first-player as walls grow — 9×9/10w plausibly first-player-won) mean optimal
paired-seat self-play scores exactly 50%. As agents approach optimum, ALL paired Elo
differences shrink toward zero. Five consecutive small/null results are therefore
ambiguous between "levers dead" and "near ceiling" — Elo cannot distinguish these. An
oracle metric can.

## 3. What the literature offers (mapped to our evidence)

**a. Measuring the strength ceiling against exact solutions.**
- Quoridor is SOLVED for board area ≤ 28 (5×5, 7×4, 8×3, all wall counts 0–10) via
  proof-number search + enumerated wall-config legality masks; ~30 min/config-class on a
  laptop (Slatton). 9×9 has ~10^20 wall configs — full enumeration intractable; general
  n×n is PSPACE-complete (Drop, Rin, van der Velde 2026). So: a true optimal line exists,
  small instances yield ground truth NOW, and full 9×9 will not be solved outright.
- Walls-exhausted 9×9 positions are a deterministic race — exactly solvable on demand
  (no tablebase needed); low-wall positions fall to shallow PN/αβ.
- Lc0's TB rescoring: self-play unchanged; the server rescores z for all earlier
  positions once a game enters the solved domain (lczero.org 2018). Haque & Müller
  (ACG 2021) evaluate Lc0 BY distance-to-perfection against tablebases — the
  blunder-rate instrument, published.
- AZAL (arXiv:2607.08984): vanilla AZ on solved Connect Four reaches only ~0.785
  oracle-move match despite "superhuman" strength; oracle-derived auxiliary policy
  targets lift it to 0.849+ (perfect traces on Chomp 10×11). Direct evidence that
  (i) beats-everyone ≠ optimal, (ii) oracle-anchored training closes real gap.

**b. Dense auxiliary targets (KataGo).** Ownership + score heads measurably accelerate
learning (part of KataGo's ~9.1× combined speedup; ablation-confirmed). Quoridor analogs:
per-cell winner-trajectory ("ownership"), final distance-margin ("score"), plies-to-end,
final wall map. This is the strongest literature match to our structure-not-volume law.

**c. In-tree proving (MCTS-Solver).** Winands/Björnsson/Saito 2008: proven-win/loss
backpropagation, +65% vs plain MCTS in LOA (sudden-death, like Quoridor). Cheap search
change; sharpens both play and the labels near terminal states.

**d. Board-size-invariant nets (Polygames).** Fully-convolutional + global pooling →
train at one size, play another (Hex 13×13 → 19×19 immediately strong). Enables training
WHERE TRUTH EXISTS (solved 5×5/7×4), measuring an absolute gap-to-optimal curve for the
whole pipeline, then transferring. Architecture change: strategic, not tactical.

**e. Method validation from the nearest cousin.** Hex — race/connection game,
PSPACE-general, solved small — is where ExIt (Anthony et al., NeurIPS 2017) beat MoHex
tabula rasa, and where NN+solver hybrids are standard at the frontier. Our approach is
the right family for this game class; the frontier there pairs nets WITH solvers.

**f. Trajectory diversity (still untried in-game).** Book rotation changed roots only
(plies 4–6); after T_MOVES=24 play is argmax-ish and Dirichlet is OFF, so late-game
trajectories collapse at convergence. KataGo's forced playouts + policy-target pruning
is the citable mechanism; a temperature floor is the cheap version.

## 4. The program, ranked

- **P0 — DONE 2026-08-29, verdict: endgame at ceiling.** 085: 0 blunders/304 decision points; 051: 3/547; calibration ordering resolved. P1 dead on arrival; the 370-Elo gap lives entirely in the wall phase. Was: oracle + distance-to-perfection instrument (CPU, days). Race solver for
  walls-exhausted; shallow αβ for ≤k walls. Sample late-game positions from recent
  corpora; report champion blunder rate + value calibration vs truth, by phase.
  DECIDES: plateau vs near-ceiling — reinterprets every null in §1. (Precedent: Haque.)
- **P1 — perfect-label rescoring + MCTS-Solver (days).** Lc0 recipe on our loop; label
  intervention but PERFECT labels, categorically unlike the two nulled approximate-label
  levers. Value-head accuracy is the documented payoff.
- **P2 — auxiliary dense heads (a week).** distance-margin + winner-path + plies-to-end
  heads, off-by-default knob, one A/B arm. (KataGo ablations; AZAL.)
- **P3 — one trajectory-diversity arm (cheap).** Temperature floor or forced playouts
  past ply 24.
- **P4 — size-invariant architecture (strategic).** Polygames-style heads; train/verify
  on solved boards; curriculum to 9×9. Highest lift, highest epistemic value.

## 5. Sources
- Wu, "Accelerating Self-Play Learning in Go" (KataGo), arXiv:1902.10565
- Slatton, "Solving the board game Quoridor" — https://grantslatton.com/solving-quoridor
- Drop, Rin, van der Velde, "Quoridor is PSPACE-Complete", arXiv:2605.22747
- "AlphaZero in Sparsely Rewarded Games: Limits and Auxiliary Supervision" (AZAL), arXiv:2607.08984
- Lc0, "TB Rescoring" — https://lczero.org/blog/2018/09/tb-rescoring/
- Haque, Müller et al., "On the Road to Perfection? Evaluating Leela Chess Zero Against Endgame Tablebases", ACG 2021
- Winands, Björnsson, Saito, "Monte-Carlo Tree Search Solver", CG 2008
- Cazenave et al., "Polygames: Improved Zero Learning", arXiv:2001.09832
- Anthony, Tian, Barber, "Thinking Fast and Slow with Deep Learning and Tree Search" (ExIt), NeurIPS 2017
- Glendenning, "Mastering Quoridor" (2005); Mertens, "A Quoridor-playing Agent" (2006)
- Danihelka et al., "Policy improvement by planning with Gumbel", ICLR 2022 (already in use)
