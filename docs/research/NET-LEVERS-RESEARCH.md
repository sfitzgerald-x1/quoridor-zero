# NET-LEVERS-RESEARCH — improving the net without distilling more search

Written 2026-09-07, after the search-conditions campaign closed. Companion to
`SEARCH-ELO-RESEARCH.md`, whose §4 ranking predates the campaign verdict and is superseded
where the two disagree.

## 0. The answer in one paragraph

Every lever that changed *how self-play searches* is null or negative against the production
recipe (512 sims, width 6) on the corrected instrument: width 24 = +4.4 / 0.0, playout cap =
+15.3 / −2.0, 4096 sims at width 12 = **−20.4 [−37, −4]**. Meanwhile the loop reproduces its
seed: four fixed-engine arms warm-started from pool-085 land within ±25 of it at iteration 30,
and 135 more iterations of the champion recipe bought +1.2. The net is converged on this data
and this architecture. The literature has four cheap levers that attack exactly that, none of
which touches the search: **(A)** escape the warm-start basin (primacy bias: reset heads or
start from scratch, keep the data), **(B)** train the value head by classification instead of
tanh-MSE, **(C)** rescore game outcomes backward from the exact zero-wall solver, and **(D)**
give the trunk global pooling. Behind them: **(E)** a bigger net trained to convergence, which
the size law says is worth ~+50 Elo per doubling *in exactly this regime*, with one hazard that
(C) is the remedy for. Run (A) first; it is the control every other arm needs.

## 1. What the campaign established that constrains the options

| fact | measured | consequence |
|---|---|---|
| search-condition levers null/negative | READ 14–16, corrected instrument | stop tuning the target generator |
| the loop reproduces its seed | 4 arms within ±25 of 085 at 30 | the net is anchored, not learning |
| 135 more iterations = +1.2 (under +20 by the RECORD table's figures) | h2 | converged on this data + architecture |
| value has no teacher better than z | bottleneck ranking §1 | value-side levers first |
| tree search at play = +912 | Q-HEAD-PLAN §12 | the net is far below net+search: capacity or labels, not data volume |
| solver fires on 25% of moves | endgame-solver-in-search test | a quarter of every game has an exact value the labels ignore |
| single-position reads manufacture confident wrong answers | READ 15 | every arm below reads on the corrected instrument, head to head, both control replicates |

Architecture as it stands (`model.py`, `js/normal-duel-nn-encoding.mjs`): 15 residual blocks ×
128 channels ≈ 4.4M trunk parameters, BatchNorm, **no global pooling in the trunk**, value head
pools (mean/max/std, KataGo-style), scalar tanh value on MSE against z, 10 input planes
*including* wall-aware shortest-path distances for both players, aux heads (margin, wall map,
plies) present but only ever read on the defective engine. Training: 1,280 games/iteration,
window 15, dose 0.024, warm-started from 085 with Adam moments and LR-schedule progress
carried; self-play is pure current-net-vs-itself (one inference URL serves both seats).

## 2. Ranked — not search distillation

Ranking = (mechanism measured HERE) × (literature evidence at small budget) ÷ cost. Every arm
runs on the tree instrument with the book and batching stamped in the artifact, head to head
against both control replicates, judged at iteration 30.

### Tier 1 — cheap, directly indicated

**A. Escape the warm-start basin: from-scratch control, and heads-reset warm start.**
*Here:* every arm since August was warm-started from the same champion with optimizer state and
LR progress inherited, and every one of them landed on the champion. That is the signature
Nikishin et al. name *primacy bias*: an agent overfit to early experience "is unable to leverage
its new experience," and the data it collects is fine — a freshly initialised net trained on the
overfit agent's own buffer learns quickly (their Fig. 2). Their remedy is to periodically
re-initialise the last layers while keeping the buffer (SPR on Atari-100k: IQM 0.380 → 0.478;
SAC on DMC: 501 → 656), and they note high replay ratios make the bias worse.
*Arms:* (i) from scratch on the fixed engine with augmentation — never run (the from-scratch
attractor numbers predate both); (ii) warm start from 085 with policy and value heads
re-initialised and Adam reset, trunk kept. *Cost:* flags. *Kill:* neither beats the warm-started
control at 30. *Why first:* it is also the pre-registered rule for recipe variants, and it is the
control that decides whether B–E are measured against a moving or a stuck baseline.

**B. Categorical value head (HL-Gauss), replacing tanh-MSE.**
*Here:* the value head's only teacher is a ±1 outcome that is a coin flip relative to truth over
most of the wall phase; MSE on a saturating tanh gives vanishing gradient exactly where the
target is most informative. *Literature:* Farebrother et al. (ICML 2024) — training value
functions by classification with cross-entropy "yields substantial improvements in scalability
at little-to-no cost," with the gain attributed to robustness to "noisy targets and
non-stationarity," which is the self-play situation precisely; their chess-without-search result
is the closest analogue. HL-Gauss spreads the target over neighbouring bins, a label smoothing
that respects ordinality. *Cost:* a 2-layer head over K bins (e.g. 51 over [−1, 1]), a loss line,
and the exporters take the expectation so serving is unchanged. *Kill:* value |err| vs the A1
oracle unchanged, or Elo ≤ control. *Interaction:* pairs naturally with C (solved positions
become one-hot targets).

**C. Rescore z backward from the exact zero-wall solver.**
*Here:* the solver is merged (engine PR  #37) and *in search* it bought 0.0 Elo because the net
already plays those positions adequately. As a *label* it is a different object: a quarter of
every game is played in positions with an exact value that the training target ignores, and z
in a race position that was already decided is noise about who blundered later, not about the
position. *Literature:* Leela Chess Zero's tablebase rescoring (Test30 onward): run self-play
normally, then rewrite the outcome of every ply from the first solved position backward as that
position's exact value; when the mover blunders inside solved territory, only that losing
sub-sequence is rescored. *Not search distillation:* the teacher is the game's truth, not a
deeper tree. *Cost:* one pass in the shard writer with the solver in the loop; no model change.
*Kill:* value loss on solved positions unchanged, or Elo ≤ control. *Also the remedy for E's
hazard* (see below).

**D. Global pooling in the trunk.**
*Here:* `model.py` argues "depth is BFS iterations" — the trunk spends its 15 blocks propagating
path information across the board. Race tempo, wall stock and who-is-ahead are board-level
quantities; the value head can see them because it pools, but no residual block can condition
its *local* features on them. *Literature:* KataGo's ablation puts removing global pooling at
1.60× slower to a given strength — the second-largest single component after ownership targets —
and it is implemented in only "two or three" blocks: per-channel mean, mean scaled by board
width, and max, through BN/ReLU/FC, added back as per-channel biases. *Cost:* ~100 lines and an
exporter change; parameter count barely moves. *Kill:* matched-compute A/B ≤ 0 at 30.

### Tier 2 — moderate cost, literature-backed

**E. A bigger net, trained to convergence, with C on.**
*Here:* the one capacity test was cold and one epoch — uninformative. What has changed is that
the net is now demonstrably converged on its data, which is the regime the size law governs.
*Literature:* Neumann & Gros (ESANN 2022): at convergence Elo scales with log(parameters)
across games, with a universal match-outcome law P = 1 / (1 + (n_B/n_A)^γ), γ ≈ 0.35–0.65. At
γ ≈ 0.45 that is **≈ +54 Elo for 2× parameters, ≈ +108 for 4×**, "provided training is not
bottlenecked by other factors." *Hazard:* the same group's follow-up finds *inverse* scaling in
Oware and Checkers — games whose trees converge into frequent, trivial late-game states; large
nets spend capacity fitting those and forget openings ("target non-stationarity … dormant
neurons"). Quoridor's zero-wall race phase is that structure exactly, and it is the 25% of
moves C rescores. Run E with C on, and watch early-game loss separately. *Cost:* 2–4× train
compute; serving latency on the site (already over the 4 s budget at 4096) — deploy at fewer
sims or accept. *Kill:* matched-iteration A/B ≤ 0 on the tree instrument.

**F. Past-checkpoint opponents in training self-play.**
*Here:* self-play is pure; non-transitivity has been observed twice (via-085 vs direct reads
disagreeing in sign). *Literature:* the 2026 Tablut reproduction cured "catastrophic forgetting"
with buffer 8 → 16 iterations, C4 augmentation and 25% of games against randomly sampled past
checkpoints (cumulative, not isolated); AlphaStar's PFSP is the stronger form. *Cost:*
per-side model routing in `batched-selfplay.mjs` — `ab-match.mjs` already has it. *Kill:* ≤
control at 30. *Note:* run after A; forgetting and primacy bias present identically at the
Elo level and A is the cheaper test.

**G. Auxiliary targets, re-read on the fixed engine.**
Closed at −29 on defective targets; that is not a read. KataGo: ownership + score targets 1.65×,
opponent-move policy target 1.30×. The margin/wall-map/plies heads exist behind a flag. *Cost:*
one arm. *Kill:* ≤ control at 30.

**H. Replay window × 2, replay ratio unchanged or lower.**
Tablut's buffer doubling; primacy bias worsens with replay ratio. Dose is already low (0.024),
so this is a window change only. *Cost:* env. *Kill:* ≤ control.

### Tier 3 — conditional or under-evidenced

- **Frequency-informed curriculum** — the inverse-scaling paper's suggested remedy, not
  demonstrated. Only if E shows early-game loss rising.
- **Value-label ensembling across branched variations** (Cheng et al., NeurIPS 2025) — branch
  self-play from high-uncertainty positions into runner-up MCTS moves and average the outcomes
  as the value label. Directly aimed at value-label variance; the numerical result
  was unavailable, so the method remains unranked.
- **`value_mix` (z blended with the searched root value)** — engine side merged in #38. It is a
  search-derived teacher and therefore outside this document's brief; kept for completeness
  because it attacks the same value bottleneck as B and C from the other side.
- **Transformers / attention hybrids** — closed at this parameter count (SEARCH-ELO §5).

## 3. Recommended sequence

1. **A** — both arms, now. Free, and it is the baseline for everything below.
2. **B, C, D** — three single-lever arms against A's winner, in parallel on the tree instrument.
   C changes labels only, B changes the head only, D changes the trunk only; they compose.
3. **E** with C on, sized from B/C/D's result; the size law's +54/+108 is the prior, the
   inverse-scaling hazard the pre-registered failure mode.
4. **F, G, H** as the second wave, each one lever on the then-current recipe.

Pre-register each arm's read: 512 pairs, book 200, batch 64, both control replicates, iteration
30, and the stamps checked in the artifact before the number is believed.

## 4. Sources

- Wu, "Accelerating Self-Play Learning in Go" (KataGo), arXiv:1902.10565 — Table 2 ablation:
  global pooling 1.60×, ownership/score 1.65×, aux policy 1.30×, playout cap 1.37×.
- Farebrother et al., "Stop Regressing: Training Value Functions via Classification for
  Scalable Deep RL", ICML 2024, arXiv:2403.03950.
- Neumann & Gros, "Size Scaling in Self-Play Reinforcement Learning", ESANN 2022.
- Neumann & Gros, "AlphaZero Neural Scaling and Zipf's Law", arXiv:2412.11979 — inverse scaling
  in converging game trees.
- Nikishin et al., "The Primacy Bias in Deep Reinforcement Learning", ICML 2022 (PMLR 162).
- Veedrac, "Leela Chess — Test40, Test50, and beyond" — tablebase rescoring as introduced in Test30.
- "Reproducing AlphaZero on Tablut", arXiv:2604.05476 — buffer, C4, 25% past checkpoints.
- Cheng et al., "Uncertainty-Guided Exploration for Efficient AlphaZero Training", NeurIPS 2025
  (OpenReview 3q6lJTN45T) — abstract only.
- Quoridor-specific AlphaZero work found (UoA thesis, AlphaQuoridor): 25-sim student projects
  scored against random and greedy bots; nothing transferable.
