# Quoridor Zero AI Engine Plan

This design record covers the classical engine, learned search and evaluation for
the canonical 9×9 configuration. The 7×7 configuration provides rules parity
fixtures. The design used a 900 ms active-time allowance in paired strength
matches and considered a separate 15 s ceiling for interactive play.

## Executive decision

The project should follow a staged hybrid strategy:

1. Retain one authoritative, parameterized `normal-duel-v1` rules engine and
   prove that every in-repository consumer migrated to it agrees; all new AI
   work targets its canonical 9×9 profile.
2. Make games finite with an explicit threefold-repetition draw and a defensive
   ply cap.
3. Build a fast bitboard alpha-beta engine with a transposition table and an
   exact solver for positions in which both players have exhausted their
   walls.
4. Measure the classical engine on balanced openings with both side assignments.
5. Only then train a policy-and-value network with Gumbel AlphaZero-style
   self-play on canonical 9×9.
6. Choose the final browser search architecture from measured
   strength-per-millisecond, potentially distilling the learned model into the
   alpha-beta engine.

The engine needs to score defensive, prophylactic and tempo walls even when
they yield no immediate path-length gain. Move ordering can prioritize more
promising walls while retaining every legal action in a full-width search.
A rules-level draw gives cycles a defined value during search and training.

## Rules contract

Stage 0 should publish a versioned rules contract and fixtures before any fast
engine is written.

### Configuration

The pure engine accepts an explicit configuration rather than browser globals:

```text
rows, columns
starting position for A and B
goal row for A and B
initial wall stock for A and B
jump rule identifier
repetition threshold
ply cap
ruleset version
```

The canonical profile uses 9×9 with ten walls per side, A moving first.
The reference engine also supports a 7×7 compatibility profile.

### Position and game state

The position key contains:

```text
pawn A square
pawn B square
horizontal wall anchors
vertical wall anchors
remaining stock for A
remaining stock for B
side to move
rules/configuration identifier
```

Stock cannot be inferred from placed walls because wall ownership is not
part of the board position, and special modes can grant stock or inject/remove
walls. The full `GameState` additionally contains the repetition history/counts,
ply count, and terminal outcome/reason. These fields are serialized in corpora
even when they are excluded from the transposition position key.

Within `normal-duel-v1`, wall placement is irreversible, so repetition history
may be reset after every placement. This optimization is invalid for wall-destruction or
any future ruleset that can remove walls.

### Actions

For 9×9 `normal-duel-v1`, use the fixed 209-action encoding:

- `0..80`: pawn destination square
- `81..144`: horizontal wall anchor
- `145..208`: vertical wall anchor

A legal-action mask distinguishes legal actions from the full policy space.
Destination encoding is unambiguous because a pawn move has exactly one
resulting square. Smaller boards retain the same three contiguous action
classes with configuration-derived offsets as existing compatibility behavior.
Every ongoing normal-duel state must have at least one legal pawn action, so an
all-zero mask is an invariant violation.

The 209 actions intentionally do not encode wall destruction, random wall
drops, item pickup as a separate action, or team turns. Those rulesets
need distinct versioned action schemas.

### Wall legality

A wall is legal in `normal-duel-v1` only when:

1. its anchor and orientation are in bounds;
2. it does not overlap or cross an existing wall under current geometry rules;
3. both players retain a wall-only path to their goal rows.

For a path check, start from each pawn and test whether its goal row is
reachable through the remaining edges. Both pawns are traversable in this check.

### Terminal outcomes

The engine returns an outcome and an explicit reason:

```text
ongoing
A win: goal
B win: goal
draw: threefold repetition | ply cap
```

Adopt threefold repetition of the full position key. The search checks both
the actual game history and the current search path. Add a 200-ply cap for
canonical 9×9 as a defensive backstop, configurable for other variants.

Timeout, skipped-turn, disconnect, and forfeit results are typed external
adjudication events owned by the clock/client/server layer, not board-rule
outcomes inferred by the pure engine.

Superko is not recommended: making repeated positions illegal adds
history-dependent move legality, complicates transposition tables, and gives a
policy/value model a less natural state representation.

## Target architecture

```text
                      ┌─────────────────────┐
                      │ Versioned rules spec │
                      └──────────┬──────────┘
                                 │
                    ┌────────────▼────────────┐
                    │ Pure JS reference engine │
                    └──────┬───────────┬──────┘
                           │           │
             local client + bots   golden JSONL
                                       │
                            ┌──────────▼──────────┐
                            │ Rust native/WASM core│
                            └──────┬────────┬─────┘
                                   │        │
                              alpha-beta  self-play
                                   │        │
                              WASM search  policy/value net
                                   └────┬───┘
                                        │
                              measured hybrid target
```

The JavaScript reference supplies initial states, legal actions, transitions,
path queries, terminal evaluation, serialization and repetition tracking.

The Rust crate should compile to:

- a native library/binary for search, solving, self-play, and tournaments;
- WASM for the browser play site;
- deterministic corpus/perft tools used in CI.

## Delivery stages

### Stage 0 — Rules formalization and a single source of truth

**Work**

- Document the 1v1 permissive jump rule with positive and negative examples.
- Publish the canonical 9×9 `normal-duel-v1` scope and explicitly reject
  special-mode states.
- Add the threefold-repetition and ply-cap outcomes to the contract.
- Retain the pure, parameterized JavaScript engine and its existing
  compatibility profiles; all new AI work targets its canonical 9×9 profile.
- Add a headless Node harness.
- Generate deterministic JSONL trajectories containing configuration, state,
  legal action set, selected action, next state, and outcome.
- Add perft-style legal-node counts to depth 3–4 across curated and randomized
  positions.
**Exit gate**

- No independent `normal-duel-v1` move or wall-legality implementation remains
  among any migrated in-repository consumers.
- The local/PVC client produces the same legal moves and wall decisions for the
  golden corpus.
- Tests lock in permissive side exits, edge/corner jumps, wall intersection,
  malformed wall rejection, path preservation, stock accounting, non-empty
  action masks, terminal goals, repetition, and ply cap.
- Unsupported rulesets fail closed rather than silently using normal-duel
  semantics.
### Stage 1 — Rust core and parity

**Work**

- Encode horizontal and vertical 8×8 wall-anchor grids in two `u64` values for
  9×9.
- Precompute the board edges blocked by every wall anchor.
- Implement bit-parallel flood fill and shortest-distance maps.
- Implement fast apply/undo and full legal move generation.
- Use Zobrist hashing over pawns, walls, stock, side, and rules configuration.
- Canonicalize the left/right mirror symmetry for Duel; separately evaluate
  row-flip-plus-player-swap normalization only for configurations whose starts,
  goals, and rules prove it valid. Do not apply it to Classic.
- Check any wall-cut fast path against the breadth-first reachability search in
  `hasPath` in `js/normal-duel-engine.mjs` for both pawns.
- Replay every JavaScript golden trajectory and compare every legal action and
  transition.

**Exit gate**

- Bit-exact parity with the JavaScript corpus and identical perft counts.
- Sanitizer/property tests pass for randomized apply/undo sequences.
- Benchmarks demonstrate at least a 100× throughput improvement over the
  JavaScript reference on the agreed machine.

### Stage 2 — Strong classical search

**Work**

- Iterative deepening with a hard wall-clock deadline.
- Principal variation search and aspiration windows.
- A bounded transposition table with bound type, depth, score, and best action.
- A repetition-safe TT policy: include the necessary repetition context in the
  key or suppress reusable bounds at path-dependent nodes. Exact suites must
  run with a correctness mode that cannot reuse a history-invalid score.
- TT, killer, counter-move, and history ordering.
- Staged generation: pawn moves and highest-scored walls first, then the
  complete remaining wall set if no cutoff occurs.
- Evaluation v1:
  - shortest-path distance difference;
  - remaining stock difference;
  - side-to-move tempo/parity;
  - alternate-path robustness;
  - wall-chain and mobility features only when validated by ablation.
- Repetition-aware search.
- Exact evaluation when both players have zero walls.

Wall ordering must include:

- walls that delay the opponent;
- walls that defend the engine's route;
- extensions of existing chains;
- prophylactic walls near high-value opponent placements;
- legal zero-immediate-gain walls.

**Zero-wall oracle**

For a fixed wall layout with no stock remaining, solve the pawn-position graph
exactly, including the permissive jump and repetition-draw rules. Cache the
result by wall-layout hash. This makes zero-wall endgames exact and provides
ground truth for tests and future learning. Measure their frequency from real
replays before making product-performance claims about the oracle's hit rate.

**Exit gate**

- The historical target was a 66% observed win rate over at least 200 opening
  pairs (400 games) at 900 ms per move against an archived reference AI, not included.
  Scores against that opponent cannot be compared with the public baselines.
- Win rate is `wins / completed games after permitted pair reruns`; draws are
  not wins. The release bar is a paired-cluster 95% **score** interval over
  opening pairs, whose lower bound must exceed 50%; report its score rate as
  `(wins + 0.5 × draws) / games` and raw draw rate. A win-rate confidence
  interval is companion reporting only.
- A crash, illegal action, null/no-move result, or engine deadline failure by
  either agent counts as that agent's loss. Only predeclared external
  harness/hardware failures may void a game, in which case the entire opening
  pair is rerun and the void is reported.
- 100% agreement with exact reduced-position suites.
- No deadline overrun beyond a defined small tolerance in native or WASM builds.
- Full-width verification of all headline match results.
- Deterministic fixed-node/fixed-depth suites reproduce search regressions
  independently of wall-clock variance.

### Stage 3 — Local play

Compile search to WASM. The local board replays moves with the reference
engine, records game outcomes and reports the checkpoint, simulation budget,
network value and decision latency.

### Stage 4 — Gumbel AlphaZero self-play

**Model**

- 209-way masked policy head on 9×9 `normal-duel-v1`.
- Scalar value head with win/draw/loss targets.
- Input planes for both pawns, horizontal walls, vertical walls, remaining
  stock, and side to move.
- Optional shortest-path/distance planes may be tested as a declared inductive
  bias.
- Initial size target: 6–10 residual blocks with 64–96 channels.

**Training**

- Validate the complete loop on canonical 9×9, selecting Gumbel simulation
  counts by measured strength per budget only after deterministic replay,
  checkpoint promotion, and evaluation are reliable.
- Use the full legal-action mask from the authoritative engine.
- Gate checkpoints through paired-opening matches against alpha-beta rather
  than self-play Elo alone.

**Exit gate**

- The learned agent beats Stage 2 alpha-beta under the same canonical 900 ms
  active-time protocol per turn, with a statistically meaningful confidence
  interval.
- It retains 100% legality and passes the exact reduced-position suite.
- Adversarial wall-defense, corridor, tempo, and repetition probes show no
  regression against the classical baseline.

### Stage 5 — Hybrid deployment and truth track

Choose the final browser design through benchmarks:

- PUCT with the policy/value network;
- alpha-beta with a distilled small value network and policy-based ordering;
- an NNUE-style incrementally updated evaluation;
- classical alpha-beta on constrained devices and learned search elsewhere.

In parallel, expand exact truth data:

- all zero-wall positions encountered in evaluation;
- complete 3×3 and reduced 5×5 variants;
- proof-number search from selected tactical positions.

These are validation assets and exact engine components, not evidence that the
full game is solved.

## Evaluation protocol

### Agent ladder

1. Seeded uniform legal action
2. Shallow classical search (depth-1 reference)
3. Full-width alpha-beta
4. Alpha-beta plus the zero-wall oracle
5. Raw learned policy
6. Learned policy/value plus search, including earlier checkpoints

### Match design

A deterministic game can reduce a naïve head-to-head comparison to one bit.
Use a shared book of balanced positions after 4–6 opening plies. For each
opening, play a pair with the agents on opposite sides. Report:

- wins, losses, and draws;
- paired score difference;
- first-player and second-player splits;
- Elo estimate with confidence interval;
- average and percentile move time;
- nodes, completed depth, and wall/pawn action mix.

Inject random seeds for any ladder agent that uses randomness.

Use opening pairs as the statistical cluster when computing the 95% confidence
interval so the two side-swapped games are not treated as independent.
Draw at least 200 openings from a documented, versioned, seeded distribution of
legal balanced 4–6-ply positions; the interval's population claim is limited to
that distribution. Predeclare game count, opening generator/book,
invalid-run policy, and stopping rule; use SPRT or an equivalent sequential
gate for subsequent engine promotions.

Both agents are adjudicated by the same goal, repetition, and ply-cap rules.
Keep two non-binding diagnostic suites:

- exact solved positions, which require 100% value/action agreement;
- adversarial probes targeting wall defense, wall chains, corridor traps,
  tempo races, jump edge cases, and repetition.

## Testing and reproducibility

Every engine version and training run should record:

- rules-contract version;
- engine/model commit;
- configuration and action encoding version;
- random seed;
- time or simulation budget;
- opening-book version;
- hardware and relevant compiler/runtime versions.

CI should run, in increasing cost:

1. unit tests for move, wall, hashing, and terminal rules;
2. golden JSONL parity;
3. curated perft positions;
4. randomized apply/undo and symmetry properties;
5. exact-position agreement;
6. a short deterministic ladder smoke test;
7. native and WASM deadline/throughput benchmarks on scheduled runners.

## Risks and controls

| Risk | Control |
| --- | --- |
| Rules drift between UI, AI, native engine, trainer, | Single JS reference for in-repo consumers, golden trajectories, perft |
| Rule variants invalidate normal-duel assumptions | Version rulesets/action schemas; reject unsupported states; treat each variant as its own ruleset |
| New draw rule changes product behavior | Treat it as a visible rules change; verify local play, replay and agent adjudication together |
| Wall pruning hides strategically necessary moves | Order all walls; do not delete them in proof mode; re-run headline matches full-width |
| Deterministic matches exaggerate conclusions | Paired opening book, side swaps, confidence intervals, SPRT |
| Hand evaluation plateaus in wall-war positions | Feature ablation, adversarial suites, optional learned policy/value stage |
| ML effort expands without a product result | Make Stage 3 independently shippable; require a measured win over alpha-beta to proceed |
| AI scope drifts from canonical 9×9 | Reject new 7×7 AI implementation, tuning, benchmarking, self-play, training, truth-track, and release work; retain existing 7×7 material only as legacy compatibility |
| Search and UI disagree under deadlines | Engine-owned deadlines, immutable last-completed iteration, WASM integration tests |

## Practical strength versus proof

The intended claims must remain distinct:

- **Strong practical play:** Stage 2–3 should beat the shallow search reference, play zero-wall races exactly, and fit the browser budget.
- **Near-optimal practical play:** Stage 4–5 may produce a superhuman agent with
  no known exploit under the evaluation suite, but without a proof of optimality.
- **Provably optimal play:** Limit claims to exactly enumerated reduced
  configurations and zero-wall strata. Do not describe full 9×9 or full-stock
  7×7 as solved; the latter is a historical claim guard, not future AI scope.

Generalized Quoridor was proved PSPACE-complete in 2026
([Drop, Rin, and van der Velde](https://arxiv.org/abs/2605.22747);
[Carboni and Muscillo](https://arxiv.org/abs/2606.28931)). A reduced 5×5,
one-wall-per-player game has been solved by retrograde analysis
([Iwanaga et al.](https://www.alife-robotics.co.jp/members2022/icarob/data/html/data/OS/OS13/OS13-3.pdf)).
These results support using exact small configurations as test truth while
treating full-game strength as an empirical engineering objective.
