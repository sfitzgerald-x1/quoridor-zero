# Early search and training history

This account covers the first 9×9 network and the August 1–2, 2026 experiments. The eight-plane encoder, flat policy head and timings below belong to that early network. The released checkpoint uses a ten-plane encoder and convolutional policy head.

## The encoder had to agree with the action codes

The first design mirrored the board when B was to move. Engine action codes always used absolute coordinates. In one mirrored pair the input tensors were identical while 20 of 209 legal-mask entries differed. Advancing one square required code 58 in one state and 22 in the other. A network could never learn both labels from the same input.

PR #18 kept absolute board coordinates and encoded the mover explicitly. Its eight planes represented the two pawns, horizontal and vertical walls, both stocks, goal proximity and side to move. The 9×9 policy had 81 pawn destinations and two sets of 64 wall anchors. PR #19 added seeded Gumbel root selection with sequential halving, per-ply features and visits, and a terminal value from the mover’s perspective. Replaying the generated actions found no illegal moves.

The first practical tower had six residual blocks of width 64, 1,034,818 parameters and a 71.7 MFLOP forward pass. A scalar JS forward measured 26.9 ms. Its logits agreed with PyTorch within 2.146 × 10⁻⁶. Under an 800 ms working budget this allowed roughly 29 evaluations. Wider prototypes traded too many evaluations for capacity.

## An apparently successful value fit

On August 1, the run generated 1,200 games and 58,217 positions in 1,110 seconds. Mean length was 48.5 plies. The untrained policy shuffled into threefold repetition: 1,131 games drew and 69 ended decisively. Of the position labels, 2,951 were −1, 52,265 were zero and 3,001 were +1. A value loss of 0.02 rewarded predicting zero almost everywhere.

The classical alpha-beta engine supplied a bootstrap. It labeled the best action at every state actually reached, including positions reached after an exploratory move. On the historical 200-opening book, 2,000 games yielded 117,208 positions at 8,531 games/hour. Draws fell to 2.8% and zero labels to 2.9%. Four thousand steps at batch 256 took 55 s on MPS. Policy loss fell from 3.2496 to 0.4937 and value loss from 0.9762 to 0.1579.

The trained clone with 16-simulation, depth-one Gumbel search still lost **0–24** to the 50,000-node classical engine on 12 paired openings. PR #22 added an alternating-player PUCT tree. It reached depths 3, 6 and 10 at 16, 32 and 64 simulations. At 32 simulations it scored **1–23** on the same screen. This established the size of the deficit. The contemporary interpretation attributed it to training scale. Later target and evaluation audits qualified that diagnosis.

### Measuring the cost of a game

The early scalar convolution estimate allowed 20 evaluations in 800 ms for six blocks at width 64. Ten blocks at width 64 allowed 12. Six blocks at width 96 allowed eight, and ten blocks at width 96 allowed four. The actual 6×64 runtime improved on that estimate. The flat policy layer held 52% of the weights and accounted for about 1.5% of the arithmetic.

| Measured phase | CPU | GPU |
|---|---:|---:|
| Network time for a 32-simulation move, batched | 19 ms | 0.3 ms |
| Training step, batch 256 | 587 ms | 10.6 ms |
| 4,000 training steps | 39 min | 0.7 min |

The same move spent 861 ms in scalar JS inference and roughly 317 ms in engine and tree work. One parallel CPU collection produced 600 games in 6 min 17 s. Those measurements motivated moving search into Rust and batching evaluations while keeping gradient updates on a GPU.

## The one-hot target bug

One generation path computed a search distribution and wrote only its winning action. Target entropy was **0.0000**. A net could fit yesterday’s search argmax, become more confident in it and generate equally narrow labels. The run stayed flat for 114 iterations. Misaligned data and wall-blind distance were examined first: replaying 3,034 records reproduced value MSE 0.0824 against 0.0798 reported and policy cross-entropy 0.4880 against 0.4889. The value head agreed with the sign of its own outcome label 98% of the time.

| Setting | Before | After |
|---|---|---|
| Policy supervision | One-hot argmax | Full visits, observed entropy 1.48–1.55 nats |
| Replay | ~66k positions from the current iteration, ~15 epochs | Five iterations, growing to ~330k positions, ~3 epochs |
| Simulations / considered moves | 32 / 12 | 128 / 16 |
| Diagnostics | Losses alone | Per-shard target entropy and outcome counts |

The first corrected iteration took policy loss from 2.8767 to 1.4243 and value loss from 0.9334 to 0.1966. The entropy of a soft label sets the floor for cross-entropy. Comparing the new loss to the old one-hot floor would have favored the bug. Later work found a second problem in the sequential-halving visit ladder and introduced completed-Q policy targets. [Approach and target diagnosis](APPROACH.md)

## Rust self-play and exact parity

Rust kept the search tree and board in one process and handed one leaf per concurrent game to a batched evaluator. Each game still had at most one outstanding leaf. For 128 simulations and eight games on one core, a shard fell from **416.3 s to 59.3 s**. End-to-end iteration time fell from roughly 973 s to 226 s. Legal-action generation fell from 2,160,700 ns to 2,104 ns and encoding from 381,000 ns to 167 ns.

A proposed wall can disconnect a pawn only if it cuts its existing shortest path. Testing the two paths once allowed 82.5% of wall candidates to bypass another path search, reducing roughly 256 reachability checks per node to 31. ONNX batching alone at one inference thread measured 0.95× at batch 32. The speedup came primarily from the search and rules work.

The encoder matched 388,800 of 388,800 float bit patterns. Legal actions matched on 600 states plus 2,500 property cases. Across 220 states × six search settings, the implementations agreed on visits, action, simulation count and the bits of the backed-up root value. The drivers wrote byte-identical records with real weights. This caught three defects that aggregate win rates missed: a different mapping from random words to exploration, a ply cap counted from the opening rather than from the game start, and a truncated game recorded as a rules draw.

Counting workers after collection hid completed data. A worker could finish multiple shards, so a worker count compared with a target of 152 shards incorrectly rejected iterations 102 and 103. They had actually produced 65,807 and 66,116 positions. Counting completed shard files fixed the gate. A second defect sent inference settings to training, leaving self-play on the scalar JS fallback. After the fixes, iterations took 263–282 seconds.

## Choosing a yardstick

A 200-node classical search supplied a shallow opponent after the earliest models beat uniform random but failed to beat the classical engine. At iteration 25, a larger 12-game sample scored 95.83% against random and 0% against both depth one and 50,000-node search. Matches against earlier checkpoints eventually supplied a reference that moved through the middle of the range.

A separate classical-engine screen illustrates the sample-size problem. The 24-game estimate was 62.5%. The 400-game paired result was 59.00% (95% interval 54.35–63.65%), short of the 66% target. Although A won 65.5% and B 52.5%, the candidate’s advantage over the reference was 18 percentage points on **each** side. The opening distribution favored A.

Four classical changes failed screening. Reordering wall candidates changed zero of nine reversal choices and static leaves by about 0.00%. A route-fragility feature improved one choice, worsened five and lost 324 points under the independent deeper evaluation. Late-move reductions improved a depth probe but dropped from 15–9 to 10–14 in games. Larger transposition tables and different aspiration windows had little leverage when 90–96% of the node budget went to static leaves. A cheap probe identified mechanisms; paired games decided strength.

The promotion harness once gave a checkpoint a 4–0 sweep entirely on node-budget forfeits. A missing reference budget had silently defaulted to the candidate’s simulation count. The corrected harness required an explicit usable budget, rejected opponent forfeits and required the candidate to win as both sides. PR #23 added a test in which an opponent really forfeited. Other mutation checks erased a subtree, dropped a residual connection and transposed the flattened policy. Detecting the subtree regression required witnessing positions in the engine beyond the first ply.

The 5-million-node reference also had limits. At 500,000 nodes a wall scored 56–152 points better on seven of nine reversal positions. On the other two the shallower pawn move was better. An exploratory repetition-safe transposition-table change went 14–10 against a predeclared 16–8 screen and was set aside.

For one late-game replay at a 512 MiB limit, a single long-lived candidate process forfeited on decision 35 after 592,025,766 cumulative nodes. Recycling it each decision completed a goal win in 36 decisions and 589,062,513 nodes. Cold starts averaged 95.6 ms and peaked at 285.5 ms. The longest charged turn took 13,974 ms under the 15,000 ms ceiling.
