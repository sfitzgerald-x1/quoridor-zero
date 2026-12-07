# The distributed training loop

Historical design as of August 8, 2026. The distributed loop ran generation, training and measurement as separate stages. It accepted completed shards, recorded their outcomes, trained on a replay window, exported the next checkpoint and sampled the new targets. An example allocation used 60 shards × 20 games, 32 simulations and 4,000 training steps. Later campaigns used different settings.

## Bootstrap and exploration

Iteration zero used classical distillation. A schedule starting at 25% bootstrap held through iteration five, then decayed linearly for 25 iterations. On 60 shards this meant 15 bootstrap shards through iteration five, six at iteration 20 and none by iteration 30. A zero-label fraction above 60% raised a temporary floor, capped at 0.75, which halved on each subsequent iteration.

With visit temperature enabled, the worker sampled moves from visits raised to the inverse temperature for the first 24 absolute plies, then played the argmax. A separate comparison used uniform legal exploration with probability 0.15 throughout. The recorded training target remained the full search distribution in both cases. The engine rejected a request that combined the two exploration recipes.

## What counted as a completed iteration

- At least 90% of requested shards had to land before training. Game results came from finished workers. Counting processes had previously misreported the amount of usable data.
- The trainer read bootstrap and self-play data across recent iterations. Warm updates scaled with actual replay-window fill, from a floor of 300 steps to 1,200 at a full window. Before August 8, a missing learning-rate setting silently used the trainer default of 2e-3 in experiments intended to vary the rate.
- The iteration record included positions, outcomes, zero-label fraction, elapsed time, loss endpoints, policy KL and window fill. Mean legal moves, nonzero support, target entropy and the fraction of tied top targets distinguished good soft targets from a sequential-halving artifact. The broken targets still averaged 1.50 nats.
- The loop quarantined failed iterations and persisted halt state across restarts. Three consecutive unhealthy training updates stopped it. A milestone drop greater than 0.25, against a previous score of at least 0.30 with enough games, was a separate circuit breaker. Slow decay below that reference could escape detection.

The distributed loop passed each trained network forward. The local loop compares a candidate head to head with its incumbent. Early distributed runs supervised value solely with the terminal outcome and used current-network self-play throughout, leaving the value head vulnerable to drift. The subsequent experiments examined anchors, past checkpoints, search-derived labels and symmetry. [Approach](../APPROACH.md) · [Stabilizer experiments](../STABILIZERS.md)
