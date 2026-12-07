# R1 execution plan — from merged guards to the first reanalysed student

2026-08-18. Companion to REANALYSE-PLAN.md, which stays authoritative for WHY
(the R0-R4 program, the post-mortem, the repetition/ply measurements). This
document gives the pre-registered R1 procedure and its amendments. Effective settings were read back from completed records.

## Already done (do not redo)

- R0 guards all merged: corpus-scale gate on /train AND the CLI (training#15),
  anchor rule + effect-size tripwire (engine PR #32), S6 epochs-into-runlog
  (training#17).
- Feature inversion merged (engine PR #33): `scripts/feature-inversion.mjs` +
  check suite. 1941/1941 bit-exact on a real shard; zero false refusals over
  5313 ongoing states; ~3.5 ms/record audit.
- The repetition/ply hazard measured and recorded (REANALYSE-PLAN.md, amended
  section): verifyRecord pins the POSITION, not the STATE; 7.9% of roots carry
  a wrong repetition count; fabricated window entries are reachable in-tree.

## Experimental decisions

| # | decision | detail |
|---|---|---|
| D1 | Repetition = option (a), ROOT-FRESH | Reset the synthesized root's repetition counts to `{root: 1}`. Threefold can then fire only on a genuine triple-repetition inside the search's own continuation — it can under-fire relative to the true game, never invent. If `validateState` refuses such a state (E1 probes this FIRST), the fallback is driver-level draw-blind adjudication (ignore threefold verdicts in-tree). Both implement (a); prefer root-fresh because a fully blind search can waste sims cycling. Record which shipped in the manifest as `repetitionRule`. |
| D2 | R1 sims = 512 | Production-consistent, so the existence proof isolates RELABELING from DEPTH. Depth is R3's question, asked only after R2 reads out. |
| D3 | Match the historical engine build and record the evaluator | The search must run the production wasm (staged engine identity recorded in the manifest, `engineBuild` convention). Net evaluation may be the GPU inference server or in-worker ONNX against `weights.bin` — whichever reuses the most reviewed machinery — RECORDED in the manifest. Eval-path float differences are measured noise (0/3000 argmax disagreements). |
| D4 | Corpus = the h2 window by the ORCHESTRATOR'S rule | Iterations 182-200 minus EXCLUDE. Iteration 199 is EXCLUDE-marked (`ok:false`, `games:0`), so the window is **720 shards, ~1.21M positions**, not 760/1.28M. Never a directory glob. Log the shard count and the exclusions by name at startup. |
| D5 | Search net and student seed = h2-iter-060 | `runs/h2/weights/iter-060/` — verified present 2026-08-18: `model.pt` (53.6 MB, carries the optimizer state), `weights.bin`, `weights.manifest.json`. |
| D6 | Student recipe | `/train`, warm-started from iter-060: steps 1200, batch 256, lr 2e-4 ⇒ ~0.25 epochs over ~1.21M positions — passes the 2.0 warm gate with 8x margin. `QZ_EPOCH_OVERRIDE_REASON` is BANNED for R1: if the gate refuses, the config is wrong; fix the config. |
| D7 | Anchoring | `--base h2-iter-060 --declare-parent` once (its own command; it plays nothing). The student's FIRST measured games are its anchor run vs base, 200 games @512. No student-vs-student comparison exists anywhere in R1. |
| D8 | z preserved byte-identical; rootValue is a SIDECAR | The main shard schema is unchanged (`features | pi' | legalMask | z`). Per-record root values go to `<shard>.rootvalue.f32` in record order, length-checked. Mind the Buffer `byteOffset` gotcha — copy `distill-verify.mjs`'s handling, NOT `distill-shards.mjs:67`'s. |
| D9 | Resource envelope | Six hours to relabel the full window. Estimate the time from a measured sample. |
| D10 | R2 follows automatically on a pass | If G-OUT reads "proceed", start R2 immediately — three value arms (z / rootValue / λ=0.5 blend) on the SAME corpus, identical recipe, all anchored to base. `QZ_SOFT_VALUE` plumbing lands with the build (E4) so R2 cannot be surprised by the z∈{-1,0,+1} refusal. |

## Mechanical gates

| gate | trips when | action |
|---|---|---|
| G-AUDIT | any record fails `verifyRecord` (bit-exact features + mask) during relabel | Halt the relabel. This would be the first inversion failure ever observed on production data — the highest-value possible finding. Diagnose before anything trains. NEVER skip records. |
| G-REVISIT | >2% of roots see the search contact a repetition-relevant root-window position in-horizon (the free counter) | Halt; ledger; pivot to the schema path (REANALYSE-PLAN option b). |
| G-LEGAL | pi' puts mass on an illegal action, or an output shard fails validation | Halt; the writer is wrong, not the data. |
| G-SCALE | the corpus-scale gate refuses the student train | Fix the config. Never override. |
| G-OUT | the anchored student result vs base | Apply the pre-registered outcome table below. This is R1's readout. |
| Caps | relabel exceeds 6h wall, or any infra incident exceeds 30 min | Stop, snapshot logs to the shared volume, ledger, reassess. |

## Pre-registered outcomes (written BEFORE launch; readings cannot be re-argued after)

Student r1-student-001 vs base h2-iter-060, 200 games @512, through the merged
anchor harness (which enforces the tripwire itself):

| observation | reading | pre-registered response |
|---|---|---|
| CI includes 0, or student above | Relabeled data at sane scale does not damage the net. **Existence proof PASSES.** | Start R2 immediately: z / rootValue / blend arms, same corpus, same recipe, all anchored (D10). |
| CI excludes 0 below, magnitude inside the tripwire | The recipe is suspect at sane scale — corpus size was NOT the whole distillation story. | STOP the training path. Run an LR probe (≤4 small arms) on the SAME relabeled corpus. Do NOT generate new corpora. |
| magnitude beyond the tripwire (~290) in EITHER direction | SUSPECTED_BREAKAGE per the harness. | Halt; audit the pipeline end-to-end before believing anything. |
| G-AUDIT or G-REVISIT tripped upstream | An assumption this plan rests on is falsified. | Ledger + diagnose; for G-REVISIT, pivot to schema (b). |

## AMENDED 2026-08-18 (build contact): four decisions met reality

The E1/E2 build measured the interfaces the plan reasoned about. Corrections
in place, originals above left intact:

- **D1: ROOT-FRESH shipped; the driver-blind fallback is NOT implementable.**
  The search runs entirely inside the wasm from a JSON state and no export
  lets the driver see or veto an in-tree threefold. Measured on the real
  shard: **97.01%** of records are already root-fresh (1-entry window,
  `historyStartPly === ply`), **0** are rebuildable as root-fresh at another
  ply, and **2.99%** (wall-free or rival-spent-nothing boards, where
  `validateState`'s window/ply arithmetic forbids a fresh window) keep their
  synthesized window and are COUNTED per record as `fabricatedWindowRoots`.
  A runtime assertion aborts if a structurally reachable root-only window is
  not actually produced.
- **G-REVISIT is narrower than the prose.** It counts in-horizon root
  revisits (leaf features bit-equal to the root — the count-1→2 step, which
  is observable). Contact with a FABRICATED window entry is not countable
  (`positionFromKey` is engine-private) and is reported separately as
  `fabricatedWindowCeiling`, so the gated rate measures what the search did
  rather than the corpus's shape.
- **D4's predicate is the EXCLUDE file, and the window is a RANGE.** The
  trainer tests `existsSync(iterDir/EXCLUDE)` — runlog-derived exclusion
  disagrees in both directions — and the window is a contiguous index range
  in which missing/empty/excluded iterations consume a slot. The corpus is
  therefore `--iteration 200 --window 19`. The orchestrator's
  fall-back-to-unfiltered-window-when-everything-is-excluded is deliberately
  NOT reproduced (here it would relabel data the loop judged bad); empty
  window = error, and legacy `.jsonl` shards are refused by name (G-FORMAT).
- **NEW LAUNCH BLOCKER, E2b: the engine does not expose pi'.**
  `PuctResult::improved_policy` is what self-play records, but no
  `#[wasm_bindgen]` accessor surfaces it — `NormalDuelSearch` exposes only
  `visitCounts()`, which under sequential halving is the SCHEDULE. The
  pipeline hard-refuses at startup (G-TARGET) naming the fix:
  `NormalDuelSearch.improvedPolicy()`, flat `(code, probability)` pairs.
  The escape hatch `QZ_REANALYSE_POLICY_TARGET=visit-counts` exists for
  PLUMBING runs only and stamps itself into the manifest. Engine PR in
  flight; nothing real launches before it merges and is staged.
- Fan-out had to assign a unique slice to each process and verify the union of its finished shards.

## REDIRECT 2026-08-19: the objective is strength on the board, efficiently

The new objective changed the order of the experiments.

**THE LOOP IS NOT A STRENGTH LEVER. Measured, from the runs' own timelines:**

| run | trajectory (poolElo) |
|---|---|
| h2 | 224 -> **239 at iter 60** (sd 15.4, 1100 games -- best ever) -> 223, 227, 215, 207, 180, 211 through iter 180 |
| d3 | 92 -> 135 at iter 105 -> 126, 122, 131, **71, 64, 103, 40.8 at iter 300** |
| g2 | 207, 212, 183, 211 (flat over 60) |
| h1 | 219, 227 (only 30 iterations) |

h2 peaked at iteration 60 and spent 140 further iterations going nowhere. d3
lost ~95 Elo from its peak. **Running a loop longer buys nothing** -- the
plateau is this project's original problem statement and is still unsolved.

**RETIRED, do not carry it forward:** the handoff's settled question "d3 tail
slope: +26.7 Elo per 100 iterations from iteration 45 onward". d3 ends at 40.8.
That slope was fitted on a window that decay has since overtaken. Anything
resting on it needs re-deriving.

**THE ONE MEASURED LEVER IS SEARCH DEPTH.** The repo's own sims ladder: ~85 Elo
per doubling (DISTILLATION-PLAN.md), and 512 -> 2048 is two doublings, the +241
Elo figure. That is a stronger AGENT bought with inference compute per move, not
a stronger net -- and compressing it into the cheap net is exactly what this
whole reanalyse program is for. The aim was right; the sequencing was not.

**CHANGES, effective now:**

1. **Relabel at 2048 sims, not 512.** R1 specced 512 to isolate relabeling from
   depth -- good attribution, wrong objective. Collapse R1 and R3 into ONE
   experiment against the known lever. A student that gains has had depth
   compressed into it, which is the win; one that does not has falsified the
   approach, which is what R1 alone would have told us anyway.
2. **Corpus ~300k positions, not ~1.2M.** Four times deeper at a quarter the
   positions is the SAME search compute, a quarter the generation cost, and
   1200 steps x 256 lands at **1.0 epoch** -- inside the corpus-scale gate with
   margin (limit 2 warm).
3. **Schema v2 stays.** It matters MORE at 2048: a deeper search contacts
   repetitions more often, not less. It is built, reviewed, and nearly merged.

**D2 is superseded** (sims 512 -> 2048); D4's window is superseded by the
generated v2 corpus at the smaller size; the G-OUT outcome table is unchanged
and still binding -- what it now reads out is depth-compression rather than
relabeling-in-isolation.

**Open question for local play:** raising play-time sims is +241 Elo available
today with no training at all, bounded only by the play box's latency budget.
That is the cheapest strength on the board this project has; everything in this
plan is still a bet.

## Work items, in order

- **E1 — interface probe (first, ~30 min).** Can `validateState` accept a
  root-fresh repetition state (counts reset to root-only over the minimal
  synthesized window)? Grep the validator BEFORE writing code. Outcome fixes
  D1's branch and is recorded in the manifest.
- **E2 — build `training/distributed/reanalyse.mjs`** (+ worker split if useful). Hard
  requirements, each carrying its own test:
  window by the orchestrator's rule incl. EXCLUDE (expect 720 shards; log
  count + exclusions); per record invert → `verifyRecord` → search @512 with
  iter-060 → write pi' + sidecar rootValue, z copied byte-identical;
  root-fresh counting per E1 + the revisit counter; standard shard writer,
  atomic tmp+rename, resumable at shard granularity; `reanalyse-manifest.json`
  (checkpoint, sims, repetitionRule, engineBuild, counters, per-shard record
  counts, source identity). The one-shard smoke also recorded the digests of feature inversion and its dependencies.
- **E3 — tests, mutation-verified.** Delete each guard → the suite must FAIL;
  verdict read via `grep -c '^FAIL ('` — never the first matching line — and
  every mutation confirmed applied before its result is believed (three false
  readings on 2026-08-18 came from exactly this). Cases: EXCLUDE honored; z
  byte-identity; pi' legality; sidecar length + byteOffset; resumability;
  revisit counter fires on a crafted cyclic position; G-AUDIT halts on a
  corrupted record.
- **E4 — plumb `QZ_SOFT_VALUE` end-to-end** as a per-request `/train` field
  (`softValue`), not an import-time global; refuses values outside [-1,1];
  off by default; tested. Separate small PR. This is R2's blocker, paid now.
- **E5–E6.** Verify one versioned engine and trainer, pin the checkpoint, and record the parent before evaluating the student.
- **E7 — LAUNCH** (next section).
- **E8 — student + readout.** Train per D6, export, anchor eval per D7,
  ledger + FOOTPRINT entry with the outcome-table row filled in. Corrections,
  if any, go dated and in place beside the original claim.
- **E9 — continue per the table.** A pass flows into R2 without a pause.

## SMOKE READOUT, 2026-08-19: G-REVISIT tripped at 7.573%; fleet halted; schema pivot taken

The one-shard smoke ran the full chain unfaked and came back CLEAN on every
fidelity gate: all 1941 records re-derived bit-exact (G-AUDIT silent), pi' from
the real `improvedPolicy()` accessor, z byte-identical, the model pin held
across 267,665 evaluator calls with zero retries, and the root-fresh census
reproduced E1 exactly (1883 fresh / 58 fabricated).

And the pre-registered exposure gate tripped, decisively:

| measured | value | threshold |
|---|---|---|
| G-REVISIT (search re-enters its own root in-horizon) | **7.573%** (147/1941) | 2% |
| ceiling on the unobservable fabricated-window half | 2.988% | — |

Read with the earlier state-fidelity measurement (repetition count wrong at
~7.9% of roots over 2503 states), and noting the two sets are correlated —
repetition-prone positions are BOTH — the overlap is unbounded without true
counts. The pre-registered action applies and was taken: **relabeling stopped before processing the full 720-shard corpus.** Training on a corpus whose
exposure gate tripped would be the walk-past-a-tripped-gate behaviour this
program bans.

**Pivot (REANALYSE-PLAN option b), now the program:** the shard schema carries
true ply + repetition state; a fresh ~1.2M-position window is generated from
FROZEN h2-iter-060 under the new schema (~3h at production rates; the server is
already serving); the SAME R1 recipe then runs on exact states — no synthesis,
and G-REVISIT becomes an assertion about real counts instead of a gate about
synthetic ones. The feature-inversion audit remains load-bearing as the
record-identity check; what changes is that the search state is carried, not
reconstructed.

Also measured for the rerun (L4): the worker is evaluator-bound — 5.69 ms/call,
full batches of three and 516 leaves/s per worker. At that rate the full
window would take ~19.4 h against the 6 h limit. The next smoke should test a
larger inference batch and measure throughput again before relabeling.

Smoke artifacts kept at `runs/h2-reanalyse-512-smoke/` as a hash-bound fixture.

## SHARD SCHEMA v2 — the design the pivot needs (written before implementing)

The search must start from the state the game was actually in. The features pin
the POSITION exactly (1941/1941, proved); `ply` and the repetition window are
what they cannot carry, and they are what the writer already holds. So carry
them. Nothing is synthesized, nothing is recovered.

**v2 record — the fixed part, appended so the v1 prefix is byte-identical:**

| field | width | semantics |
|---|---|---|
| `features` | 810 | unchanged |
| `policyTarget` | 209 | unchanged |
| `legalMask` | 209 | unchanged |
| `z` | 1 | unchanged |
| `ply` | 1 | TRUE absolute ply of this position, incl. the forced opening |
| `historyStartPly` | 1 | ply of the last wall placement (0 if none): the window's left edge |
| `windowLen` | 1 | distinct positions in this record's repetition window |

`recordFloats` 1229 → **1232**, `stateLen` 3. All three are integers under 2049
and exact in f32. `historyStartPly` is derivable (`ply + 1 - sum(counts)`) and is
stored anyway: the reader asserts the identity, which is a free check on the
writer. Header gains `uint32 stateLen` at byte 44 (reserved space, v1 reads 0)
and `version` 1 → 2. **Version is a function of the data**: `stateLen > 0` iff
`version == 2`; neither can be set without the other.

**Sidecar — the variable part.** `<shard>.bin.repwin`, one per shard. Deliberately
NOT `*.bin`: `shard-*.bin` globs and `endsWith('.bin')` filters exist in
shard readers and tests. Matching a sidecar would inflate the shard count.

```
0..7   magic "QZREPWIN"          16  uint32 recordCount   (== the shard's)
8      uint32 version = 1        20  uint32 entryCount
12     uint32 headerBytes = 32   24  uint32 entryFields = 2
                                 28  uint32 dtypeCode = 2 (uint32 LE)
32..   (recordCount+1) uint32 offsets, prefix sums in ENTRY units
then   entryCount * (uint32 compactKey, uint32 count), ascending key per record
```

`compactKey` is the engine's own `compact_key`: `squareA | squareB<<8 |
turnBit<<16`. That is sufficient because `validateState` REQUIRES every window
entry to share the root's walls and stock (`normal-duel-engine.mjs:445`) — a
window is delimited by wall placements, so pawns and turn are the whole of what
varies. The reader rebuilds each full `positionKey` by substituting the pair into
the root position it already recovered from the features. File length is checked
exactly (`32 + (recordCount+1)*4 + entryCount*8`), and
`offsets[i+1]-offsets[i] == windowLen[i]` cross-checks the sidecar against the
main record.

**Rejected: the move-history suffix.** It is strictly worse on both axes the
fork trades. It is not smaller — the window is the suffix deduplicated, so it
has at most as many entries — and it is not sufficient: an action code names
where a pawn LANDED, not where it came from, so a backward replay from the root
needs the from-squares too, and a forward replay needs the position at
`historyStartPly`, which is not in the record. It would then have to derive the
counts the window already states. The window is the thing the search consumes;
carrying anything else means computing it per record for no gain.

**What the Rust writer emits.** `SelfPlayGameState` already holds all of it:
`Game.ply`, `Game.window` (`RepetitionWindow`, reset on a wall / pushed on a
pawn move in `Game::play`). Added: `Game.history_start_ply`, maintained in the
same two lines. `complete_move` snapshots `(ply, history_start_ply, window)`
into `PendingPly` alongside the features it already snapshots — the state BEFORE
the played move, which is the state the search ran from. `finish()` flattens the
three floats onto each record and appends `(key, count)` pairs, sorted ascending
by key, to a batch-level `window` buffer exposed exactly like `record_meta`:
`record_window_ptr()` / `record_window_len()`. `RECORD_FLOATS` bumps; the layout
JSON gains `stateFields`, `windowFields`, `recordVersion`.

**No new key crosses the wire IN.** `SelfPlayOptionsDto` is `deny_unknown_fields`
and an unconditional new key bricks every older engine — the #16 postmortem's S1.
The engine therefore always emits the widest record it knows and
`normalDuelSelfPlayLayout()` is the whole contract; the JS worker reads
`stateFields` off it and writes v1 or v2 accordingly. Old JS + new engine fails
loudly at the existing layout assertion; new JS + old engine writes v1. Neither
combination can write a mis-shaped shard.

**Version dispatch, everywhere:** the header's `version` is read first and
decides the path. A v2-only field read against a v1 shard raises a NAMED error
(`ShardVersionError` in JS, `DataError` naming the field in Python) — never
`undefined`, never a garbage float, never a silent zero.

| reader | v1 shard | v2 shard |
|---|---|---|
| `train.py` | unchanged path | loads; stride from the header, `z` sliced at a FIXED index (not `[:, -1]`), state columns ignored, `bin/v2` printed |
| `reanalyse.mjs` | refuses: needs `--schema v1 --allow-synthesis` | default; exact-state path, no `synthesizeState` |
| `shardstat.mjs` | unchanged | stride already header-derived; reports the version |
| `shard-format.mjs` | `readShardHeader` → `stateLen: 0` | `stateLen: 3`; `writeShard` emits v2 iff `stateLen > 0` |
| `batched-selfplay.mjs` | writes v1 against a pre-v2 engine | writes v2 + `.repwin` against a v2 engine |

**`reanalyse.mjs` on v2.** Build the state directly from `(position from
features, ply, historyStartPly, window)`, let `validateState` judge it, then keep
the audit that made v1 auditable: `encodeState(state)` must bit-equal the stored
features and `legalMaskFloat(state)` must bit-equal the stored mask. That is free
(the search needs the state anyway) and it pins the WRITER — a shard whose
carried state does not encode to its own features is refused, not relabelled.
G-REVISIT stops being a gate and becomes a counter: a root whose true count is 2
is now handled exactly, so the pipeline instead reports, per shard,
`synthesisWouldHaveBeenWrong` — records where the state `synthesizeState` WOULD
have produced disagrees with the true one (wrong root count, fabricated window
entry, or refusal). That number is the pivot's own validation and it is printed
whether or not anyone asks.

### AMENDED 2026-08-19 (build contact): five things the design met

Originals above left intact.

- **The counterfactual has a first reading: 39.4%.** 41 of 104 records, on a
  corpus generated by the v2 engine itself and relabelled through the v2 path.
  That is the fraction of roots the OLD path would have handed the search as a
  different state than the game was in — measured against the truth rather than
  inferred from the search's behaviour, which is what the 7.573% gate could do.
  Small corpus, deterministic mock evaluator; the fleet's number is the one to
  quote.
- **`SelfPlayOptionsDto` on the PUBLIC engine's main is NOT
  `deny_unknown_fields`,** and has no `rootMode`/`dirichletEpsilon` either — the
  #16 postmortem's `lib.rs:392` is a build from a different branch, and the
  public engine is behind the cluster's on the wasm boundary. The design's rule
  ("nothing new crosses the wire inward") is unchanged and is now the safer half
  of a discrepancy rather than a response to a known DTO: against main an unknown
  key would be silently IGNORED, which is worse than a refusal.
- **The v1 test corpus now asks for the synthesis path by name.** The reanalyse
  suite's fixtures are cut from a real production shard, which is v1, so 27 of
  its 28 sections pass `--schema v1 --allow-synthesis`. That is the flag working;
  it is also the largest single diff in the suite and worth expecting.
- **Reanalyse OUTPUT stays v2.** The state columns ride through untouched and the
  sidecar is copied beside them. R2's three value arms run on exactly these
  shards, and a relabelled corpus that dropped the carried state would put them
  back on synthesis without anyone choosing it.
- **Generate the 680 shards in waves.** A PUCT shard used about 0.18 CPU core.
  Size concurrency to available CPU and preserve the full corpus for training.

## Historical launch sequence

Run one shard and verify repetition semantics, engine digest, unchanged z and legal policy mass. Only then fan out the frozen window, train one student at the calibrated dose, export it and play the pre-registered 200-game match against its parent.
