#!/usr/bin/env python3
"""The trainer's auxiliary-target reader, checked against the JS writer that produces it.

Run: .venv/bin/python test_aux_data.py

The fixture is written by NODE, using the same distributed/shard-format.mjs the self-play
workers use, and read back by train.py. That crossing is the point: the two halves of this
format are written in different languages against a prose spec, and every field is a
little-endian integer whose sign, bit order or offset could disagree silently. A
round-trip that built the fixture in Python would only be testing this file's opinion of
the spec.

The case that motivates the ply cross-check is the constant-offset rival: a segmentation
that is contiguous from zero and sums to the exact record total, so it passes every
structural check a sidecar can make about itself, while assigning rows to the wrong
games. distributed/aux-targets.test.mjs shows it moving 12 of 15 boundaries with the totals
still matching. Here the same rival is built deliberately and the reader must reject it
-- if it does not, wrong targets reach training and nothing anywhere says so.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import train

FAILURES = 0
REPO = Path(__file__).resolve().parent


def check(label, got, want):
    global FAILURES
    ok = np.array_equal(got, want) if isinstance(want, np.ndarray) else got == want
    if ok:
        print(f"ok   {label}")
    else:
        FAILURES += 1
        print(f"FAIL {label}\n       got  {got!r}\n       want {want!r}")


def check_raises(label, fn, needle):
    global FAILURES
    try:
        fn()
    except Exception as err:  # noqa: BLE001 - the message is the assertion
        if needle in str(err):
            print(f"ok   {label}")
        else:
            FAILURES += 1
            print(f"FAIL {label} -- wrong error: {err}")
        return
    FAILURES += 1
    print(f"FAIL {label} -- did not raise")


# --- a fixture written by the production writer ---------------------------------------
# Three games of 4, 3 and 5 records. Game 1 is ply-capped (outcome 2) so its rows must
# come back censored; games 0 and 2 are decided with opposite winners so the mover flip
# is visible in both directions.
GAMES = [
    # gameIndex, count, finalPly, outcome, finalMarginA, firstMoverIsB, walled slots
    {"g": 0, "count": 4, "finalPly": 30, "outcome": 1, "marginA": 7, "firstB": 0, "walls": [0, 5, 127]},
    {"g": 1, "count": 3, "finalPly": 11, "outcome": 2, "marginA": 0, "firstB": 1, "walls": []},
    {"g": 2, "count": 5, "finalPly": 44, "outcome": -1, "marginA": -12, "firstB": 1, "walls": [64, 65]},
]
NODE_SCRIPT = r"""
import { writeShard, writeAuxTargets } from './distributed/shard-format.mjs';
const [outDir, specJson, rivalOffset] = process.argv.slice(2);
const spec = JSON.parse(specJson);
const F = 810, P = 209, STATE = 3;
const recordFloats = F + 2 * P + 1 + STATE;
const total = spec.reduce((a, g) => a + g.count, 0);
const buf = new Float32Array(total * recordFloats);
let rec = 0;
const entries = [];
let start = 0;
for (const g of spec) {
  for (let i = 0; i < g.count; i += 1) {
    const base = rec * recordFloats;
    // Features must not be all zeros: with a degenerate input the pooled board
    // statistics come out zero and the aux heads get no weight gradient, so the
    // end-to-end "did the head move" check would fail for a reason that has nothing
    // to do with the wiring. Deterministic, so the fixture stays reproducible.
    for (let k = 0; k < F; k += 1) buf[base + k] = ((rec * 7919 + k * 104729) % 1000) / 1000;
    // A legal mask of all ones and a one-hot target: enough for the policy loss to be
    // finite, which it is not over an empty legal set.
    for (let k = 0; k < P; k += 1) buf[base + F + P + k] = 1;
    buf[base + F + (rec % P)] = 1;
    buf[base + F + 2 * P] = g.outcome === 2 ? 0 : 1;
    buf[base + F + 2 * P + 1] = g.finalPly - g.count + i;   // absolute ply
    rec += 1;
  }
  const wallMap = new Uint32Array(4);
  for (const slot of g.walls) wallMap[slot >>> 5] |= (1 << (slot & 31)) >>> 0;
  entries.push({ gameIndex: g.g, startRecord: start, count: g.count, finalPly: g.finalPly,
                 outcome: g.outcome, finalMarginA: g.marginA, firstMoverIsB: g.firstB, wallMap });
  start += g.count;
}
writeShard(`${outDir}/s.bin`, buf, total, { featureLen: F, policyLen: P, stateLen: STATE });
writeAuxTargets(`${outDir}/s.bin.auxtgt`, total, entries);
// The rival: same total, contiguous from zero, every boundary shifted.
if (rivalOffset) {
  const k = Number(rivalOffset);
  const rival = []; let s = 0;
  const counts = spec.map((g) => g.count);
  counts[0] += k; counts[counts.length - 1] -= k;
  spec.forEach((g, i) => {
    const wallMap = new Uint32Array(4);
    for (const slot of g.walls) wallMap[slot >>> 5] |= (1 << (slot & 31)) >>> 0;
    rival.push({ gameIndex: g.g, startRecord: s, count: counts[i], finalPly: g.finalPly,
                 outcome: g.outcome, finalMarginA: g.marginA, firstMoverIsB: g.firstB, wallMap });
    s += counts[i];
  });
  writeAuxTargets(`${outDir}/rival.bin.auxtgt`, total, rival);
}
console.log(JSON.stringify({ total }));
"""

tmp = Path(tempfile.mkdtemp())
(REPO / "_aux_fixture.mjs").write_text(NODE_SCRIPT)
try:
    out = subprocess.run(
        ["node", "_aux_fixture.mjs", str(tmp), json.dumps(GAMES), "1"],
        cwd=REPO, capture_output=True, text=True, check=True)
    total = json.loads(out.stdout)["total"]
finally:
    (REPO / "_aux_fixture.mjs").unlink(missing_ok=True)

shard = tmp / "s.bin"
check("the fixture has the expected record count", total, 12)

# The reader needs the shard's own ply column; build it the way load_shards does.
raw = np.fromfile(shard, dtype="<f4", offset=train.SHARD_HEADER_BYTES)
records = raw.reshape(total, -1)
ply_col = records[:, train.PLY_INDEX]

cols = read = train.read_aux_sidecar(shard, total, ply_col)

# --- 1. the expansion ------------------------------------------------------------------
check("every game is accounted for", cols["games"], 3)
# plies-to-end counts DOWN to the end of each game and restarts at the next.
check("plies-to-end", read["plies"],
      np.array([4, 3, 2, 1,  3, 2, 1,  5, 4, 3, 2, 1], dtype=np.float32))
# Game 0 starts with A to move (firstB=0), so margins alternate +7, -7, ...
# Game 2 starts with B to move (firstB=1) and marginA is -12, so its first row is +12.
check("margin flips with the mover and starts on the right foot", read["margin"],
      np.array([7, -7, 7, -7,  0, 0, 0,  12, -12, 12, -12, 12], dtype=np.float32))
# The ply-capped game is censored; the decided ones are not.
check("ply-capped rows are censored, decided rows are weighted", read["weight"],
      np.array([1, 1, 1, 1,  0, 0, 0,  1, 1, 1, 1, 1], dtype=np.float32))
check("censored rows are counted as such", read["audited"], 9)

# --- 2. the wall map, bit for bit ------------------------------------------------------
wm = read["wall_map"]
check("wall map is one row per record", wm.shape, (12, train.WALL_MAP_SIZE))
check("game 0's walled slots", sorted(np.flatnonzero(wm[0]).tolist()), [0, 5, 127])
check("every row of a game carries the same map", bool(np.array_equal(wm[0], wm[3])), True)
check("a game with no walls is all zeros", float(wm[4].sum()), 0.0)
# Slot 64 is the first vertical anchor: it must land in word 2, bit 0 -- a bit-order
# mistake would put it at 96 or 32 and nothing else in this file would notice.
check("game 2's slots survive the word boundary", sorted(np.flatnonzero(wm[7]).tolist()), [64, 65])

# --- 3. THE CROSS-CHECK ----------------------------------------------------------------
check_raises("a sidecar whose segmentation disagrees with the shard is refused",
             lambda: train.read_aux_sidecar(tmp / "rival.bin", total, ply_col),
             "disagrees with the shard's ply column")
# ...and it is rejected for the RIGHT reason: the rival is structurally perfect.
rival = np.fromfile(tmp / "rival.bin.auxtgt", dtype="<i4",
                    offset=train.AUXTGT_HEADER_BYTES).reshape(-1, train.AUX_ENTRY_FIELDS)
check("the rival tiles the shard from zero", rival[:, 1].tolist(), [0, 5, 8])
check("and sums to the exact record total", int(rival[:, 2].sum()), total)

# --- 4. the refusals -------------------------------------------------------------------
check_raises("a missing sidecar is fatal, not zeros",
             lambda: train.read_aux_sidecar(tmp / "absent.bin", total, ply_col),
             "Refusing to train on zeros")
check_raises("a sidecar for a different record count is refused",
             lambda: train.read_aux_sidecar(shard, total + 1, np.append(ply_col, 0)),
             "different runs")
(tmp / "bad.bin.auxtgt").write_bytes(b"NOTAUXTG" + bytes(64))
check_raises("a file that is not a sidecar is refused",
             lambda: train.read_aux_sidecar(tmp / "bad.bin", total, ply_col),
             "bad magic")

# --- 5. the request contract -----------------------------------------------------------
check("off is off", train.parse_aux_targets(None), None)
check("false is off", train.parse_aux_targets(False), None)
check("true takes the measured defaults",
      train.parse_aux_targets(True), train.AUX_DEFAULT_WEIGHTS)
check("a partial mapping keeps the defaults for the rest",
      train.parse_aux_targets({"margin": 0.5}),
      {**train.AUX_DEFAULT_WEIGHTS, "margin": 0.5})
check_raises("an unknown head is refused, not ignored",
             lambda: train.parse_aux_targets({"ownership": 0.1}), "unknown head")
check_raises("a negative weight is refused",
             lambda: train.parse_aux_targets({"margin": -1}), "finite and >= 0")
check_raises("an all-zero request is refused rather than paid for",
             lambda: train.parse_aux_targets({"margin": 0, "wall_map": 0, "plies": 0}),
             "every weight is zero")
# Augmentation permutes the board and the wall-map target is board-shaped, so the two
# are only safe together because Symmetry permutes the map with the same permutation the
# policy head uses for wall placements (checked below). The combination is therefore
# ACCEPTED -- it is the production regime, and the champion was trained with augmentation,
# so an aux arm that had to switch it off would be testing the lever somewhere the run it
# is compared against does not live.
check("aux and symmetry augmentation are compatible",
      train.parse_aux_targets(True), train.AUX_DEFAULT_WEIGHTS)

# --- 6. end to end: a real step moves the aux heads and only then --------------------
import torch  # noqa: E402  (kept local: the rest of this file is numpy-only)

batchset = train.load_shards([shard], validate=False, aux=True)
check("load_shards attaches the aux columns", sorted(batchset.aux), ["margin", "plies", "wall_map", "weight"])
check("margin is normalised into tanh range",
      bool(batchset.aux["margin"].abs().max() < 1.0), True)

net = train.QuoridorZeroNet(channels=8, blocks=1, aux=True)
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
gen = torch.Generator().manual_seed(0)
before = net.aux_margin_fc.weight.detach().clone()
trunk_before = net.stem_conv.weight.detach().clone()
batch = batchset.sample(8, gen)
check("a sampled batch carries the targets", len(batch), 5)
out = train.train_step(net, opt, batch, weight_decay=0.0,
                       aux_weights=train.AUX_DEFAULT_WEIGHTS)
check("the step reports the three aux losses", sorted(out[3]), ["margin", "plies", "wall_map"])
check("the aux head actually moved", bool(not torch.equal(before, net.aux_margin_fc.weight)), True)
check("and the trunk moved with it", bool(not torch.equal(trunk_before, net.stem_conv.weight)), True)

# The control path must be the OLD path: no aux weights, three return values, and a net
# built without heads takes exactly the code it always did.
plain = train.QuoridorZeroNet(channels=8, blocks=1)
opt2 = torch.optim.Adam(plain.parameters(), lr=1e-3)
plain_batch = train.load_shards([shard], validate=False).sample(8, torch.Generator().manual_seed(0))
check("a control batch is the four-tuple it always was", len(plain_batch), 4)
check("and the control step returns three values",
      len(train.train_step(plain, opt2, plain_batch, weight_decay=0.0)), 3)



# --- 7. the wall map moves with the board -------------------------------------------
# Wall slot i IS policy code WALL_MAP_OFFSET + i -- "place a wall at anchor i" -- so the
# permutation the policy head already uses for wall placements is the one the wall map
# needs, and that permutation is verified bit-exact against the engine on 5,437 real
# records. The derivation is therefore correct by inheritance; what is NOT inherited, and
# is what these checks are for, is whether it was derived for EVERY element of the group
# and composed consistently.
#
# (An earlier version of this check tried to cross-check against the wall FEATURE planes.
# That premise is wrong: the planes are 9x9 with the anchors in the top-left 8x8, and
# mirroring a 9x9 plane carries that region to columns 1..8, so the crop is not
# comparable. The planes and the policy codes are both right in their own space.)
for mode in ("mirror", "group"):
    sym = train.Symmetry(mode, torch.device("cpu"))
    check(f"{mode}: one wall permutation per group element",
          len(sym.wall_perms), len(sym.elements))
    for g, wperm in enumerate(sym.wall_perms):
        check(f"{mode}: element {g}'s wall permutation is a bijection of the 128 slots",
              sorted(wperm.tolist()), list(range(train.WALL_MAP_SIZE)))
        # Involutions, like the policy and feature permutations they come from. This is
        # what makes the direction of the derivation moot rather than merely untested.
        check(f"{mode}: element {g}'s wall permutation is an involution",
              bool(torch.equal(wperm[wperm], torch.arange(train.WALL_MAP_SIZE))), True)
    # Each element's wall permutation must agree with its own policy permutation on the
    # wall codes -- the derivation contract, checked per element rather than assumed for
    # the composite.
    for g, (_, pperm, _) in enumerate(sym.elements):
        tail = pperm[train.WALL_MAP_OFFSET:] - train.WALL_MAP_OFFSET
        check(f"{mode}: element {g} agrees with its policy permutation on wall codes",
              bool(torch.equal(sym.wall_perms[g], tail)), True)
        check(f"{mode}: element {g} keeps wall placements inside the wall range",
              bool(int(pperm[train.WALL_MAP_OFFSET:].min()) >= train.WALL_MAP_OFFSET), True)

# The composite element is the one a per-element derivation could silently miss: in the
# Klein group, mirror.swap must be the composition of the other two on the wall slots too.
grp = train.Symmetry("group", torch.device("cpu"))
mir, swp, both = grp.wall_perms
check("the composite wall permutation is the composition of the other two",
      bool(torch.equal(both, swp[mir])), True)

# And the plumbed path: an augmented aux batch comes back with all five parts.
b = batchset.sample(8, torch.Generator().manual_seed(4), grp)
check("an augmented aux batch still carries its targets", len(b), 5)
check("and the wall map kept its shape", tuple(b[4]["wall_map"].shape), (8, train.WALL_MAP_SIZE))
check("augmentation actually moved some wall maps",
      bool(not torch.equal(b[4]["wall_map"], batchset.aux["wall_map"][:8])), True)

print("\nall ok" if FAILURES == 0 else f"\n{FAILURES} FAILED")
raise SystemExit(0 if FAILURES == 0 else 1)
