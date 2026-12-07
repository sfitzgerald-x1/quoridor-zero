"""Quoridor Zero Stage 4 training step + CLI.

Data contract, identical in both shard formats:

  features      810 floats = 10 * 81, plane-major then row-major
  policyTarget  209 floats summing to 1
  legalMask     209 entries of 0/1
  z             -1, 0 or +1  (side-to-move perspective)

Loading validates all of the above, including that `policyTarget` is zero
wherever `legalMask` is zero, and raises rather than training on corrupt data.

Two on-disk formats, dispatched by extension:

  .bin    the binary shard format written by `distributed/shard-format.mjs`: a
          64-byte header plus a flat float32 array, 1229 floats per record.
          Loading is `np.fromfile` + reshape.
  .jsonl  the legacy text format. Kept because a replay window spans several
          iterations, so the trainer sees BOTH formats during the transition
          and must not orphan shards written before the cutover.

JSON parsing was 73.4s of a 175s training phase (481,521 records) and existed
only to undo a float32 -> decimal-text conversion the writer never needed to do.

Usage:
  train.py --data shard-0000.bin [more shards ...] --steps 1000
  train.py --data-list shards.txt --steps 1000   # one path per line
  train.py --synthetic 4096 --steps 200          # SYNTHETIC: teaches nothing real
  train.py --bench
  train.py --overfit --steps 400
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import struct
import time as _time
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from model import (
    DEFAULT_BLOCKS,
    architecture_from_state,
    DEFAULT_CHANNELS,
    FEATURE_LEN,
    INPUT_PLANES,
    BOARD_COLS,
    BOARD_ROWS,
    POLICY_SIZE,
    PLANE_NAMES,
    MARGIN_TANH_SCALE,
    PLIES_SCALE,
    WALL_MAP_OFFSET,
    WALL_MAP_SIZE,
    QuoridorZeroNet,
    aux_losses,
    l2_penalty,
    load_optimizer_by_name,
    load_optimizer_with_aux,
    load_state_dict_with_aux,
    pick_device,
    categorical_value_loss,
    masked_log_softmax,
    policy_value_loss,
    target_entropy,
)

SUM_TOL = 1e-3
PROB_TOL = 1e-6


class DataError(ValueError):
    """Corrupt self-play record. Always fatal — never train around it."""


SYMMETRY_PERMS_PATH = Path(__file__).resolve().parent / "distributed" / "symmetry-perms.json"
SYMMETRY_CHOICES = ("mirror", "group")


class Symmetry:
    """Exact symmetries of the encoding, applied per sample at batch time.

    Quoridor Zero is left-right symmetric, and (with the mover-relative channels this
    encoding uses) rotating the board 180 degrees and swapping the players is a
    symmetry too. The net is NOT equivariant to either: measured 2026-08-22 on the
    base checkpoint, mean |v(x) - v(mirror x)| = 0.29 and a policy symmetry-KL of
    0.53 -- the same size as its residual KL to its own targets. The truth is exactly
    symmetric, so all of that is error, and a 4-fold symmetry average at inference
    took held-out value MSE from 0.556 to 0.439 with zero training (research/R4).

    Each symmetry is an index permutation -- permuted[i] = original[perm[i]] -- over
    the 810 flattened features and the 209 policy/mask entries, built from the
    encoder's own coordinate conventions and verified bit-exact on 5,437 real records
    (invert features to a position, transform it with the engine, re-encode, compare;
    engine legal mask compared; sabotaged permutations caught). They live in
    distributed/symmetry-perms.json so the trainer and any future exporter read one file.
    `swap` also maps the side_to_move plane x -> 1-x. z is mover-perspective and is
    untouched by both.

    `mirror` draws uniformly from {identity, mirror}; `group` from the Klein four-group
    {identity, mirror, swap, mirror.swap}. The draw uses the training generator, so an
    augmented run's RNG stream differs from an unaugmented one by construction; with
    augmentation off, sample() is bit-identical to before this class existed.
    """

    def __init__(self, mode: str, device: torch.device, path: Path = SYMMETRY_PERMS_PATH):
        if mode not in SYMMETRY_CHOICES:
            raise ValueError(f"augment must be one of {SYMMETRY_CHOICES}, got {mode!r}")
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
        def perm(name, key, n):
            arr = spec[name][key]
            if len(arr) != n or sorted(arr) != list(range(n)) or any(arr[arr[i]] != i for i in range(n)):
                raise ValueError(f"{path}: {name}.{key} is not a {n}-element involution")
            return torch.tensor(arr, dtype=torch.long, device=device)
        F, P = FEATURE_LEN, POLICY_SIZE
        mirror = (perm("mirror", "features", F), perm("mirror", "policy", P), None)
        flip = torch.tensor(spec["swap"]["flip"], dtype=torch.long, device=device)
        swap = (perm("swap", "features", F), perm("swap", "policy", P), flip)
        if mode == "mirror":
            self.elements = [mirror]
        else:
            mf, mp, _ = mirror; sf, sp, sflip = swap
            # mirror∘swap as one permutation: apply swap then mirror. The flip set is
            # plane 7, which mirror maps onto itself, so it is carried unchanged.
            both = (sf[mf], sp[mp], sflip)
            self.elements = [mirror, swap, both]
        # The auxiliary wall-map target is board-shaped, so a symmetry that permutes the
        # board must permute it too -- otherwise an augmented aux run trains the wall head
        # against maps belonging to the UNREFLECTED board, which reads as a disappointing
        # lever rather than as a bug.
        #
        # DERIVED from each element's policy permutation rather than written afresh: wall
        # slot i is policy code WALL_MAP_OFFSET + i, so the mapping the policy head already
        # uses for wall placements is exactly the mapping the wall map needs -- and it is
        # the one verified bit-exact against the engine on 5,437 records. Derived per
        # element, so the composite (mirror.swap) cannot be forgotten and the two can never
        # drift apart.
        self.wall_perms = []
        for _, pperm, _ in self.elements:
            tail = pperm[WALL_MAP_OFFSET:]
            if int(tail.min()) < WALL_MAP_OFFSET:
                raise ValueError("a policy permutation maps a wall placement outside the "
                                 "wall range; it cannot be a board symmetry")
            self.wall_perms.append(tail - WALL_MAP_OFFSET)
        self.mode = mode

    def apply(self, features, policy, mask, generator, aux=None):
        """Transform a random subset of the batch in place-equivalent fashion. Returns
        new tensors; the inputs are not modified.

        `aux` carries the auxiliary targets when the run trains the extra heads. Only the
        wall map moves: margin, plies-to-end and the weight are mover-perspective or
        scalar, and this encoding is mover-relative, so they are invariant under both
        symmetries for the same reason z is.
        """
        b = features.shape[0]
        choice = torch.randint(0, len(self.elements) + 1, (b,), generator=generator,
                               device=features.device)
        flat = features.reshape(b, -1)
        out_f, out_p, out_m = flat.clone(), policy.clone(), mask.clone()
        out_aux = None if aux is None else {k: v.clone() for k, v in aux.items()}
        for g, (fperm, pperm, flip) in enumerate(self.elements, start=1):
            rows = (choice == g).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            sub = flat.index_select(0, rows).index_select(1, fperm)
            if flip is not None:
                sub[:, flip] = 1.0 - sub[:, flip]
            out_f.index_copy_(0, rows, sub)
            out_p.index_copy_(0, rows, policy.index_select(0, rows).index_select(1, pperm))
            out_m.index_copy_(0, rows, mask.index_select(0, rows).index_select(1, pperm))
            if out_aux is not None:
                wperm = self.wall_perms[g - 1]
                out_aux["wall_map"].index_copy_(
                    0, rows, aux["wall_map"].index_select(0, rows).index_select(1, wperm))
        if out_aux is None:
            return out_f.reshape(features.shape), out_p, out_m
        return out_f.reshape(features.shape), out_p, out_m, out_aux


class Batchset:
    """In-memory tensors. Self-play shards for a 9x9 duel are small enough that
    streaming would be complexity without benefit."""

    def __init__(self, features, policy, mask, z, source: str, aux=None):
        self.features = features
        self.policy = policy
        self.mask = mask
        self.z = z
        self.source = source
        # None when the run is not training auxiliary heads. A dict of four tensors
        # (margin, wall_map, plies, weight) when it is -- never a zero-filled stand-in,
        # so a missing sidecar cannot look like a game that ended level.
        self.aux = aux

    def __len__(self) -> int:
        return self.features.shape[0]

    def to(self, device: torch.device) -> "Batchset":
        return Batchset(
            self.features.to(device), self.policy.to(device),
            self.mask.to(device), self.z.to(device), self.source,
            None if self.aux is None else {k: v.to(device) for k, v in self.aux.items()},
        )

    def to_channels_last(self) -> "Batchset":
        """Store features NHWC once, so per-step indexing yields channels_last
        slices and the convolutions do not re-layout on every step."""
        return Batchset(
            self.features.contiguous(memory_format=torch.channels_last),
            self.policy, self.mask, self.z, self.source,
        )

    def sample(self, batch_size: int, generator: torch.Generator, symmetry=None):
        n = len(self)
        idx = torch.randint(0, n, (min(batch_size, n),), generator=generator,
                            device=self.features.device)
        f, p, m, z = self.features[idx], self.policy[idx], self.mask[idx], self.z[idx]
        aux = None if self.aux is None else {k: v[idx] for k, v in self.aux.items()}
        if symmetry is not None:
            if aux is None:
                f, p, m = symmetry.apply(f, p, m, generator)
            else:
                f, p, m, aux = symmetry.apply(f, p, m, generator, aux)
        if self.aux is None:
            return f, p, m, z
        return f, p, m, z, aux

    def all(self):
        return self.features, self.policy, self.mask, self.z


def _floats(record: dict, key: str, expected: int, line_no: int) -> np.ndarray:
    if key not in record:
        raise DataError(f"line {line_no}: missing field {key!r}")
    value = record[key]
    if not isinstance(value, list):
        raise DataError(f"line {line_no}: {key} must be a list, got {type(value).__name__}")
    if len(value) != expected:
        raise DataError(f"line {line_no}: {key} has {len(value)} entries, expected {expected}")
    array = np.asarray(value, dtype=np.float32)
    if not np.all(np.isfinite(array)):
        raise DataError(f"line {line_no}: {key} contains non-finite values")
    return array


def parse_record(record: dict, line_no: int, *, soft_value: bool = False):
    features = _floats(record, "features", FEATURE_LEN, line_no)
    policy = _floats(record, "policyTarget", POLICY_SIZE, line_no)
    mask = _floats(record, "legalMask", POLICY_SIZE, line_no)

    if not np.all((mask == 0.0) | (mask == 1.0)):
        raise DataError(f"line {line_no}: legalMask must be 0/1")
    if mask.sum() == 0:
        raise DataError(f"line {line_no}: legalMask has no legal action")
    if np.any(policy < 0.0):
        raise DataError(f"line {line_no}: policyTarget has a negative entry")
    total = float(policy.sum())
    if not math.isclose(total, 1.0, abs_tol=SUM_TOL):
        raise DataError(f"line {line_no}: policyTarget sums to {total!r}, expected 1")
    # The contract that actually matters: no probability mass on illegal codes.
    illegal = np.flatnonzero((mask == 0.0) & (policy > PROB_TOL))
    if illegal.size:
        raise DataError(
            f"line {line_no}: policyTarget is non-zero at illegal action code(s) "
            f"{illegal[:8].tolist()}"
        )

    if "z" not in record:
        raise DataError(f"line {line_no}: missing field 'z'")
    z = record["z"]
    # Gated the same way the binary path is. The old process-global reached only
    # `validate_block`, so a soft-value corpus in legacy JSONL was refused however
    # the flag was set -- a gap that would have surfaced as "the feature does not
    # work" on the one format nobody would think to check.
    if soft_value:
        if isinstance(z, bool) or not isinstance(z, (int, float)):
            raise DataError(f"line {line_no}: soft value target must be a number, got {z!r}")
        if not math.isfinite(float(z)) or not -1.0 <= float(z) <= 1.0:
            raise DataError(f"line {line_no}: soft value target must be finite and "
                            f"within [-1, 1], got {z!r}")
    elif z not in (-1, 0, 1, -1.0, 0.0, 1.0):
        raise DataError(f"line {line_no}: z must be -1, 0 or +1, got {z!r}")
    return features, policy, mask, np.float32(z)


def _read_jsonl_arrays(path: Path, *, soft_value: bool = False):
    """Legacy text shard -> stacked float32 arrays.

    Retained so a replay window written before the binary cutover is not
    orphaned mid-run. This is the 73.4s-per-iteration path; nothing new should
    be written in this format.
    """
    feats, pols, masks, zs = [], [], [], []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataError(f"line {line_no}: not valid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise DataError(f"line {line_no}: expected a JSON object")
            f, p, m, z = parse_record(record, line_no, soft_value=soft_value)
            feats.append(f)
            pols.append(p)
            masks.append(m)
            zs.append(z)
    if not feats:
        raise DataError(f"{path}: no records")
    return (np.stack(feats), np.stack(pols), np.stack(masks),
            np.asarray(zs, dtype=np.float32))


def load_jsonl(path: Path, *, soft_value: bool = False) -> Batchset:
    _t0 = _time.time()
    feats, pols, masks, zs = _read_jsonl_arrays(path, soft_value=soft_value)
    _t1 = _time.time()
    print(f"PHASE parse {_t1-_t0:.1f}s for {len(feats)} records", flush=True)
    features = torch.from_numpy(feats).reshape(
        -1, INPUT_PLANES, BOARD_ROWS, BOARD_COLS)
    print(f"PHASE stack {_time.time()-_t1:.1f}s", flush=True)
    return Batchset(
        features,
        torch.from_numpy(pols),
        torch.from_numpy(masks),
        torch.from_numpy(zs),
        source=f"jsonl:{path}",
    )


# ------------------------------------------------------------------ binary shards
# Mirror of distributed/shard-format.mjs. Keep the two in step.
SHARD_MAGIC = b"QZSHARD\0"
SHARD_VERSION = 1
# Version 2 appends `ply | historyStartPly | windowLen` after `z`, so a v2
# record is a v1 record plus three floats. The trainer does not read them --
# they exist so a reanalyse pass can re-search the exact state the game was in
# -- but it MUST NOT choke on them, and it must not read them by accident: the
# whole window will be v2 shortly, and a stride taken from a constant instead of
# from the header would reinterpret every record at an offset of 3 floats.
SHARD_VERSION_STATE = 2
SHARD_STATE_FIELDS = 3
SHARD_HEADER_BYTES = 64
SHARD_DTYPE_F32LE = 1
RECORD_FLOATS = FEATURE_LEN + 2 * POLICY_SIZE + 1     # 810 + 209 + 209 + 1 = 1229
RECORD_BYTES = RECORD_FLOATS * 4                      # 4916
# Index of `z` within a record. A FIXED offset, never `[-1]`: `z` is the last
# column of a v1 record and the fourth-from-last of a v2 one, so the negative
# index silently becomes `windowLen` -- a small positive integer that passes the
# soft-value range check and fails the exact-three-values check with a message
# about a corrupt shard.
Z_INDEX = FEATURE_LEN + 2 * POLICY_SIZE
# Records validated per pass. Bounds the temporary to ~320 MB rather than
# materialising a bool array the size of the whole window.
_VALIDATE_CHUNK = 65536


def read_shard_header(raw: bytes, total_bytes: int | None, label: str) -> dict:
    """Parse and check a shard header.

    Every field is checked, and the file length is checked against the record
    count. A truncated or mis-shaped shard raises here; it must never reach the
    optimiser as plausible-looking zeros.
    """
    if len(raw) < SHARD_HEADER_BYTES:
        raise DataError(f"{label}: {len(raw)} bytes, shorter than the "
                        f"{SHARD_HEADER_BYTES}-byte header")
    if raw[:8] != SHARD_MAGIC:
        raise DataError(f"{label}: bad magic {raw[:8]!r} (not a Quoridor Zero binary shard)")
    (version, header_bytes, count, feature_len, policy_len, mask_len, z_len,
     record_floats, dtype_code, state_len) = struct.unpack_from("<10I", raw, 8)
    if version not in (SHARD_VERSION, SHARD_VERSION_STATE):
        raise DataError(f"{label}: format version {version}, expected "
                        f"{SHARD_VERSION} or {SHARD_VERSION_STATE}")
    if header_bytes != SHARD_HEADER_BYTES:
        raise DataError(f"{label}: headerBytes {header_bytes}, expected {SHARD_HEADER_BYTES}")
    if dtype_code != SHARD_DTYPE_F32LE:
        raise DataError(f"{label}: dtypeCode {dtype_code}, expected {SHARD_DTYPE_F32LE} (float32 LE)")
    # Byte 44 was reserved and zero in every v1 shard ever written, so this reads
    # correctly for both versions without a special case. The version and the
    # state columns are one fact stated twice; a disagreement means two readers
    # of the same file would use different strides, so refuse rather than pick.
    if version == SHARD_VERSION and state_len != 0:
        raise DataError(f"{label}: version {SHARD_VERSION} with stateLen {state_len} — "
                        f"a v1 shard carries no state columns")
    if version == SHARD_VERSION_STATE and state_len != SHARD_STATE_FIELDS:
        raise DataError(f"{label}: version {SHARD_VERSION_STATE} with stateLen {state_len}, "
                        f"expected {SHARD_STATE_FIELDS} (ply | historyStartPly | windowLen)")
    summed = feature_len + policy_len + mask_len + z_len + state_len
    if record_floats != summed:
        raise DataError(f"{label}: recordFloats {record_floats} disagrees with field "
                        f"sizes summing to {summed}")
    # The shard's own idea of its shape must match what this model consumes;
    # a plane-count change would otherwise be read at the wrong stride.
    if (feature_len, policy_len, mask_len, z_len) != (FEATURE_LEN, POLICY_SIZE, POLICY_SIZE, 1):
        raise DataError(
            f"{label}: field sizes (features={feature_len}, policy={policy_len}, "
            f"mask={mask_len}, z={z_len}) do not match this model's "
            f"({FEATURE_LEN}, {POLICY_SIZE}, {POLICY_SIZE}, 1)")
    if total_bytes is not None:
        expect = SHARD_HEADER_BYTES + count * record_floats * 4
        if total_bytes != expect:
            raise DataError(
                f"{label}: file is {total_bytes} bytes, header implies {expect} "
                f"({count} records x {record_floats} floats) — truncated or mis-shaped")
    return {"version": version, "headerBytes": header_bytes, "recordCount": count,
            "featureLen": feature_len, "policyLen": policy_len, "maskLen": mask_len,
            "zLen": z_len, "recordFloats": record_floats, "dtypeCode": dtype_code,
            "stateLen": state_len}


# --- auxiliary target sidecar (WALL-PHASE-PLAN track B) -------------------------------
# Written by distributed/batched-selfplay.mjs beside each shard as `<shard>.auxtgt`, one
# entry per GAME. See distributed/shard-format.mjs for the authoritative layout; the four
# per-record targets are an arithmetic expansion of the game entry, not stored per row.
AUXTGT_EXT = ".auxtgt"
AUXTGT_MAGIC = b"QZAUXTG\0"
AUXTGT_HEADER_BYTES = 32
AUX_ENTRY_FIELDS = 11
AUX_WALL_MAP_WORDS = 4
AUX_OUTCOME_ONGOING = 2
AUXTGT_DTYPE_I32LE = 3
# Slot 1 of the v2 state block is the record's absolute ply. The state block follows z.
PLY_INDEX = Z_INDEX + 1


AUX_LOSS_NAMES = ("margin", "wall_map", "plies")
# Defaults, stated once. KataGo-scale: large enough to shape the trunk, small enough that
# the policy and value losses still decide the step.
AUX_DEFAULT_WEIGHTS = {"margin": 0.1, "wall_map": 0.1, "plies": 0.02}


def parse_aux_targets(spec) -> dict | None:
    """Validate the auxTargets request field into a weight dict, or None for off.

    Accepts `None`/`""`/`false` (off), `true`/`"on"` (the measured defaults), or a mapping
    of head name to weight. Validated HERE rather than in the server so that the CLI and
    the served path refuse exactly the same shapes -- the pattern softValue and allowEpochs
    already follow.

    Combining this with symmetry augmentation is supported: Symmetry permutes the
    board-shaped wall-map target with the same permutation the policy head uses for wall
    placements. It has to, or an augmented aux run trains the wall head against maps of
    the unreflected board.
    """
    if spec is None or spec is False or spec == "":
        return None
    if spec is True or spec == "on" or spec == "1":
        weights = dict(AUX_DEFAULT_WEIGHTS)
    elif isinstance(spec, dict):
        unknown = sorted(set(spec) - set(AUX_LOSS_NAMES))
        if unknown:
            raise DataError(f"auxTargets: unknown head(s) {unknown}; "
                            f"known heads are {list(AUX_LOSS_NAMES)}")
        weights = dict(AUX_DEFAULT_WEIGHTS)
        for name, value in spec.items():
            weight = float(value)
            if not np.isfinite(weight) or weight < 0:
                raise DataError(f"auxTargets.{name}: weight must be finite and >= 0, got {value!r}")
            weights[name] = weight
    else:
        raise DataError(f"auxTargets: expected a mapping or a boolean, got {spec!r}")
    if all(w == 0 for w in weights.values()):
        raise DataError("auxTargets: every weight is zero. Omit the field to train without "
                        "the heads rather than paying for targets nothing consumes.")
    return weights


def read_aux_sidecar(shard_path: Path, record_count: int, ply_column) -> dict:
    """Read one `.auxtgt` and expand it to per-record target columns.

    `ply_column` is the shard's own v2 ply column, and it is REQUIRED, because the
    sidecar cannot validate its own segmentation. A rival segmentation with a constant
    offset is contiguous from zero and sums to the exact record total: it satisfies every
    structural check the file can make about itself while assigning rows to the wrong
    games (measured: 12 of 15 boundaries moved, totals still matching). Only a cross-check
    against something outside the entry set can reject it, and the shard's ply column is
    that something -- a game claiming records [start, start+count) with a given finalPly
    is claiming those rows run finalPly-count .. finalPly-1, and the shard says what they
    actually are.
    """
    path = Path(str(shard_path) + AUXTGT_EXT)
    if not path.exists():
        raise DataError(
            f"{shard_path}: auxiliary targets requested but {path.name} is missing. "
            "Refusing to train on zeros — a shard generated without QZ_AUX_TARGETS "
            "cannot be silently treated as a game that ended in a dead heat.")
    raw = path.read_bytes()
    if len(raw) < AUXTGT_HEADER_BYTES or raw[:8] != AUXTGT_MAGIC:
        raise DataError(f"{path}: not an aux sidecar (bad magic)")
    # Field ORDER is the writer's, read from distributed/shard-format.mjs rather than
    # assumed: version, headerBytes, recordCount, games, entryFields, dtype. A first
    # draft here had games and recordCount transposed, which on a real sidecar reads a
    # plausible small integer into each and fails only later, somewhere else.
    (version, header_bytes, records, games,
     entry_fields, dtype_code) = struct.unpack_from("<6I", raw, 8)
    if header_bytes != AUXTGT_HEADER_BYTES or entry_fields != AUX_ENTRY_FIELDS:
        raise DataError(f"{path}: header says {header_bytes}B/{entry_fields} fields, "
                        f"expected {AUXTGT_HEADER_BYTES}B/{AUX_ENTRY_FIELDS}")
    if dtype_code != AUXTGT_DTYPE_I32LE:
        raise DataError(f"{path}: dtype code {dtype_code}, expected {AUXTGT_DTYPE_I32LE} "
                        "(int32 little-endian)")
    if records != record_count:
        raise DataError(f"{path}: sidecar is for {records} records, shard has {record_count} "
                        "— sidecar and shard are from different runs")
    entries = np.frombuffer(raw, dtype="<i4", offset=AUXTGT_HEADER_BYTES).reshape(-1, AUX_ENTRY_FIELDS)
    if entries.shape[0] != games:
        raise DataError(f"{path}: header says {games} games, body carries {entries.shape[0]}")

    start = entries[:, 1].astype(np.int64)
    count = entries[:, 2].astype(np.int64)
    final_ply = entries[:, 3].astype(np.int64)
    outcome = entries[:, 4].astype(np.int64)
    margin_a = entries[:, 5].astype(np.float32)
    first_mover_is_b = entries[:, 6].astype(np.int64)

    if count.sum() != record_count:
        raise DataError(f"{path}: entries cover {int(count.sum())} records, shard has {record_count}")
    if not np.array_equal(start, np.concatenate(([0], np.cumsum(count)[:-1]))):
        raise DataError(f"{path}: entries do not tile the shard from zero")

    idx = np.repeat(np.arange(games, dtype=np.int64), count)      # record -> game
    off = np.arange(record_count, dtype=np.int64) - start[idx]    # record -> index within game

    # THE CROSS-CHECK. Everything above this line is satisfiable by a wrong segmentation.
    expected_ply = final_ply[idx] - count[idx] + off
    actual_ply = np.rint(np.asarray(ply_column, dtype=np.float64)).astype(np.int64)
    bad = int(np.count_nonzero(expected_ply != actual_ply))
    if bad:
        first = int(np.argmax(expected_ply != actual_ply))
        raise DataError(
            f"{path}: the sidecar's segmentation disagrees with the shard's ply column on "
            f"{bad} of {record_count} records (first at {first}: sidecar says ply "
            f"{int(expected_ply[first])}, shard says {int(actual_ply[first])}). The rows "
            "would carry a neighbouring game's targets.")

    mover_is_b = ((first_mover_is_b[idx] + off) % 2) == 1
    margin = np.where(mover_is_b, -margin_a[idx], margin_a[idx]).astype(np.float32)
    plies_to_end = (count[idx] - off).astype(np.float32)
    # A ply-capped game has no finished race: its margin and plies-to-end are censored,
    # not merely noisy. Weight 0, and the trainer divides by the valid count.
    weight = (outcome[idx] != AUX_OUTCOME_ONGOING).astype(np.float32)

    # bit i of wallMap = policy code (cells + i) is walled; the writer sets
    # wallMap[i >> 5] |= 1 << (i & 31).
    words = entries[:, 7:7 + AUX_WALL_MAP_WORDS].astype(np.uint32)
    slots = np.arange(WALL_MAP_SIZE, dtype=np.uint32)
    wall_map = ((words[:, slots >> 5] >> (slots & 31)) & 1).astype(np.float32)[idx]

    return {"margin": margin, "wall_map": wall_map, "plies": plies_to_end, "weight": weight,
            "games": int(games), "audited": int(np.count_nonzero(weight))}


def write_bin_shard(path: Path, features, policy, mask, z, state=None) -> int:
    """Write a binary shard. Mirror of `writeShard` in distributed/shard-format.mjs.

    The production writers are the JS workers; this exists for tests and for
    converting a legacy JSONL shard without going through them.

    `state` is the v2 columns as an (n, 3) array of `ply | historyStartPly |
    windowLen`. Passing it is what makes the shard v2 -- the version is derived
    from the data rather than taken as an argument, so a header claiming one
    shape while holding another cannot be asked for.
    """
    features = np.ascontiguousarray(features, dtype="<f4").reshape(-1, FEATURE_LEN)
    policy = np.ascontiguousarray(policy, dtype="<f4").reshape(-1, POLICY_SIZE)
    mask = np.ascontiguousarray(mask, dtype="<f4").reshape(-1, POLICY_SIZE)
    z = np.ascontiguousarray(z, dtype="<f4").reshape(-1, 1)
    n = features.shape[0]
    if not (policy.shape[0] == mask.shape[0] == z.shape[0] == n):
        raise DataError("write_bin_shard: field arrays disagree on record count")
    columns = [features, policy, mask, z]
    state_len = 0
    version = SHARD_VERSION
    if state is not None:
        state = np.ascontiguousarray(state, dtype="<f4").reshape(-1, SHARD_STATE_FIELDS)
        if state.shape[0] != n:
            raise DataError("write_bin_shard: state array disagrees on record count")
        columns.append(state)
        state_len = SHARD_STATE_FIELDS
        version = SHARD_VERSION_STATE
    header = SHARD_MAGIC + struct.pack(
        "<10I", version, SHARD_HEADER_BYTES, n, FEATURE_LEN, POLICY_SIZE,
        POLICY_SIZE, 1, RECORD_FLOATS + state_len, SHARD_DTYPE_F32LE, state_len)
    header += b"\0" * (SHARD_HEADER_BYTES - len(header))
    body = np.concatenate(columns, axis=1)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(header)
        handle.write(body.tobytes())
    tmp.replace(path)                        # atomic: no reader sees a partial shard
    return SHARD_HEADER_BYTES + n * (RECORD_FLOATS + state_len) * 4


def parse_soft_value(raw, source="softValue"):
    """Resolve ONE RUN's value-target contract.

    This was `SOFT_VALUE = os.environ.get("QZ_SOFT_VALUE", "0") == "1"` read at
    import time, and it was wrong in two ways at once. Nothing set it, so the
    feature did not work; and had anything set it, the setting would have been
    latched for the life of the process -- which on the `/train` path is the
    inference server, imported once at boot and serving every subsequent
    training request. One run's relaxation would have silently become every
    later run's, and the exact-three-values check is the only thing standing
    between a misaligned shard and a training run that looks healthy.

    So it is a per-request value, resolved here and passed down, and the strict
    check stays the default for anything that does not ask.

    Sentinel-based, NOT truthiness, for `_parse_limit`'s reason: `None` means
    the caller said nothing and `False` means the caller said no, and `or` would
    have collapsed them. Non-bools are refused rather than coerced -- `1`,
    `"true"` and `"false"` are all truthy, and the last of those would turn an
    explicit refusal into the loosest possible setting.
    """
    if raw is None:
        return False
    if not isinstance(raw, bool):
        raise ValueError(f"{source} must be true or false, got {raw!r}")
    return raw


def _parse_limit(raw, source):
    """Parse one epoch limit, refusing the shapes that silently mean something else.

    Sentinel-based, NOT truthiness: `allowEpochs: 0` is the most natural way to write
    "refuse everything", and `or` would have turned it into the loosest-in-practice
    default instead. Bools are rejected outright because `float(True)` is 1.0, which
    would look like a deliberate 1-epoch limit.

    `isfinite` matters beyond hygiene: `json.loads('{"allowEpochs": 1e400}')` yields
    `inf`, and echoing that back through `json.dumps` writes a bare `Infinity` that
    Python accepts and JavaScript's `JSON.parse` REJECTS -- the orchestrator swallows
    the parse error and drops every training health metric for the iteration. This
    project already paid for that once (see the note in play/infer_server.py) and a new
    field must not reintroduce it.
    """
    if isinstance(raw, bool):
        raise ValueError(f"{source} must be a number, not a bool (got {raw!r})")
    limit = float(raw)
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError(f"{source} must be a positive finite number, got {raw!r}")
    return limit


def _env_or(env_name, default):
    raw = os.environ.get(env_name)
    return default if raw is None or raw == "" else raw


def _epoch_limit(spec_value, env_name, default, hard_env, hard_default, *,
                 reason_env="QZ_EPOCH_OVERRIDE_REASON", label="EPOCH",
                 spec_name="allowEpochs", spec_reason=None):
    """Resolve an epoch limit that NOTHING downstream can loosen.

    Three inputs, and the answer is the minimum of all of them, because a safety limit
    whose precedence can be inverted is not a safety limit:

      * `default` / `env_name` -- the deployment's choice. An operator may tune this.
      * `hard_env` -- the ceiling that choice is clamped to, so a typo or a careless
        export cannot open the gate wider than the failure mode allows.
      * `spec_value` (`allowEpochs`) -- a PER-REQUEST field, and the caller who picks
        `steps` is exactly the caller who will reach for a bypass when refused. It can
        only ever tighten.

    The first cut of this read env ONLY when `spec_value` was None, which made the
    request field beat a tightened deployment setting: with `QZ_MAX_EPOCHS_WARM=0.5`
    exported, `allowEpochs: 8` trained anyway. It also applied the ceiling on the warm
    branch alone, so a cold run could set `allowEpochs: 1e9` and take 1,024,000 epochs
    while the error text claimed the field could only lower the limit. Both are why
    every branch now goes through here and why `min` is taken over all three.
    """
    limit = min(
        _parse_limit(_env_or(env_name, default), env_name),
        _parse_limit(_env_or(hard_env, hard_default), hard_env),
    )
    # RAISING THE LIMIT BY ENV IS A BYPASS, AND A BYPASS HAS TO BE ON THE RECORD.
    #
    # On /train the env comes from the worker spec, so loosening it means editing and
    # re-applying a manifest -- a durable, reviewable act. On the CLI it is the
    # experimenter's own shell, and the CLI has no `allowEpochs`, so env IS the override
    # channel: the person who was just refused types two exports on the same command
    # line and trains. That is the actor this gate was written for, on the path the
    # incident actually came in on.
    #
    # So the capability stays -- there are legitimate reasons to exceed the default --
    # but it cannot be silent. Without this, a bypassed run is indistinguishable in the
    # log from a compliant one except by the epochs number itself, which is precisely
    # the number nobody was reading in August.
    if spec_value is not None:
        limit = min(limit, _parse_limit(spec_value, spec_name))
    # Tested on the FINAL limit, after the request clamp, because what matters is
    # whether this run ends up looser than the built-in default -- not whether some
    # input along the way was larger. Checking before the clamp refused
    # `QZ_MAX_EPOCHS_WARM=1000` combined with `allowEpochs: 1.0`, an effective limit of
    # 1.0 and therefore STRICTER than the 2.0 default, as though it were a bypass.
    if limit > default:
        # The reason may ride on the REQUEST as well as the env: on /train the caller
        # that picks the dose is the orchestrator, and its record belongs in the
        # reply it gets back, not only in a worker log that expires.
        reason = ((spec_reason or "") or os.environ.get(reason_env) or "").strip()
        if not reason:
            raise ValueError(
                f"the {label.lower()} limit resolves to {limit:.10g}, above the built-in {default:.10g} "
                f"(via {env_name} / {hard_env}). Raising it is allowed but must be "
                f"recorded: set {reason_env} to say why. A run that walks "
                f"past this gate has to be greppable afterwards."
            )
        # `:.10g`, not `:.1f` and not bare `:g`. At one decimal place a limit of
        # 2.0000001 printed as "2.0, above the built-in 2.0"; `:g` is six significant
        # digits and still renders it "2", so the message contradicted itself either
        # way. Ten digits shows the difference that caused the refusal.
        print(f"QZTRAIN_{label}_OVERRIDE limit={limit:.10g} default={default:.10g} "
              f"via={env_name} reason={reason!r}", flush=True)
    return limit


def check_corpus_scale(positions, steps, batch_size, *, warm_start, allow_epochs=None):
    """Refuse training runs that would overwrite a net instead of adapting it.

    `steps` and `batch_size` say how much gradient work to do; only the corpus says how
    many times that walks the same examples. On 2026-08-16 a run did 3000 steps x batch
    256 over 7,210 positions -- 106.5 epochs on a 4.46M-parameter net -- and the result
    lost 0-0-200 to the checkpoint it started from.

    WARM AND COLD ARE DIFFERENT PROBLEMS, and one limit cannot serve both. Catastrophic
    forgetting requires something to forget: a cold start from random init cannot suffer
    it, and this repo's own default cold recipe is 4000 steps over a first window of
    ~67k positions = ~15 epochs. A single limit tight enough to catch the incident
    refuses the shipped cold-start path, and three refusals in a row trips the
    orchestrator's halt threshold -- a guard that bricks a fresh run is worse than the
    bug it prevents. So the tight limit applies only when `init` is set.

    Sampling is WITH REPLACEMENT, so "epochs" here is expected passes over the corpus,
    not guaranteed coverage. It is the right ratio for this purpose either way.

    Returns the computed epochs so callers can report them.
    """
    if positions <= 0:
        raise ValueError("corpus has no positions")
    epochs = steps * batch_size / positions
    if warm_start:
        limit = _epoch_limit(allow_epochs, "QZ_MAX_EPOCHS_WARM", 2.0,
                             "QZ_MAX_EPOCHS_HARD", 8.0)
        kind = "warm-start fine-tune"
    else:
        # Cold carries its OWN ceiling rather than borrowing the warm one. The shipped
        # cold recipe is ~15 epochs, so clamping cold at 8.0 would refuse every fresh
        # run -- the exact bricking failure the warm/cold split exists to avoid. It is
        # a ceiling all the same: the branch previously had none, and `allowEpochs`
        # could raise it without bound.
        limit = _epoch_limit(allow_epochs, "QZ_MAX_EPOCHS_COLD", 25.0,
                             "QZ_MAX_EPOCHS_HARD_COLD", 60.0)
        kind = "cold start"
    if epochs > limit:
        raise ValueError(
            f"corpus-scale gate ({kind}): {steps} steps x batch {batch_size} over "
            f"{positions} positions = {epochs:.1f} epochs, above the {limit:.1f} limit. "
            f"On 2026-08-16 a warm-start run at 106.5 epochs over 7,210 positions lost "
            f"0-0-200 to its own parent checkpoint. Enlarge the corpus or cut steps; "
            f"'allowEpochs' can only LOWER this limit, never raise it."
        )
    return epochs



# Calibrated at batch 256. With Adam the per-step update size tracks lr, not the
# gradient, so steps x lr is the first-order measure of how far a run moves the
# weights; batch size changes the noise, not the distance.
DOSE_WARM_DEFAULT = 0.03
DOSE_HARD_DEFAULT = 5.0


def check_training_dose(steps, lr, *, warm_start, allow_dose=None, override_reason=None):
    """Refuse warm-start runs that would move a converged net too far to survive.

    The corpus-scale gate above bounds how many times a run walks the corpus. It is
    NECESSARY and it is NOT SUFFICIENT, and the proof is a run it let through: on
    2026-08-20 a warm-start fine-tune of h2-iter-060 at 1.012 epochs -- inside the
    2.0 limit, no override -- lost 262 Elo to the checkpoint it started from. The
    epochs were fine. The LEARNING RATE was 2e-4, which is the historical loop's default for
    every arm, applied to a converged net because nobody passed one. (This file's own
    from-scratch default is 2e-3, an order of magnitude higher again -- see below.)

    The quantity that actually predicts the outcome is DOSE = steps x lr. Measured on
    one fixed corpus, same seed, same init, same steps unless stated. TWO BASELINES
    appear in FOOTPRINT and they are not interchangeable, so both are given:

        dose 0.012  (1200 @ 1e-5)           +56 vs base
        dose 0.024  (1200 @ 2e-5)           +79 vs base        <- the peak
        dose 0.048  (2400 @ 2e-5, one run)  -13 vs base   -92 vs peak
        dose 0.048  (1200 + 1200 @ 2e-5)    -35 vs base  -114 vs peak
        dose 0.060  (1200 @ 5e-5)          -123 vs base
        dose 0.240  (1200 @ 2e-4)          -262 vs base   (8.4 sd)

    An earlier version of this table printed -92 and -114 in the "vs base" column,
    which overstates the case for the ceiling. Against BASE the two dose-0.048 arms
    are -13 +/- 49 and -35 +/- 40: under one sd, i.e. not measurably harmful. What
    they do show is that neither RECOVERS the +79 peak, and that they land together
    whether the dose arrives in one run or two -- it is the total movement that
    governs, not the schedule.

    So the honest statement of the ceiling: 0.03 sits just above the measured peak,
    refuses the two arms that were measured harmful at significance (0.060 and 0.240),
    and refuses the 0.048 pair on the weaker ground that they gave the peak back.
    Recorded in FOOTPRINT.md, 2026-08-20 ("the LR response curve" and "one step, not a
    schedule"), lines 1849-1887.

    WARM ONLY. A cold start NEEDS the from-scratch rate (the shipped cold recipe is
    4000 steps at 2e-3 = dose 8.0), and has nothing to forget. The split mirrors the
    corpus-scale gate's for the same reason: a guard that bricks a fresh run is worse
    than the bug it prevents.

    THE SELF-PLAY LOOP runs warm at dose 0.24 per iteration: 1200 steps at lr 2e-4,
    which every arm since 2026-08-09 gets from the loop configuration:532
    (`QZ_TRAIN_LR="${QZ_TRAIN_LR:-2e-4}"`; confirmed from the optimizer state saved in
    the h2 checkpoints, param_groups[0].lr == 2e-4). THIS FILE'S own default is 2e-3,
    ten times that again, and is reached when a caller omits `lr` entirely -- dose 2.4
    at 1200 steps, which is how the qz5/qz6 warm starts collapsed. Dose 0.24 is 10x the measured peak and EXACTLY the fixed-corpus
    dose that lost 262 Elo; whether the same cliff governs a loop whose data moves
    with the net is the open question behind the plateau, not a settled fact (the one
    low-LR loop arm ever run, g3lowlr at 1e-4, read +93 +/- 40 over its control). The
    loop is NOT exempted: it passes through this gate every iteration and must carry a
    recorded reason (QZ_DOSE_OVERRIDE_REASON, or the request field
    `doseOverrideReason`), so every iteration that trains at that dose says so in the
    reply and in the runlog. A bypass that is visible on every use is the point; a
    silent default is what caused the incident.

    Returns the computed dose so callers can report it.
    """
    # `not (>= 0)`, not `< 0`: NaN compares False against everything, so `lr < 0` waves
    # it through and every later comparison -- including `dose > limit` -- is also False.
    # The run then trains with dose=nan and the gate reports success. Reachable from the
    # CLI (`--lr nan`) and over HTTP (Python's json.loads accepts bare NaN). _parse_limit
    # makes a point of isfinite for the limits; the inputs deserve the same.
    if not (steps >= 0) or not (lr >= 0) or not math.isfinite(steps * lr):
        raise ValueError(f"dose gate: steps ({steps}) and lr ({lr}) must be non-negative "
                         f"and finite; their product is {steps * lr}")
    dose = steps * lr
    if not warm_start:
        return dose
    limit = _epoch_limit(allow_dose, "QZ_MAX_DOSE_WARM", DOSE_WARM_DEFAULT,
                         "QZ_MAX_DOSE_HARD", DOSE_HARD_DEFAULT,
                         reason_env="QZ_DOSE_OVERRIDE_REASON", label="DOSE",
                         spec_name="allowDose", spec_reason=override_reason)
    # A REASON ON THE REQUEST ADMITS THE DOSE, up to the hard ceiling, and is printed
    # and echoed in the reply. This is where the dose gate deliberately departs from
    # the epoch gate's "a request can only tighten": the incident was a SILENT default,
    # and the loop -- whose servers are rendered from one template and also serve
    # one-off fine-tunes -- cannot be admitted by a server-wide env raise without
    # admitting the very runs the gate exists to refuse. A request that states its
    # reason is not silent; it is the record.
    #
    # TWO THINGS BOUND IT, and the first cut had neither.
    #
    # It cannot exceed a limit someone DELIBERATELY TIGHTENED. The old code compared
    # against `hard` and discarded the resolved `limit` entirely, so `allowDose: 0.001`
    # admitted dose 0.24, and so did `QZ_MAX_DOSE_WARM=0.001` -- while the refusal text
    # two screens down promised "'allowDose' can only LOWER this limit". A per-request
    # cap that any per-request string defeats is not a cap. A reason may excuse
    # exceeding the BUILT-IN DEFAULT; nothing excuses exceeding what the caller or the
    # deployment asked for on top of it.
    #
    # And the hard ceiling is clamped to the built-in one, so raising QZ_MAX_DOSE_HARD
    # cannot widen it. Unclamped, `QZ_MAX_DOSE_HARD=1e9` plus any reason admitted dose
    # 20000 -- and because the raise leaves `limit` at the default, _epoch_limit never
    # demanded a recorded reason for it either, so it was also unlogged. The epoch
    # gate's analogue does not behave this way; this one now matches it.
    reason = (override_reason or "").strip()
    if dose > limit and reason:
        hard = min(
            _parse_limit(_env_or("QZ_MAX_DOSE_HARD", DOSE_HARD_DEFAULT), "QZ_MAX_DOSE_HARD"),
            DOSE_HARD_DEFAULT,
        )
        # The ceiling a reason opens. `limit == DOSE_WARM_DEFAULT` means nobody named a
        # cap, so the reason may raise to `hard`; any other value was CHOSEN, by the
        # request or the deployment, and binds.
        #
        # The previous test was `limit >= DOSE_WARM_DEFAULT`, which only detected caps
        # set BELOW the default. A cap set ABOVE it was compared, discarded, and the
        # reason branch admitted up to 5.0: measured, `allowDose=0.05` plus reason "x"
        # admitted dose 4.9, 98x what the caller asked for. The realistic trigger is not
        # a malicious caller but a dropped `QZ_TRAIN_LR` passthrough (it has happened
        # twice; see the historical passthrough tests) falling back to the 2e-3 server
        # default -- the "nobody passed an lr" shape that walked qz5 and qz6 off their
        # solutions -- training anyway, under a reason the operator wrote believing they
        # had capped it an order of magnitude lower.
        # Read from the RAW request, not from `limit`. `_epoch_limit` enforces
        # can-only-tighten by clamping a spec value down to the default, so a caller who
        # names 0.05 has that number DISCARDED and `limit` comes back as 0.03 -- and
        # then `limit == DOSE_WARM_DEFAULT` looks exactly like "nobody named a cap".
        # Measured before this fix: `allowDose=0.05` plus reason "x" admitted dose 4.9,
        # 98x what the caller asked for. Checking the clamped value cannot see the
        # difference between a cap of 0.05 and no cap at all; only the raw value can.
        # MINIMUM over every cap anyone stated, never one-or-the-other. The first cut of
        # this fix wrote `allow_dose if allow_dose is not None else env`, which let a
        # per-request field BEAT a tighter deployment cap -- measured,
        # `QZ_MAX_DOSE_WARM=0.001` with `allowDose=5.0` and a reason admitted dose 2.4,
        # the qz5/qz6 collapse shape, through a cap set 2400x lower. That is the same
        # request-beats-deployment regression `_epoch_limit` already records fixing once,
        # reintroduced by a change whose description called itself strictly tightening.
        #
        # An env cap equal to the built-in default therefore BINDS, and disables the
        # reason mechanism at that dose. Intended, not an edge case: someone who writes
        # the number has stated it. The self-play loop runs at exactly the default dose,
        # so if its template ever declares QZ_MAX_DOSE_WARM it must declare a value it
        # actually wants enforced.
        stated = [
            value for value in (allow_dose, os.environ.get("QZ_MAX_DOSE_WARM"))
            if value is not None and str(value).strip() != ""
        ]
        if stated:
            reason_ceiling = min([float(value) for value in stated] + [hard])
        else:
            reason_ceiling = hard if limit == DOSE_WARM_DEFAULT else min(limit, hard)
        if dose <= reason_ceiling:
            # `dose=`, not `limit=`. The old key printed the DOSE under the name the
            # epoch gate uses for the resolved LIMIT, so `limit=8 default=0.03` meant a
            # dose of 8 against a limit of 0.03 and a grep-based audit read the wrong
            # number off its own log line.
            print(f"QZTRAIN_DOSE_OVERRIDE dose={dose:.10g} limit={limit:.10g} "
                  f"default={DOSE_WARM_DEFAULT:.10g} ceiling={reason_ceiling:.10g} "
                  f"via=request reason={reason!r}", flush=True)
            return dose
        if dose > hard:
            raise ValueError(
                f"training-dose gate: dose {dose:.4g} is above the hard ceiling "
                f"{hard:.4g}, which a reason does not open. Lower lr or steps."
            )
        # Report `reason_ceiling`, not `limit`, and do not claim the cap was below the
        # built-in default. That claim was true while this branch was reachable only for
        # sub-default caps; this change makes ABOVE-default caps binding too, so it is
        # now false for exactly the case it was extended to cover -- measured verbatim,
        # "dose 0.6 is above the 0.5 limit ... below the built-in 0.03". A guard whose
        # justification misdescribes its own numbers teaches operators to discount it.
        raise ValueError(
            f"training-dose gate: dose {dose:.4g} is above the {reason_ceiling:.4g} "
            f"ceiling, which was set deliberately -- by allowDose on the request or "
            f"QZ_MAX_DOSE_WARM on the deployment (built-in default "
            f"{DOSE_WARM_DEFAULT:.10g}, hard ceiling {hard:.4g}; the lowest of these "
            f"binds). A doseOverrideReason can excuse exceeding the built-in default; "
            f"it cannot excuse exceeding a cap someone asked for. Raise or drop that "
            f"cap if you mean to. reason was {reason!r}"
        )
    if dose > limit:
        raise ValueError(
            f"training-dose gate (warm-start fine-tune): {steps} steps x lr {lr:.3g} = "
            f"dose {dose:.4g}, above the {limit:.4g} limit. On 2026-08-20 dose 0.24 "
            f"(1200 steps @ 2e-4, 1.01 epochs, inside the corpus-scale gate) lost 262 Elo "
            f"to its own parent; dose 0.024 gained 79. Lower lr or steps; 'allowDose' can "
            f"only LOWER this limit, and a doseOverrideReason cannot defeat it. To exceed "
            f"the BUILT-IN {DOSE_WARM_DEFAULT:.10g} on purpose, state why in the request's "
            f"doseOverrideReason (admits up to the hard ceiling {DOSE_HARD_DEFAULT:.10g}, "
            f"on the record) or raise QZ_MAX_DOSE_WARM with QZ_DOSE_OVERRIDE_REASON set."
        )
    return dose

def validate_block(features, policy, mask, z, label: str, base: int = 0, *,
                   soft_value: bool = False) -> None:
    """The JSONL loader's per-record contract, vectorised over a block.

    Same checks, same fatality: mask is 0/1 and non-empty, policy is a
    non-negative distribution summing to 1, no probability mass on an illegal
    action code, z is -1/0/+1, nothing non-finite.
    """
    def where(flags) -> int:
        return base + int(np.flatnonzero(flags)[0])

    bad = ~np.isfinite(features).all(axis=1)
    if bad.any():
        raise DataError(f"{label}: record {where(bad)}: features contains non-finite values")
    bad = ~np.isfinite(policy).all(axis=1)
    if bad.any():
        raise DataError(f"{label}: record {where(bad)}: policyTarget contains non-finite values")
    bad = ~np.isfinite(mask).all(axis=1)
    if bad.any():
        raise DataError(f"{label}: record {where(bad)}: legalMask contains non-finite values")

    bad = ((mask != 0.0) & (mask != 1.0)).any(axis=1)
    if bad.any():
        raise DataError(f"{label}: record {where(bad)}: legalMask must be 0/1")
    bad = mask.sum(axis=1) == 0
    if bad.any():
        raise DataError(f"{label}: record {where(bad)}: legalMask has no legal action")
    bad = (policy < 0.0).any(axis=1)
    if bad.any():
        raise DataError(f"{label}: record {where(bad)}: policyTarget has a negative entry")
    totals = policy.sum(axis=1, dtype=np.float64)
    bad = np.abs(totals - 1.0) > SUM_TOL
    if bad.any():
        i = where(bad)
        raise DataError(f"{label}: record {i}: policyTarget sums to "
                        f"{float(totals[i - base])!r}, expected 1")
    # The contract that actually matters: no probability mass on illegal codes.
    bad = ((mask == 0.0) & (policy > PROB_TOL)).any(axis=1)
    if bad.any():
        i = where(bad)
        illegal = np.flatnonzero((mask[i - base] == 0.0) & (policy[i - base] > PROB_TOL))
        raise DataError(f"{label}: record {i}: policyTarget is non-zero at illegal "
                        f"action code(s) {illegal[:8].tolist()}")
    # z is normally a game OUTCOME and therefore exactly -1, 0 or +1; anything else
    # means a corrupt or misaligned shard, which is what this catches.
    #
    # Value distillation deliberately breaks that: the target becomes a search's root
    # VALUE, which is continuous in [-1, 1]. That is opt-in PER RUN -- `softValue` on
    # the /train spec, or --soft-value -- rather than a loosened default, because the
    # exact-three-values check is the only thing standing between a misaligned shard
    # and a training run that looks healthy. The range is still enforced: a soft
    # target outside [-1, 1] is corruption either way.
    if soft_value:
        bad = ~np.isfinite(z) | (z < -1.0) | (z > 1.0)
        if bad.any():
            i = where(bad)
            raise DataError(f"{label}: record {i}: soft value target must be finite and "
                            f"within [-1, 1], got {float(z[i - base])!r}")
    else:
        bad = (z != -1.0) & (z != 0.0) & (z != 1.0)
        if bad.any():
            i = where(bad)
            raise DataError(f"{label}: record {i}: z must be -1, 0 or +1, got {float(z[i - base])!r}"
                            f" (a value-distillation corpus asks for it per run:"
                            f" softValue on the /train spec, or --soft-value)")


def _bin_header(path: Path) -> dict:
    size = path.stat().st_size
    with path.open("rb") as handle:
        return read_shard_header(handle.read(SHARD_HEADER_BYTES), size, str(path))


def _read_bin_into(path: Path, out, offset: int, validate: bool,
                   soft_value: bool = False, ply_out=None) -> int:
    """Stream one binary shard into the destination column arrays.

    `readinto` a bounded staging buffer rather than `np.fromfile` per field: it
    keeps peak memory at one chunk above the destination, and the validation
    pass runs on data that is still in cache.
    """
    feats, pols, masks, zs = out
    size = path.stat().st_size
    with path.open("rb") as handle:
        header = read_shard_header(handle.read(SHARD_HEADER_BYTES), size, str(path))
        n = header["recordCount"]
        # The STRIDE comes from the header, not from the module constant. A v2
        # shard is 1232 floats per record and a v1 shard is 1229; reading either
        # at the other's stride does not fail, it slides every record by three
        # floats and trains on a smear of neighbouring positions.
        record_floats = header["recordFloats"]
        record_bytes = record_floats * 4
        staging = np.empty((min(n, _VALIDATE_CHUNK), record_floats), dtype="<f4")
        done = 0
        while done < n:
            k = min(_VALIDATE_CHUNK, n - done)
            view = staging[:k]
            got = handle.readinto(memoryview(view.reshape(-1).view(np.uint8)))
            if got != k * record_bytes:
                raise DataError(f"{path}: short read at record {done} "
                                f"({got} of {k * record_bytes} bytes) — file changed under us")
            f = view[:, :FEATURE_LEN]
            p = view[:, FEATURE_LEN:FEATURE_LEN + POLICY_SIZE]
            m = view[:, FEATURE_LEN + POLICY_SIZE:FEATURE_LEN + 2 * POLICY_SIZE]
            # Z_INDEX and not `-1`: on a v2 record the last column is windowLen.
            z = view[:, Z_INDEX]
            # The v2 columns are deliberately not read... with ONE exception. When the
            # run trains auxiliary heads, the ply column is the only independent witness
            # that can reject a wrong sidecar segmentation (see read_aux_sidecar), so it
            # is pulled out then and only then.
            if ply_out is not None:
                if header["stateLen"] == 0:
                    raise DataError(
                        f"{path}: auxiliary targets need the v2 ply column, but this is a "
                        "v1 shard. Its sidecar could not be checked against anything.")
                ply_out[done:done + k] = view[:, PLY_INDEX]
            if validate:
                validate_block(f, p, m, z, str(path), base=done, soft_value=soft_value)
            lo = offset + done
            feats[lo:lo + k] = f
            pols[lo:lo + k] = p
            masks[lo:lo + k] = m
            zs[lo:lo + k] = z
            done += k
    return n


def load_shards(paths, validate: bool = True, *, soft_value: bool = False,
                aux: bool = False) -> Batchset:
    """Load a replay window that may mix `.bin` and legacy `.jsonl` shards.

    The window spans several iterations, so during the format transition both
    live side by side and neither may be dropped.

    `soft_value` is this RUN's value-target contract and reaches both formats.
    Default off, so every caller that does not ask for it keeps the exact
    z in {-1, 0, +1} check.
    """
    paths = [Path(p) for p in paths]
    if not paths:
        raise DataError("no shard paths given")
    bins = [p for p in paths if p.suffix == ".bin"]
    texts = [p for p in paths if p.suffix != ".bin"]

    _t0 = _time.time()
    headers = [_bin_header(p) for p in bins]
    counts = [h["recordCount"] for h in headers]
    total = sum(counts)
    feats = np.empty((total, FEATURE_LEN), dtype=np.float32)
    pols = np.empty((total, POLICY_SIZE), dtype=np.float32)
    masks = np.empty((total, POLICY_SIZE), dtype=np.float32)
    zs = np.empty(total, dtype=np.float32)
    offset = 0
    if soft_value:
        # Greppable, and printed exactly when the relaxation is live: the runlog
        # must be able to say which runs accepted continuous targets.
        print("QZTRAIN_SOFT_VALUE=1 accepting continuous z in [-1, 1] for this run",
              flush=True)
    aux_cols = None
    if aux:
        # Per-shard, because each sidecar is checked against ITS OWN shard's ply column;
        # a window-wide concatenation would let a sidecar from the wrong shard line up by
        # accident.
        aux_cols = {"margin": np.empty(total, dtype=np.float32),
                    "wall_map": np.empty((total, WALL_MAP_SIZE), dtype=np.float32),
                    "plies": np.empty(total, dtype=np.float32),
                    "weight": np.empty(total, dtype=np.float32)}
        aux_games = aux_weighted = 0
    for path, n in zip(bins, counts):
        ply_buf = np.empty(n, dtype=np.float32) if aux else None
        _read_bin_into(path, (feats, pols, masks, zs), offset, validate, soft_value,
                       ply_out=ply_buf)
        if aux:
            cols = read_aux_sidecar(path, n, ply_buf)
            for key in ("margin", "wall_map", "plies", "weight"):
                aux_cols[key][offset:offset + n] = cols[key]
            aux_games += cols["games"]
            aux_weighted += cols["audited"]
        offset += n
    if aux:
        if texts:
            raise DataError("auxiliary targets are a .bin-only path; this window mixes in "
                            f"{len(texts)} legacy jsonl shard(s), which carry no sidecar")
        # Greppable, and the number the first cluster run should be read against: capped
        # games legitimately carry weight 0, so weighted < total is expected, not a fault.
        print(f"QZTRAIN_AUX=1 {aux_games} games, {aux_weighted} of {total} records weighted "
              f"({total - aux_weighted} censored by ply cap)", flush=True)
    _t1 = _time.time()
    if bins:
        # Which SCHEMA the window is, in the runlog rather than in an operator's
        # head. A window that is part v1 and part v2 is legal and expected during
        # the cutover -- the two load identically here -- but "which shards
        # carried the state" is the question a later reanalyse pass has to answer
        # from the record, and a deleted worker's log is not a record.
        versions = {}
        for h in headers:
            key = f"v{h['version']}"
            versions[key] = versions.get(key, 0) + 1
        spread = ", ".join(f"{k}={versions[k]}" for k in sorted(versions))
        print(f"PHASE parse_bin {_t1-_t0:.1f}s for {total} records "
              f"in {len(bins)} shards [{spread}]"
              + ("" if validate else " (validation SKIPPED)"),
              flush=True)

    for path in texts:
        tf, tp, tm, tz = _read_jsonl_arrays(path, soft_value=soft_value)
        feats = np.concatenate([feats, tf]) if total else tf
        pols = np.concatenate([pols, tp]) if total else tp
        masks = np.concatenate([masks, tm]) if total else tm
        zs = np.concatenate([zs, tz]) if total else tz
        total = feats.shape[0]
    if texts:
        print(f"PHASE parse_jsonl {_time.time()-_t1:.1f}s for {len(texts)} legacy shards "
              f"({total} records total)", flush=True)
    if total == 0:
        raise DataError(f"no records in {len(paths)} shard(s)")

    _t2 = _time.time()
    features = torch.from_numpy(feats).reshape(-1, INPUT_PLANES, BOARD_ROWS, BOARD_COLS)
    print(f"PHASE stack {_time.time()-_t2:.1f}s", flush=True)
    src = f"{len(bins)} bin"
    if texts:
        src += f" + {len(texts)} jsonl"
    return Batchset(
        features,
        torch.from_numpy(pols),
        torch.from_numpy(masks),
        torch.from_numpy(zs),
        source=f"shards({src}):{paths[0].parent}",
        aux=None if aux_cols is None else {
            # Normalised here, once, so the head sees unit-scale targets and the loss
            # weights mean the same thing across runs. tanh on the margin because the
            # measured distribution is long-tailed (p50 5, p90 22, max 36) and a linear
            # target would spend most of its range on the rare blowouts.
            "margin": torch.tanh(torch.from_numpy(aux_cols["margin"]) / MARGIN_TANH_SCALE),
            "wall_map": torch.from_numpy(aux_cols["wall_map"]),
            "plies": torch.from_numpy(aux_cols["plies"]) / PLIES_SCALE,
            "weight": torch.from_numpy(aux_cols["weight"]),
        },
    )


def synthetic_records(count: int, seed: int = 0) -> list[dict]:
    """Well-formed random records. SYNTHETIC — the positions are noise and the
    targets are noise; this exercises the pipeline and teaches the network
    nothing about the game."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        features = rng.random(FEATURE_LEN, dtype=np.float32)
        mask = (rng.random(POLICY_SIZE) < 0.25).astype(np.float32)
        if mask.sum() == 0:
            mask[rng.integers(POLICY_SIZE)] = 1.0
        weights = rng.random(POLICY_SIZE).astype(np.float32) * mask
        policy = weights / weights.sum()
        out.append({
            "features": features.tolist(),
            "policyTarget": policy.tolist(),
            "legalMask": mask.tolist(),
            "z": int(rng.integers(-1, 2)),
            "synthetic": True,
        })
    return out


def synthetic_batchset(count: int, seed: int = 0) -> Batchset:
    records = synthetic_records(count, seed=seed)
    feats, pols, masks, zs = zip(*(parse_record(r, i) for i, r in enumerate(records, 1)))
    features = torch.from_numpy(np.stack(feats)).reshape(
        -1, INPUT_PLANES, BOARD_ROWS, BOARD_COLS)
    return Batchset(
        features,
        torch.from_numpy(np.stack(pols)),
        torch.from_numpy(np.stack(masks)),
        torch.from_numpy(np.stack(zs)),
        source=f"SYNTHETIC(n={count},seed={seed})",
    )


def train_step(model, optimizer, batch, weight_decay: float, amp_dtype=None,
               aux_weights: dict | None = None):
    """One optimiser step.

    Returns loss TENSORS, not floats. `float(t)` forces a device
    synchronisation, and doing that three times per step stalls the pipeline on
    every iteration -- the GPU can never run ahead of the Python loop. The
    caller converts only on the steps it actually logs.

    `aux_weights` turns on the auxiliary heads. When it is None this function takes the
    exact path it always took -- `model(features)`, two outputs, two losses -- so a
    control arm is not merely equivalent to the pre-aux trainer, it is the same code.
    """
    features, policy_target, legal_mask, z = batch[:4]
    aux_targets = batch[4] if len(batch) > 4 else None
    if aux_weights is not None and aux_targets is None:
        raise DataError("aux weights were given but the batch carries no aux targets")
    model.train()
    optimizer.zero_grad(set_to_none=True)

    # A CATEGORICAL HEAD IS TRAINED BY CROSS-ENTROPY, NOT MSE. `model(features)`
    # returns the softmax EXPECTATION -- one scalar, which is what serving wants --
    # and regressing that would throw away the distribution the head exists to learn,
    # while looking entirely healthy: the loss would fall, the value would track z, and
    # the arm would be a slower scalar head wearing 51 bins.
    categorical = bool(getattr(model, "value_bins", 0))

    def forward_and_losses():
        if categorical:
            # ONE trunk pass. Calling forward() and then value_logits() separately
            # would run the trunk twice and update every BatchNorm's running
            # statistics twice per step, so the served model would carry statistics
            # from batches it never saw -- silently.
            logits, value, bins = model.forward_with_value_logits(features)
            pl, _ = policy_value_loss(logits, value, policy_target, legal_mask, z)
            vl = categorical_value_loss(bins, z, model.value_support)
            if aux_weights is None:
                return pl, vl, None
            raise DataError(
                "auxiliary heads and a categorical value head are not wired together; "
                "each is a separate arm and combining them measures neither"
            )
        if aux_weights is None:
            logits, value = model(features)
            pl, vl = policy_value_loss(logits, value, policy_target, legal_mask, z)
            return pl, vl, None
        logits, value, margin, wall_map, plies = model.forward_with_aux(features)
        pl, vl = policy_value_loss(logits, value, policy_target, legal_mask, z)
        parts = aux_losses(margin, wall_map, plies,
                           aux_targets["margin"], aux_targets["wall_map"],
                           aux_targets["plies"], aux_targets["weight"])
        return pl, vl, parts

    if amp_dtype is None:
        policy_loss, value_loss, aux_parts = forward_and_losses()
    else:
        # bf16 autocast: master weights stay fp32, so the exported checkpoint is
        # unchanged in dtype. No GradScaler -- bf16 has fp32's exponent range and
        # does not need loss scaling the way fp16 does.
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            policy_loss, value_loss, aux_parts = forward_and_losses()
    decay = l2_penalty(model, weight_decay)
    total = policy_loss + value_loss + decay
    aux_detached = None
    if aux_parts is not None:
        for name, part in aux_parts.items():
            total = total + aux_weights.get(name, 0.0) * part
        aux_detached = {k: v.detach() for k, v in aux_parts.items()}
    total.backward()
    optimizer.step()
    if aux_detached is None:
        return policy_loss.detach(), value_loss.detach(), decay.detach()
    return policy_loss.detach(), value_loss.detach(), decay.detach(), aux_detached


def kl_stop(kl_recent, kl_window: int, steps_taken: int, min_steps: int,
            kl_target: float | None) -> bool:
    """Has the net absorbed the target to within `kl_target`?

    The decision rule for train-to-KL-threshold, kept here rather than inline in
    the server so it can be tested without a GPU, a checkpoint or a shard file.

    `kl_recent` is the trailing sequence of per-check KL readings. The test uses
    the MEAN of the last `kl_window` of them, never a single reading: KL here is
    (policy_loss - target_entropy) measured on one sampled batch, so it is a
    difference of two noisy per-batch means and individual batches dip well below
    the running level. Stopping on a single dip would end training at a random
    point that looks like convergence and is not.

    Returns False when `kl_target` is None, which is what keeps the fixed-step
    path untouched.
    """
    if kl_target is None:
        return False
    if steps_taken < min_steps:
        return False
    if kl_window <= 0 or len(kl_recent) < kl_window:
        return False
    window = kl_recent[-kl_window:]
    return sum(window) / len(window) <= kl_target


def parse_gpool_blocks(raw) -> tuple:
    """`QZ_GPOOL_BLOCKS`/--gpool-blocks: a comma-separated list of block indices.

    Empty or absent is the classic trunk. Parsed rather than accepted as a boolean so an
    arm states exactly which blocks it pooled, and the runlog records it.
    """
    if raw is None or raw == "" or raw is False:
        return ()
    if isinstance(raw, (list, tuple)):
        return tuple(int(x) for x in raw)
    text = str(raw).strip()
    if not text:
        return ()
    try:
        return tuple(int(part) for part in text.replace(" ", "").split(",") if part)
    except ValueError as exc:
        raise ValueError(f"gpool blocks must be comma-separated integers, got {raw!r}") from exc


def build_model(args) -> QuoridorZeroNet:
    return QuoridorZeroNet(
        channels=args.channels,
        blocks=args.blocks,
        gpool_blocks=parse_gpool_blocks(getattr(args, "gpool_blocks", None)),
        value_bins=int(getattr(args, "value_bins", 0) or 0),
    )


def load_init_optimizer(optimizer, args, device) -> None:
    """Restore Adam's moment estimates from the warm-start checkpoint.

    Carrying `v` forward is what makes an LR warmup unnecessary: the second-moment
    estimates already reflect this net's gradient scale, so Adam's own per-
    parameter step sizes are correct from step 0. Starting them at zero is the
    thing a warmup would be compensating for.

    Missing optimizer state is not fatal -- checkpoints written before this
    existed have none -- but it is announced, because a silent fall back to zero
    moments is exactly the failure this is here to prevent.
    """
    if args.init is None or not args.init.exists():
        return
    payload = torch.load(args.init, map_location="cpu", weights_only=False)
    state = payload.get("optimizer") if isinstance(payload, dict) else None
    if state is None:
        print("init: checkpoint carries NO optimizer state; Adam moments start at zero")
        if args.require_init_optimizer:
            raise SystemExit("--require-init-optimizer set but the checkpoint has none")
        return
    try:
        optimizer.load_state_dict(state)
    except (ValueError, KeyError) as exc:
        if args.require_init_optimizer:
            raise SystemExit(f"optimizer state did not load: {exc}") from exc
        print(f"init: optimizer state did not load ({exc}); moments start at zero")
        return
    # load_state_dict restores the saved lr too, so a --lr change would be
    # silently ignored. The flag must win: that is how the lr gets tuned.
    for group in optimizer.param_groups:
        group["lr"] = args.lr
    print(f"init: optimizer state restored, lr forced to {args.lr}")


HEAD_RESET_NEEDS_WARM_START = (
    "resetHeads/--reset-heads requires a warm start: there is no trained head to "
    "discard, so the flag would be a silent no-op and the arm would report itself "
    "as reset while running as its own control"
)


def _init_rms(model, name: str, tensor) -> float:
    """The rms this tensor would have AT INITIALISATION, so growth is readable.

    Torch initialises conv and linear weights and biases uniformly on
    +/-1/sqrt(fan_in), whose rms is 1/sqrt(3*fan_in); BatchNorm scales start at exactly
    1. Dividing by this makes ~1.0 mean "still at init" for EVERY tensor type, which a
    trunk-relative ratio does not: measured on a fresh net, correctly-initialised
    tensors span 0.00 (a zero-init bias) to 58.76 (a BatchNorm scale), so no threshold
    over that number means anything.
    """
    owner = name.rsplit(".", 1)[0] if "." in name else ""
    module = dict(model.named_modules()).get(owner)
    # _BatchNorm covers SyncBatchNorm too, which convert_sync_batchnorm produces and
    # which an isinstance list of the concrete classes silently misses.
    if isinstance(module, (nn.modules.batchnorm._BatchNorm, nn.LayerNorm, nn.GroupNorm)):
        return 1.0 if name.endswith("weight") else 0.0
    ref = getattr(module, "weight", None)
    if ref is None or ref.dim() < 2:
        return 0.0
    fan_in = ref[0].numel()
    return (1.0 / (3.0 * fan_in)) ** 0.5 if fan_in else 0.0


def lever_engagement(model, fresh_names, batch=None) -> dict:
    """Has the lever reached a state where it can affect what the network computes?

    TWO MEASURES, because one does not cover the failure modes. The first version of
    this function reported only magnitude against the trunk, and the claim that it would
    have caught all three of the wave's dead levers was WRONG -- measured, it catches
    one:

      nl-gpool  a zero-initialised gate really is a magnitude problem: rms 0.0019
                against trunk 0.0287. Magnitude catches it.
      nl-cat    a fresh categorical head reports magnitude 4.27x the trunk while its
                actual value output has sd 0.0010 against the champion's 0.77. The
                measure calls a maximally value-blind head four times healthier than
                the trunk.
      nl-reset  every freshly re-initialised head reports 2.9-4.3 on day one, because
                default init is fan-in scaled and healthy. Non-convergence is invisible
                to any magnitude.

    A green magnitude on the latter two would have been read as "the lever is engaged,
    so the null is real" -- the wrong conclusion, reached more confidently than before.
    So `function` reports what the network actually produces, which is the evidence that
    identified both: the value head's output spread and the policy's entropy. Pass a
    feature batch to get it; magnitude alone is reported without one.

    Pass the FULL sample -- (features, policy target, legal mask, z) -- rather than
    features alone and `function` also reports the policy KL, which is what the fit
    reduces and the only policy number comparable between two probes. Cross-entropy is
    floored by H(target), a property of the data; `target_entropy` in model.py makes the
    same point about the overfit check.

    Neither needs a GPU or any self-play. Both are properties of the checkpoint, and
    this function leaves the checkpoint exactly as it found it -- including the
    per-module training flags, which an earlier cut restored from the ROOT's flag and so
    returned a net carrying one BatchNorm in eval mode with that module in train mode.
    """
    state = model.state_dict()
    tensors, skipped = {}, {}
    for name in fresh_names:
        tensor = state.get(name)
        if tensor is None:
            skipped[name] = "not in the model's state_dict (renamed, or a typo)"
            continue
        if not tensor.is_floating_point() or tensor.numel() == 0:
            skipped[name] = "not a non-empty floating-point tensor"
            continue
        rms = tensor.float().pow(2).mean().sqrt().item()
        init = _init_rms(model, name, tensor)
        tensors[name] = {
            "rms": rms,
            # ~1.0 means "still where initialisation left it". None only when the tensor's
            # own init scale is zero (a BatchNorm bias); a zero-init GATE sits on a Linear
            # and so reads 0.0, which is the reading the gated-branch case relies on.
            "vs_init": (rms / init) if init > 0 else None,
        }

    out = {"tensors": tensors, "skipped": skipped}
    if batch is not None:
        # Either a full sample -- (features, policy target, legal mask, z, ...), what
        # data.sample() returns -- or bare features. The targets buy the KL; without
        # them only the unconditional shape of the output can be reported.
        if torch.is_tensor(batch):
            features, policy_target, legal_mask, value_target = batch, None, None, None
        else:
            features = batch[0]
            policy_target = batch[1] if len(batch) > 1 else None
            legal_mask = batch[2] if len(batch) > 2 else None
            value_target = batch[3] if len(batch) > 3 else None
        was_training = {name: mod.training for name, mod in model.named_modules()}
        model.eval()
        with torch.no_grad():
            logits, value = model(features)
            # MASKED, to match what the trainer optimises. policy_value_loss scores a
            # log-softmax over LEGAL actions; an entropy over all 209 counts illegal
            # ones the network is never asked about and never scored on.
            log_probs = (masked_log_softmax(logits, legal_mask) if legal_mask is not None
                         else torch.log_softmax(logits, dim=-1))
            entropy = -(log_probs.exp() * log_probs).sum(dim=-1).mean()
        for name, mod in model.named_modules():
            mod.train(was_training[name])
        function = {
            # The champion reads ~0.77 here; nl-cat read 0.032 and was called healthy
            # by magnitude alone.
            "value_sd": value.float().std().item(),
            "policy_entropy": entropy.item(),
        }
        if policy_target is not None:
            cross_entropy = -(policy_target * log_probs).sum(dim=-1).mean()
            floor = target_entropy(policy_target)
            function["policy_ce"] = cross_entropy.item()
            function["target_entropy"] = floor.item()
            function["policy_kl"] = (cross_entropy - floor).item()
            # WHAT A HEAD THAT LEARNED NOTHING WOULD SCORE. Every other number here is
            # relative to a reading of this same network, and for a freshly initialised
            # lever that reading IS the failure -- so "no worse than it started" is
            # satisfied by the null. These two are not: they come from the data alone
            # and say what uninformative looks like, whatever the network is doing.
            #
            # A uniform policy over the legal actions scores CE = log(n_legal), so its
            # KL is log(n_legal) - H(target).
            if legal_mask is not None:
                n_legal = legal_mask.sum(dim=-1).clamp_min(1.0).log().mean()
            else:
                n_legal = torch.tensor(float(logits.shape[-1])).log()
            function["uniform_kl"] = (n_legal - floor).item()
        if value_target is not None:
            # ...and a value head that emits the mean outcome scores var(z). The spread
            # statistic cannot say this: a head pinned to +-1 reads as maximally healthy
            # while being further from the truth than the random head it replaced.
            function["value_mse"] = ((value - value_target) ** 2).mean().item()
            function["target_value_var"] = value_target.float().var(unbiased=False).item()
        out["function"] = function
    return out


def _recalibrate_norms(model, data, generator, batch_size, symmetry, batches=20):
    """Re-estimate every BatchNorm's running statistics over fresh batches.

    A GRAFT CHANGES THE DISTRIBUTION ITS NEIGHBOURS NORMALISE. The fit restores the
    buffers of every module outside the wholly-new set, and the argument for that -- in
    train mode BatchNorm normalises by the BATCH, so these buffers never influence the
    fit -- is true of the fit and false of everything after it. What is SERVED runs in
    eval mode, on the running statistics, and a pooling branch grafted into the trunk
    moves the activations those statistics describe: measured on the real 128x15 trunk
    with the gate fitted at lr 1e-3, blocks.4.bn2.running_mean went from rms 0.045 to
    2.7-3.2, and the eval-mode policy KL read 29.8 against the champion's 0.75. The
    same parameters with re-estimated statistics read 0.78.

    So the restore is right and insufficient: the statistics have to be re-estimated,
    not kept. `momentum=None` makes each buffer the cumulative average over the batches
    seen, which is the standard recalibration; 20 batches is 1,280 positions at batch 64,
    enough for a mean and a variance and insensitive to the exact count.

    Only for a lever that reaches the trunk. A readout reset leaves the trunk's inputs
    exactly as they were, and re-estimating there would replace exact buffers with
    sampled ones for nothing.
    """
    norms = [m for m in model.modules()
             if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not norms:
        return 0
    was_training = {name: mod.training for name, mod in model.named_modules()}
    momenta = [m.momentum for m in norms]
    model.eval()
    for norm in norms:
        norm.reset_running_stats()
        norm.momentum = None
        norm.train()
    with torch.no_grad():
        for _ in range(batches):
            model(data.sample(batch_size, generator, symmetry)[0])
    for norm, momentum in zip(norms, momenta):
        norm.momentum = momentum
    for name, mod in model.named_modules():
        mod.train(was_training[name])
    return len(norms)


def fit_fresh_tensors(model, data, fresh_names, *, steps, lr, batch_size,
                      generator, symmetry=None, weight_decay=0.0, amp_dtype=None,
                      holdout, aux_weights=None, probe_batch=None) -> dict:
    """Train ONLY the freshly-initialised tensors, at their own rate, before the arm starts.

    WHY. The champion's recipe is a MAINTENANCE dose -- 1200 steps at 2e-5, chosen to
    keep a converged network from drifting. Applied unchanged to a network carrying new,
    randomly- or zero-initialised parameters it is far too small for them to reach a
    magnitude where they do anything, and three of the wave's four levers could not
    express themselves at all. After this step the arm can, and the thirty iterations
    that follow measure the lever rather than the recovery.

    IT RAISES ON A NAME IT DOES NOT RECOGNISE. The first version dropped unknown names
    and returned before its own log line, so a typo produced a run bit-identical to no
    fit at all, with nothing printed to say so -- an arm would then spend thirty
    iterations producing exactly the uninterpretable null this function exists to
    prevent. That is this project's most expensive failure shape, already on the record
    as the Dirichlet arm that was a silent no-op because a DTO dropped unknown keys, and
    the first version of the test codified it as intended.

    THE FIT'S OWN DOSE IS NOT the trainer's warm-start dose and is deliberately not
    gated by it. That ceiling (0.03) bounds how far a CONVERGED network may be moved;
    here everything except the new tensors is frozen, so the converged part cannot move
    at all. What the ceiling's rationale does still imply is that a fit can be driven
    too hard, so the fit is judged on what the network PRODUCES -- the value head's
    spread and the policy's entropy on a probe batch -- rather than on the training
    loss alone, which the damage itself can flatter.

    Everything else is restored exactly: parameters, their requires_grad, and every
    buffer outside the new modules. The model's training flag is restored from the
    root -- per-MODULE flags are not, so a net arriving with some modules in eval and
    some in train comes back uniformly in the root's mode. The generator is CHILDED,
    so the arm's data stream is not advanced relative to its control's.
    """
    # MATERIALISED FIRST. `named_parameters()` is a generator, so the natural caller
    # idiom is exhausted by the check below -- twelve valid names became zero, the
    # function returned "SKIPPED (0 fresh tensor(s))", and the arm ran unfitted. The
    # round-1 fail-open, relocated into the check written to close it.
    fresh_names = list(fresh_names)
    params = dict(model.named_parameters())
    unknown = [n for n in fresh_names if n not in params]
    duplicates = sorted({n for n in fresh_names if fresh_names.count(n) > 1})
    if duplicates:
        raise ValueError(
            "fit_fresh_tensors: duplicate names " + ", ".join(duplicates)
            + " -- Adam would step those tensors once per repeat, at a multiple of the "
              "stated rate"
        )
    if unknown:
        raise ValueError(
            "fit_fresh_tensors: not parameters of this model: " + ", ".join(sorted(unknown))
            + " -- a name that does not resolve is a typo or a renamed module, never a "
              "legitimate input, and silently skipping it produces an arm that reports "
              "a fitted lever and ran without one"
        )
    fresh = list(fresh_names)

    def engagement():
        return lever_engagement(model, fresh, batch=probe_batch)

    if not fresh or steps <= 0:
        before = engagement()
        print(f"[train] fitted init: NOTHING TO FIT ({len(fresh)} fresh tensor(s), "
              f"{steps} steps) -- THE ARM WILL RUN UNFITTED, at the maintenance dose. If "
              "this arm has a lever, its tensors were not named.", flush=True)
        # THE SAME KEYS AS EVERY OTHER RETURN. A caller that reads res["stranded_modules"]
        # to decide whether to warn must not raise KeyError on the one path that means
        # "nothing was fitted"; nothing adapts and nothing is stranded when there is no
        # fit, and those are the honest values. `after` is a COPY -- returning the same
        # object under two keys makes a caller that annotates one appear to have
        # annotated both.
        return {"steps": 0, "before": before, "after": copy.deepcopy(before),
                "loss": None, "adapting_modules": [], "stranded_modules": []}

    # A MODULE IS "NEW" WHEN EVERY PARAMETER IN ITS SUBTREE IS FRESH. Its buffers are
    # then left to adapt, and everything else's are put back. Keying the exemption to
    # the modules that DIRECTLY own a named parameter was wrong: naming only a branch's
    # gate -- the natural reading of "the lever" -- left the branch's own BatchNorm
    # statistics to be reverted to untrained defaults, so it was fitted against batch
    # statistics of variance ~0.33 and then served normalising by 1.0, contributing
    # about three times what was fitted, with nothing in the report distinguishing the
    # two cases.
    fresh_set = set(fresh)
    new_modules = set()
    for module_name, module in model.named_modules():
        owned = [n for n, _ in module.named_parameters()]
        if owned and all(
            (f"{module_name}.{n}" if module_name else n) in fresh_set for n in owned
        ):
            new_modules.add(module_name)
    # WHICH MODULES KEPT THEIR OWN STATISTICS -- and, more importantly, which ones
    # LOST them while sitting inside a branch that was otherwise fitted.
    #
    # Naming only a branch's gate (the natural reading of "the lever") leaves that
    # branch's BatchNorm out of the fresh set, so its statistics revert to untrained
    # defaults: it is fitted against batch statistics and then serves normalising by
    # 1.0. The previous cut reported this with the calmest line the function prints --
    # "no new module owns statistics" -- which reads as a clean result.
    #
    # THE RULE: flag a buffer-owning module that is not fresh when (i) at least one of
    # its parent's other parameter-owning children IS fresh -- something in this branch
    # is genuinely being fitted -- and (ii) every non-fresh child of that parent owns
    # buffers, i.e. the only things left unnamed are normalisers.
    #
    # The previous rule was "the ONLY non-fresh child", which failed both ways. A branch
    # with TWO un-named normalisers (bn_pre and bn_post around a zero-init fc) stranded
    # both and reported neither, because the count was 2. And a buffer-owning module
    # that is its parent's ONLY parameter-owning child satisfied "exactly one" with
    # nothing fresh anywhere near it, so it was flagged unconditionally with a message
    # asserting it "sits inside a branch you are fitting"; clause (i) is what rules that
    # out. Both halves are tested.
    #
    # Clause (ii) is what keeps a head reset quiet: the root's non-fresh children include
    # stem_conv, which owns no buffers, so the trunk's stem_bn is not reported as
    # stranded by heads that happen to be its siblings.
    children = {}
    for module_name, module in model.named_modules():
        parent = module_name.rsplit(".", 1)[0] if "." in module_name else ""
        if module_name and any(True for _ in module.named_parameters(recurse=False)):
            children.setdefault(parent, []).append(module_name)
    owns_buffers = {
        module_name: any(True for _ in module.named_buffers(recurse=False))
        for module_name, module in model.named_modules()
    }
    # "BEING FITTED" IS ANY FRESH PARAMETER, NOT ALL OF THEM. Keyed on `new_modules`
    # (wholly fresh), naming a branch's gate by ONE of its two tensors -- fc.weight and
    # not fc.bias -- left `fc` out of the fitted set, so its sibling BatchNorm had no
    # fresh sibling, nothing was reported, and that branch's statistics reverted to
    # untrained defaults in silence. That is R2's finding returning through the fix
    # for it.
    touched = {
        module_name
        for module_name, module in model.named_modules()
        if any((f"{module_name}.{n}" if module_name else n) in fresh_set
               for n, _ in module.named_parameters(recurse=False))
    }
    stranded = []
    for module_name, module in model.named_modules():
        if not module_name or module_name in new_modules:
            continue
        if not owns_buffers[module_name]:
            continue
        parent = module_name.rsplit(".", 1)[0] if "." in module_name else ""
        siblings = children.get(parent, [])
        if module_name not in siblings:
            continue
        if not any(s_name in touched for s_name in siblings):
            continue
        if all(owns_buffers[s_name] for s_name in siblings
               if s_name not in touched):
            stranded.append(module_name)

    adapting = sorted(m for m in new_modules
                      if m and any(True for _ in dict(model.named_modules())[m].buffers()))
    if adapting:
        print(f"[train] fitted init: modules NOT restored to their pre-fit statistics: "
              f"{', '.join(adapting)}", flush=True)
    if stranded:
        for module_name in sorted(stranded):
            print(f"[train] fitted init: WARNING {module_name} sits inside a branch you "
                  "are fitting but was NOT named, so its statistics revert to untrained "
                  "defaults -- it will serve normalising by values it was never fitted "
                  "against. Name every parameter of a new branch.", flush=True)

    fresh_params = [params[n] for n in fresh]
    fresh_ids = {id(p) for p in fresh_params}
    was_training = {name: mod.training for name, mod in model.named_modules()}
    frozen_grad = {n: p.requires_grad for n, p in model.named_parameters()}
    for param in model.parameters():
        param.requires_grad_(id(param) in fresh_ids)

    # A CHILD generator: the arm's data stream must not advance relative to its control's.
    # Seeded from the parent's INITIAL seed, which does not consume it. Drawing a value
    # to seed the child advanced the arm's own stream by one, so the arm and its control
    # no longer saw the same data -- a second difference, in a step whose entire purpose
    # is to introduce exactly one.
    child = torch.Generator(device=generator.device)
    child.manual_seed((generator.initial_seed() ^ 0x5F3759DF) & 0x7FFFFFFF)

    # THE FUNCTIONAL GUARD IS NOT OPT-IN. It was, and omitting `probe_batch` reproduced
    # the defect it was written to close: at lr 0.05 the fit returned normally while the
    # value head was left emitting a constant, because with no probe there is no
    # `function` to compare and the gate falls back to magnitude and loss. The suite
    # only caught it because that one call passed a probe explicitly, so the DEFAULT
    # path was the unguarded one.
    #
    # The function already holds `data`, so it builds its own. A separate generator, so
    # the probe costs the fit no draws and two arms with the same seed still fit
    # identically.
    # THE PROBE CARRIES ITS TARGETS, not features alone. The guard below judges the
    # policy by the KL it is minimising, and a features-only probe cannot produce one --
    # so a caller who supplies a bare tensor gets it UPGRADED to a full sample rather
    # than quietly dropping the clause, which is how the previous cut lost the whole
    # functional guard: `probe_batch=None` meant the default path was the unguarded one.
    # A BARE TENSOR, OR A SHORT TUPLE. Both cannot answer the guard -- the policy KL
    # needs the targets and the mask, the value MSE needs the outcomes -- and a probe of
    # length two produced an UNMASKED reading in silence while one of length one raised
    # KeyError from inside the guard, three hundred lines from the caller's mistake.
    if probe_batch is not None and (torch.is_tensor(probe_batch) or len(probe_batch) < 4):
        print("[train] fitted init: NOTE the probe given cannot answer the guard (it "
              "carries no targets, mask or outcomes); drawing a full sample instead",
              flush=True)
        probe_batch = None
    # THE PROBE COMES FROM DATA THE FIT NEVER TRAINS ON, and `holdout` has no default
    # because there is no safe one. Drawn from the fit's own corpus the probe certifies
    # memorisation: measured on a real champion and a real corpus, a head reset at
    # 3e-3 x 1200 read value MSE 1.016 -> 0.081 on an in-sample probe and 1.05 -> 0.827
    # on unseen games, where a blind head reads 1.17. Five of six real fits flipped from
    # accepted to refused once the probe was held out, and both gpool grafts had made
    # generalisation WORSE while reporting a fivefold improvement.
    #
    # The guard cannot make the split itself. A Batchset is positions with no game
    # boundaries, and consecutive plies of one game are near-duplicates, so holding out
    # rows at random leaks the answer. The caller reserves a shard; this asks for it.
    if holdout is data:
        raise ValueError(
            "fit_fresh_tensors: `holdout` is the same object as `data`, so the probe "
            "would be drawn from what the fit trains on -- which is what this argument "
            "exists to prevent. Reserve a shard the fit does not see."
        )
    # ...and it must not merely be a DIFFERENT OBJECT holding the same positions, which
    # is the shape a mistake here actually takes: loading the same shard twice. Thirty-two
    # held-out rows are projected onto a fixed random vector and looked for among the
    # fit's; the projection only nominates a candidate, and an 810-dimensional position
    # that is then EQUAL to it element for element is the same position, not a
    # coincidence.
    if hasattr(holdout, "features") and hasattr(data, "features"):
        with torch.no_grad():
            leak_gen = torch.Generator(device=holdout.features.device)
            leak_gen.manual_seed((generator.initial_seed() ^ 0x2545F491) & 0x7FFFFFFF)
            rows = min(32, len(holdout))
            idx = torch.randint(0, len(holdout), (rows,), generator=leak_gen,
                                device=holdout.features.device)
            flat_hold = holdout.features[idx].flatten(1).float()
            flat_fit = data.features.flatten(1).float()
            weights = torch.randn(flat_fit.shape[1], generator=leak_gen,
                                  device=flat_fit.device)
            # A LOOSE projection to find candidates, then an EXACT comparison of the
            # rows themselves. The two matmuls reduce in different orders, so identical
            # positions come out about 3e-5 apart in float32 -- against a 1e-6 threshold
            # this detected 2 of 32 genuinely identical rows, and would have passed a
            # partial overlap outright. The projection now only narrows the search.
            gaps = (flat_hold @ weights).unsqueeze(1) - (flat_fit @ weights).unsqueeze(0)
            candidates = gaps.abs().argmin(dim=1)
            shared = int(sum(
                bool(torch.equal(flat_hold[i], flat_fit[candidates[i]]))
                for i in range(flat_hold.shape[0])
            ))
        if shared:
            raise ValueError(
                f"fit_fresh_tensors: {shared} of {rows} sampled holdout positions also "
                "appear in the fit's data, so the probe would be scoring positions the "
                "fit trained on. A held-out set that overlaps is not held out -- reserve "
                "a shard rather than re-reading one."
            )

    if probe_batch is None:
        probe_gen = torch.Generator(device=generator.device)
        probe_gen.manual_seed((generator.initial_seed() ^ 0x9E3779B9) & 0x7FFFFFFF)
        # 2048, not the fit's batch size. The value error is a mean of squares over a
        # near-Bernoulli outcome and it settles slowly: measured, twelve draws of a
        # fixed network span 0.115 at 512 samples, 0.059 at 2048 and 0.029 at 8192,
        # against clauses that turn on a 30% difference. On a 64-sample probe -- what
        # this was -- a real champion's value ratio spans 0.38 to 0.95 while its
        # dataset-wide value is 0.585-0.679, so the guard was mostly measuring the draw.
        # It costs one forward pass, once.
        probe_batch = holdout.sample(max(2048, batch_size), probe_gen, None)

    # WHICH HEAD IS THE LEVER ON? Asked of the GRAPH, not of the names: a name-based
    # rule ("policy_*") is wrong for every trunk lever, and gpool feeds both heads.
    # `logits` having no grad_fn at all is the honest answer "none of them" -- with only
    # value-head parameters requiring grad the policy output is a constant of them.
    policy_fresh, value_fresh = [], []
    flags = {name: mod.training for name, mod in model.named_modules()}
    model.eval()
    probe_logits, probe_value = model(probe_batch[0])
    if probe_logits.requires_grad:
        grads = torch.autograd.grad(probe_logits.sum(), fresh_params,
                                    allow_unused=True, retain_graph=True)
        policy_fresh = [n for n, g in zip(fresh, grads) if g is not None]
    if probe_value.requires_grad:
        grads = torch.autograd.grad(probe_value.sum(), fresh_params,
                                    allow_unused=True, retain_graph=False)
        value_fresh = [n for n, g in zip(fresh, grads) if g is not None]
    del probe_logits, probe_value
    for name, mod in model.named_modules():
        mod.train(flags[name])

    # REACHABILITY IS DECIDED BEFORE THE FIT, because an unreachable tensor does not
    # produce a weak fit, it produces `RuntimeError: element 0 of tensors does not
    # require grad` on step one -- loud, but naming nothing and pointing at train_step.
    # The case is real and cheap to hit: aux heads are outside the graph entirely unless
    # `aux_weights` is given, and naming them without it left six of eight tensors at
    # exactly rms 0.0 with the function reporting a completed fit.
    if aux_weights is None:
        unreachable = [n for n in fresh
                       if n not in policy_fresh and n not in value_fresh]
        if unreachable:
            raise ValueError(
                "fit_fresh_tensors: " + ", ".join(sorted(unreachable)) + " reach "
                "neither the policy nor the value output, so no dose can move them. "
                "Auxiliary heads are outside the graph unless `aux_weights` is passed; "
                "otherwise the name belongs to a module this forward pass does not use."
            )

    # WHAT THE TENSORS STARTED AT, and how much gradient they ever saw. Both are needed
    # to say "this lever did not move", which is the condition this whole function
    # exists to prevent and which nothing here previously refused -- or even remarked
    # on. Accumulated as tensors, never floats: float() forces a device synchronisation
    # and doing it per step per tensor would stall the fit.
    start_values = {name: params[name].detach().clone() for name in fresh}
    grad_mass = {name: torch.zeros((), device=params[name].device) for name in fresh}


    # THE STATISTICS ARE RE-ESTIMATED BEFORE THE FIT TOO, for a trunk lever, so that
    # both readings describe a network normalised the same way. Without it `before` is
    # taken on whatever running statistics the checkpoint arrived with -- for a net
    # that has never trained, the (0, 1) defaults -- and `after` on re-estimated ones,
    # so the comparison carries a change that has nothing to do with the lever. On a
    # real champion this is nearly a no-op, because its statistics are already right;
    # on an untrained fixture it is the difference between measuring the fit and
    # measuring the recalibration.
    trunk_lever = bool(set(policy_fresh) & set(value_fresh))
    if trunk_lever:
        _recalibrate_norms(model, data, child, batch_size, symmetry)
    before = lever_engagement(model, fresh, batch=probe_batch)


    # Snapshot rather than eval-mode, because train_step() opens with model.train() and
    # destroys any split set up before it -- per-step too. Restoring is exact: in train
    # mode BatchNorm normalises by the BATCH, so these buffers never influence the fit.
    # That argument is specific to BatchNorm; a future module whose buffers enter the
    # train-mode forward would need its own.
    keep = {
        name: buf.clone() for name, buf in model.named_buffers()
        if not any(name.startswith(m + ".") for m in new_modules if m)
    }
    opt = torch.optim.Adam(fresh_params, lr=lr)
    losses = []
    for _ in range(steps):
        batch = data.sample(batch_size, child, symmetry)
        out = train_step(model, opt, batch, weight_decay, amp_dtype, aux_weights)
        # EVERY TERM THE OPTIMISER MINIMISES, not just policy and value. `out[:2]` is
        # those two; an aux lever's parameters feed NEITHER head, so with aux weights on
        # the quantity this traced was batch noise from two losses the fit was not
        # touching, and neither the NaN clause nor the rising-loss clause could say
        # anything about the loss it actually was. A NaN aux target then sailed through
        # every bound below, because each one compares against NaN and every such
        # comparison is False. `out[2]` is the weight-decay penalty, which is exactly
        # zero when weight_decay is 0 and is part of `total` when it is not; tracing it
        # is what makes "the traced loss" and "the objective" the same quantity, so
        # nothing the optimiser minimises can go non-finite unseen.
        traced = list(out[:3])
        if len(out) > 3 and out[3]:
            aux_parts = out[3].values() if hasattr(out[3], "values") else out[3]
            traced += [t for t in aux_parts if t is not None]
        losses.append(float(sum(float(t) for t in traced)))
        for name in fresh:
            grad = params[name].grad
            if grad is not None:
                grad_mass[name] += grad.detach().abs().sum()
    # Quintile MEANS, not the first and last steps. A single step is noisy enough that a
    # fit which drove its tensors to a thousand times their initialisation still ended on
    # a lower step-loss than it started -- measured, at lr 5.0. The tails are compared
    # instead, and a NaN anywhere is decisive on its own.
    span = max(1, steps // 5)
    first_loss = sum(losses[:span]) / span
    last_loss = sum(losses[-span:]) / span

    with torch.no_grad():
        live = dict(model.named_buffers())
        for name, saved in keep.items():
            if name in live:
                live[name].copy_(saved)
    for name, param in model.named_parameters():
        param.requires_grad_(frozen_grad[name])
    for name, mod in model.named_modules():
        mod.train(was_training[name])

    # ...AND THEN RE-ESTIMATED, for a lever that reaches the trunk. Restoring first and
    # recalibrating second is the order that matters: the restore puts back what the fit
    # perturbed through batch statistics, and the recalibration replaces what the GRAFT
    # invalidated. A tensor on both output paths is upstream of both heads, which is
    # what "in the trunk" means here.
    recalibrated = 0
    if trunk_lever:
        recalibrated = _recalibrate_norms(model, data, child, batch_size, symmetry)
        if recalibrated:
            print(f"[train] fitted init: re-estimated {recalibrated} BatchNorm "
                  "statistic(s) -- this lever reaches the trunk, so every normaliser "
                  "downstream of it was describing a distribution that no longer exists",
                  flush=True)

    after = engagement()
    # A WRECKED FIT IS LOUDEST IN THE MAGNITUDES, not the loss. Every number this
    # function reports goes UP as a fit is driven harder, so without a bound the only
    # signal is monotone in the damage. A tensor a hundred times its own initialisation
    # is not "engaged", it is destroyed, and the arm would self-play its first iteration
    # from that checkpoint.
    blown = {
        name: t["vs_init"] for name, t in after["tensors"].items()
        if t["vs_init"] is not None and t["vs_init"] > 100.0
    }
    # A tensor with NO init scale -- a normaliser bias, or a bare nn.Parameter, which is
    # the natural way to write a gate -- reports vs_init None and was skipped by the
    # bound entirely: 35 of this model's 114 parameters. A lever made of one BatchNorm
    # bias could be driven to rms 25 and pass while every magnitude line printed "n/a".
    # Those are judged on growth against their OWN pre-fit size instead.
    for name, t_after in after["tensors"].items():
        if t_after["vs_init"] is not None:
            continue
        rms_before = before["tensors"].get(name, {}).get("rms", 0.0)
        if rms_before > 0 and t_after["rms"] > 100.0 * rms_before:
            blown[name] = f"{t_after['rms'] / rms_before:.0f}x its pre-fit size"
        elif rms_before == 0 and t_after["rms"] > 10.0:
            blown[name] = f"rms {t_after['rms']:.3g} from zero"
    # THE FUNCTIONAL EVIDENCE DECIDES, because magnitude and loss both miss the failure
    # that matters. Measured at lr 0.05 on this fixture: the fit returns normally, the
    # largest tensor reads 11.95 against a bound of 100, the quintile loss IMPROVES --
    # and the value head is left emitting a constant, spread 0.000000. The loss test is
    # defeated by the divergence itself: the damage lands inside the first quintile, so
    # blow-up-then-plateau always "improves".
    #
    # This measure was added in the previous round precisely because magnitude misses
    # that, and then the guard was left deciding on magnitude. Round one's pattern, one
    # level up.
    # The probe is derived above whatever the caller passed, so `function` is always
    # present on both sides; indexing rather than .get() keeps an invariant this guard
    # depends on from failing quietly.
    fb, fa = before["function"], after["function"]
    # `before`, and only `before`. A `reference=` taking the champion's own reading was
    # offered here and was worse than useless: on a 512-sample probe a recovered head
    # lands within a few percent of the champion either way, so a 5% relative bar
    # refused correct fits -- with a message saying the head had "moved AWAY from the
    # outcomes" when it had landed on them. The bars that matter do not need it.
    ref = fb
    collapsed = None

    # A FRESH HEAD'S PRE-FIT READING IS THE DEFECT, so it cannot be the reference. This
    # is the previous round's finding one level out. That round fixed the DIRECTION of
    # the policy comparison -- KL rather than entropy -- and left it relative to the
    # pre-fit state, which for a re-initialised readout is a uniform policy and a blind
    # value head. "No worse than it started" is then satisfied by the null this whole
    # function exists to remove: measured on a converged champion, a head reset at the
    # maintenance dose (1200 steps, lr 2e-5) was ACCEPTED on 4 of 4 seeds at policy KL
    # 2.25-2.79 against a uniform policy's 2.45 and the champion's 0.28.
    #
    # So a fresh head is judged against what the DATA says uninformative looks like.
    # Both bars come from the probe's own targets and need no champion to compare with,
    # which matters: a reference the caller has to remember to pass is a reference the
    # caller can forget, and forgetting it would silently restore the behaviour above.
    # `reference` is accepted for the tighter comparison when a caller does have the
    # champion's reading, but nothing depends on it being given.
    #
    # HALF is the bar. The head must account for at least half the information the data
    # offers; at the maintenance dose the reset head scored 0.92-1.14 OF uniform, and a
    # recovered one scores 0.11.
    # ...and only when the pre-fit reading is ITSELF no better than uniform, which is
    # what says the reference cannot be trusted. A GRAFT -- a zero-initialised gate --
    # leaves the champion's policy exactly where it was, so `before` really is the
    # champion and the relative clause below is both exact and the right question: a
    # capacity lever is not asked to improve the policy, only not to damage it.
    # Applying the absolute bar to a graft as well refused a correct gpool fit outright.
    # ...and only when the READOUT is what is fresh. A tensor on the policy path but
    # not the value path is in the policy head; one on both is upstream of both, which
    # is a trunk lever. Recovering a blind policy is the job of a fit that replaced the
    # policy head; it is NOT the job of a fit that grafted a pooling branch onto a trunk
    # -- and applying the bar to the graft refuses every correct gpool fit whose net has
    # not converged, which includes every net this suite builds.
    policy_readout_fresh = [n for n in policy_fresh if n not in value_fresh]
    value_readout_fresh = [n for n in value_fresh if n not in policy_fresh]
    policy_was_blind = fb["policy_kl"] > 0.5 * fa["uniform_kl"]
    if policy_fresh:
        if (policy_readout_fresh and policy_was_blind
                and fa["policy_kl"] > 0.5 * fa["uniform_kl"]):
            collapsed = ("policy-uniform", f"the fitted policy is no better than uniform: KL "
                         f"{fb['policy_kl']:.4g} -> {fa['policy_kl']:.4g} against "
                         f"{fa['uniform_kl']:.4g} for a head that ignores the position "
                         f"entirely. Either the dose is too small to recover the head, "
                         f"or these targets carry no signal a policy can learn")
        elif fa["policy_kl"] > max(ref["policy_kl"], 1e-9) * 1.05:
            collapsed = ("policy-away", f"the policy moved AWAY from the data it was fitted to: KL "
                         f"{ref['policy_kl']:.4g} -> {fa['policy_kl']:.4g}")
    elif abs(fa["policy_entropy"] - fb["policy_entropy"]) > 1e-6 * max(
            abs(fb["policy_entropy"]), 1e-9):
        # NO FRESH TENSOR REACHES THE POLICY, so the policy must come out BIT-IDENTICAL,
        # and "entropy fell by less than a fifth" is not the check to make here -- on
        # this architecture it is not a check at all. A value-only or aux-only lever
        # cannot move the policy through any path the fit trains, so the loose bound was
        # unfireable: a tautology wearing a guard's clothes, which is the shape three of
        # these reviews have already caught.
        #
        # WHAT THIS CLAUSE IS ACTUALLY FOR is the split above it. The two branches are
        # chosen by `policy_fresh`, which is derived rather than declared, and a wrong
        # answer there silently picks the wrong reference. Equality makes that
        # self-reporting: break the detection and a head reset lands here, where the
        # policy plainly did move, and is refused instead of being waved through.
        #
        # It would also catch a genuine leak -- a buffer that should have been restored
        # and was not, R2's finding -- though on today's model no such case is
        # constructible, because a module whose buffers reach the policy has parameters
        # that reach it too. The tolerance is therefore not independently exercised.
        collapsed = ("policy-leak", f"a lever that feeds no policy parameter moved the policy anyway: "
                     f"entropy {fb['policy_entropy']:.8g} -> {fa['policy_entropy']:.8g}. "
                     f"Some state outside the fit changed -- a buffer that should have "
                     f"been restored, or a tensor shared with the trunk")

    # THE VALUE HEAD, on the same footing, and by its ERROR rather than its spread. The
    # spread is what nl-cat was judged by and it is fooled from both ends: a head pinned
    # to +-1 reads 0.98 -- maximally healthy -- while sitting further from the outcome
    # than the random head it replaced (MSE 0.253 -> 0.276, against a champion's 0.020).
    # Predicting the mean outcome scores var(z), so that is what uninformative is.
    # THE VALUE SIDE IS JUDGED BY WHERE IT LANDS, against var(z), and NOT by how far it
    # came from a random head.
    #
    # Keying it to the pre-fit reading made the verdict depend on the draw. A freshly
    # initialised readout starts anywhere from 0.98 to 1.19 of var(z) depending on its
    # init, so "reduced by 30%" is measured from a moving origin -- and a rule whose
    # threshold is a reduction separates the groups at that threshold BY CONSTRUCTION,
    # which is not evidence that it separated good heads from bad ones.
    #
    # It did not. Across 31 real fits on two pool champions (distill-001, h2-060) with a
    # game-level held-out probe, the two bands the reduction rule produced OVERLAP: it
    # accepted heads landing at 0.570-0.727 of var(z) and refused heads landing at
    # 0.708-0.850. It accepted 0.717 and refused 0.719 -- the same head, to the precision
    # that matters -- because they started from different inits. That verdict is about the
    # origin, not about the head the arm would go on to use.
    #
    # var(z) is a property of the data, which is the whole reason the policy side uses
    # log(n_legal): a head that emits the mean outcome scores it, so it is what "learned
    # nothing" means here, and `value_was_blind` below already keys on it.
    #
    # 0.75 sits above everything the reduction rule accepted (its worst was 0.727) and
    # below every fit it refused for landing badly. Four of its ten refusals -- 0.708,
    # 0.719, 0.743, 0.743 -- now pass, each of them a better head than one it accepted; a
    # fifth sits on the line at 0.750; nothing at 0.753 or worse passes.
    #
    # An ABSOLUTE bar is only safe because it is scoped. Round 6 tried one that was not,
    # and it refused the champion's own head on 44-56 of 60 real probes: on the probe
    # these 31 fits use, the champions read 0.698 and 0.883 of var(z), so a bar at 0.75
    # would refuse h2-060's own trained head outright. `value_readout_fresh` with
    # `value_was_blind` is what keeps the clause off a head that was never re-initialised.
    if collapsed is None and value_fresh:
        value_was_blind = fb["value_mse"] > 0.9 * fa["target_value_var"]
        if (value_readout_fresh and value_was_blind
                and fa["value_mse"] > 0.75 * fa["target_value_var"]):
            collapsed = ("value-unmoved",
                         f"the fitted value head is still close to knowing nothing: MSE "
                         f"{fb['value_mse']:.4g} -> {fa['value_mse']:.4g}, which is "
                         f"{fa['value_mse'] / max(fa['target_value_var'], 1e-9):.2f} of "
                         f"var(z) = {fa['target_value_var']:.4g}, where a head that emits "
                         f"the mean outcome scores 1.00 and a recovered one reaches "
                         f"0.57-0.73. The arm would spend thirty iterations recovering "
                         f"this readout instead of measuring the lever")
        elif fa["value_mse"] > max(ref["value_mse"], 1e-9) * 1.05:
            collapsed = ("value-away", f"the value head moved AWAY from the outcomes it was fitted "
                         f"to: MSE {ref['value_mse']:.4g} -> {fa['value_mse']:.4g}")
    elif collapsed is None and fa["value_mse"] > max(ref["value_mse"], 1e-9) * 1.05:
        # Nothing fresh feeds the value head, so `ref` really is the champion's reading
        # and the comparison is exact.
        collapsed = ("value-untouched", f"the fit damaged a value head it was not asked to touch: MSE "
                     f"{ref['value_mse']:.4g} -> {fa['value_mse']:.4g}")

    # DID THE LEVER ACTUALLY MOVE? Nothing here refused -- or even raised its voice --
    # when a named tensor sat still, and a lever that sits still is precisely the
    # uninterpretable null this function was written to prevent: nl-gpool's gates ended
    # a 25-step fit at 5e-10 of their own scale and the ordinary success line was
    # printed over it. Three ways it happens, all silent before: the dose is too small;
    # the tensor is multiplied by a zero-initialised weight and so has a mathematically
    # zero gradient; the tensor is an auxiliary head the loss never reaches because
    # `aux_weights` was omitted.
    rms_all = sorted(p.detach().float().pow(2).mean().sqrt().item()
                     for p in model.parameters() if p.numel())
    median_rms = rms_all[len(rms_all) // 2] if rms_all else 1.0
    # DID ANY GATE GROW? The bar belongs to the LEVER, not to each tensor in it. The
    # real gpool lever is three blocks, and at a dose that plainly works two of them
    # reach 0.14-0.52 while the third sits at 0.03 -- measured on the real trunk, where
    # that fit also improved the champion's policy KL (0.907 -> 0.770) and value error
    # (0.608 -> 0.244). Refusing because the weakest gate is small calls a lever dead
    # that is demonstrably alive; the arm is its own control only when NOTHING grew.
    # The ones that did not are still named, because a branch that never switches on is
    # worth knowing about when the arm's number comes back null.
    zero_init = [n for n in fresh
                 if before["tensors"].get(n, {}).get("vs_init") == 0.0]
    any_gate_grew = any((after["tensors"].get(n, {}).get("vs_init") or 0.0) >= 0.1
                        for n in zero_init)
    if zero_init and any_gate_grew:
        asleep = [n for n in zero_init
                  if (after["tensors"].get(n, {}).get("vs_init") or 0.0) < 0.1]
        if asleep:
            print("[train] fitted init: WARNING these gates stayed near zero while "
                  "others grew, so their branches contribute almost nothing: "
                  + ", ".join(sorted(asleep)), flush=True)
    inert = {}
    for name in fresh:
        scale = _init_rms(model, name, params[name])
        if not scale:
            scale = before["tensors"].get(name, {}).get("rms") or median_rms
        moved = (params[name].detach() - start_values[name]).float()
        moved = moved.pow(2).mean().sqrt().item()
        # NaN COMPARES FALSE AGAINST EVERYTHING, so a tensor that has gone non-finite
        # passes every bound below and every magnitude bound above by default. It is
        # named here rather than left to a comparison that cannot fire. With the whole
        # objective traced above, a NaN that came through the loss refuses there first;
        # this is the backstop for non-finiteness the loss never saw -- an update the
        # optimiser itself produced -- and it is here because that failure is SILENT.
        after_rms = after["tensors"].get(name, {}).get("rms")
        if after_rms is not None and not math.isfinite(after_rms):
            inert[name] = ("went non-finite during the fit -- every magnitude bound "
                           "compares False against NaN, so nothing below would say so")
            continue
        started_at_zero = (before["tensors"].get(name, {}).get("vs_init") == 0.0)
        grew_to = after["tensors"].get(name, {}).get("vs_init")
        if float(grad_mass[name]) == 0.0:
            inert[name] = ("never received a non-zero gradient -- it is not on any path "
                           "the loss reaches, or it is multiplied by a zero")
        elif started_at_zero and grew_to is not None and grew_to < 0.1 and not any_gate_grew:
            # A ZERO-INITIALISED TENSOR IS THE LEVER ITSELF -- a gate whose whole job is
            # to grow away from nothing -- and displacement against its own scale is far
            # too weak a bar for it. On the real 128x15 trunk the gpool gates read
            # vs_init 0.027-0.039 after 100 maintenance-dose steps, which is the arm
            # that produced no interpretable result; a dose that works puts them at
            # 0.31-0.49. The bound sits between, with a factor of three either side.
            inert[name] = (f"started at zero and reached only {grew_to:.3g} of its own "
                           f"initialisation scale -- the branch it gates still "
                           f"contributes almost nothing, so the arm would be its own "
                           f"control")
        elif moved <= 1e-3 * scale:
            inert[name] = (f"moved by rms {moved:.3g}, {moved / scale:.1e} of its own "
                           f"scale -- the dose is too small to engage it")
    # A 5% margin. Without one, `last > first` fires on noise: at lr 1e-9 -- a fit that
    # does nothing at all -- it refused 7 of 12 seeds, and the message then told the
    # caller their fit was "driven too hard". A lever that is hard to move is this
    # function's whole subject, so it must not be reported as the opposite.
    rose = last_loss > first_loss * 1.05
    has_nan = any(l != l for l in losses)
    # EVERY CLAUSE THAT FIRED, NAMED. Reporting only the first hid the rest, and a
    # single-message guard cannot be mutation-tested clause by clause: sibling clauses
    # fire together on any fixture strong enough to trip one, so deleting a bound left
    # the suite green on a message produced by its neighbour. The names are the
    # contract the tests assert against.
    reasons = []
    if has_nan:
        reasons.append(("nan", f"loss {first_loss:.4f} -> {last_loss:.4f} went NaN"))
    if collapsed is not None:
        reasons.append(collapsed)
    if blown:
        reasons.append(("blow-up", f"tensors at >100x their initialisation: {blown}"))
    if rose:
        reasons.append(("rising-loss", f"loss {first_loss:.4f} -> {last_loss:.4f}"))
    diverged = bool(reasons)
    print(f"[train] fitted init: {steps} steps at lr {lr} on {len(fresh)} fresh tensor(s); "
          f"loss {first_loss:.4f} -> {last_loss:.4f}", flush=True)
    for name in sorted(after["tensors"]):
        b = before["tensors"][name]["vs_init"]
        a = after["tensors"][name]["vs_init"]
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
        print(f"[train]   {name}: rms vs init {fmt(b)} -> {fmt(a)}", flush=True)
    # EVERY NUMBER THE GUARD DECIDES ON, on the success path too. The entropy and the
    # KL are what refuse a policy-side fit, and neither appeared here: a run whose fit
    # passed left no record of the quantity that would have failed it.
    print(f"[train]   value sd {fb['value_sd']:.4f} -> {fa['value_sd']:.4f}", flush=True)
    print(f"[train]   policy entropy {fb['policy_entropy']:.4f} -> "
          f"{fa['policy_entropy']:.4f}; KL {fb['policy_kl']:.4f} -> {fa['policy_kl']:.4f} "
          f"(H(target) {fa['target_entropy']:.4f}); "
          f"{len(policy_fresh)} of {len(fresh)} fresh tensor(s) feed the policy",
          flush=True)
    if diverged:
        detail = "; ".join(text for _, text in reasons)
        raise ValueError(
            f"fit_fresh_tensors: the fit diverged "
            f"[clauses: {', '.join(name for name, _ in reasons)}] ({detail}). "
            "Driven too hard it grows "
            "the new tensors AND wrecks the network, and every magnitude reported goes "
            "UP with the damage. Lower the rate or the step count -- unless EVERY dose "
            "is refused on this same clause, which says the lever is wrong for this "
            "checkpoint rather than the dose: measured, the gpool graft degrades "
            "distill-001's held-out value head at all four doses tried."
        )
    if inert:
        listed = "; ".join(f"{name}: {why}" for name, why in sorted(inert.items()))
        raise ValueError(
            f"fit_fresh_tensors: the fit did not engage {len(inert)} of {len(fresh)} "
            f"named tensor(s) -- {listed}. An arm started from here runs thirty "
            "iterations and measures the recovery of a lever that never fired, which "
            "is the uninterpretable null this step exists to remove. RAISE the rate or "
            "the step count and re-run, then CHECK THE REPORTED KL AND MSE rather than "
            "the magnitudes: clearing this floor is necessary and not sufficient, and "
            "the ceiling above refuses the other end. A tensor that never sees a "
            "gradient is a wiring fault and no dose will move it."
        )
    return {"steps": steps, "before": before, "after": after,
            # `span` is in the return value so a caller -- and the suite -- can tell a
            # quintile mean from a single step. Reduced to 1 the tails are step losses
            # again, which is the noise R2 measured: a fit that drove its tensors to a
            # thousand times their initialisation still ended on a lower step-loss than
            # it started. Nothing could see the difference from outside.
            "loss": {"first": first_loss, "last": last_loss, "span": span},
            # In the RETURN VALUE, not only the log: a caller cannot assert on a print,
            # and no run ledger can record one.
            "adapting_modules": sorted(adapting), "stranded_modules": sorted(stranded)}


def apply_head_reset(model, optimizer, *, requested: bool, warm_started: bool) -> list:
    """Re-initialise the readouts and forget their Adam moments. One implementation.

    BOTH callers come through here -- train.py's CLI and the inference server's
    POST /train -- because they had two, and the two disagreed in the way that
    matters. The CLI refused a reset without a warm start; the server's copy was
    nested inside `if init:` and so ACCEPTED the flag and dropped it, with no error
    and nothing in the reply. An arm launched that way runs thirty iterations
    labelled "reset", reads as a clean null for the primacy-bias hypothesis, and
    leaves no record anywhere that the lever never fired. The server path is the one
    the cluster actually uses; the CLI path the orchestrator calls "a python
    invocation that no longer exists".

    That is this project's most expensive failure shape -- a knob that looks armed
    and does nothing -- and the fix is not a second check but a single one.

    Raises ValueError -- NOT SystemExit -- when asked to reset without a warm
    start. The server calls this inside a thread-pool executor whose result is
    awaited under `except Exception`, and SystemExit is a BaseException: it would
    propagate through the future, through Task.__step and Handle._run (both of
    which re-raise it specially), out of run_forever, and TERMINATE THE SERVING
    PROCESS instead of returning a 500. That path is reachable by a single
    mis-set knob -- QZ_RESET_HEADS_ITER=0, where iteration 0 has no checkpoint --
    so the refusal has to be an ordinary error. The CLI converts it back.
    """
    if not requested:
        return []
    if not warm_started:
        raise ValueError(HEAD_RESET_NEEDS_WARM_START)
    names = model.reset_heads()
    dropped = drop_head_optimizer_state(optimizer, model, names)
    print(f"[train] heads RE-INITIALISED: {len(names)} tensors, {dropped} Adam moment "
          f"sets dropped; trunk and its moments kept", flush=True)
    return names


def drop_head_optimizer_state(optimizer, model, reset_names) -> int:
    """Forget Adam's moments for the re-initialised heads. Returns how many were dropped.

    A function rather than four lines inline because the test must exercise THIS code
    and not a copy of it. The campaign spent a morning on a guard that tested its own
    inlined re-implementation of the shipping hash and therefore stayed green while the
    real one was reverted to the bug it existed to catch.

    Kept moments would apply the old head's per-parameter step sizes to freshly random
    weights. Dropped, Adam re-estimates them over the next few steps exactly as it does
    for any new parameter. The trunk's moments are deliberately left alone: they are the
    half of the warm start this lever is preserving.
    """
    if not reset_names:
        return 0
    by_name = dict(model.named_parameters())
    dropped = sum(optimizer.state.pop(by_name[n], None) is not None for n in reset_names)
    print(f"init: dropped Adam moments for {dropped} of {len(reset_names)} reset head "
          f"tensors; trunk moments kept")
    return dropped


def load_init_weights(model: QuoridorZeroNet, args) -> bool:
    """Warm-start `model` from `args.init`. Returns whether a load actually happened.

    THE RETURN VALUE IS A SAFETY SIGNAL, not a convenience. The corpus-scale gate
    needs to know warm from cold, and it used to re-derive that from
    `args.init.exists()` at its own call site, 53 lines and one multi-second
    `load_shards` later. Deleting or rotating the checkpoint in that window -- a
    weights prune, or filesystem attribute-cache staleness on the shared volume, which this project
    has been bitten by -- made a genuinely warm-started net read as COLD and take
    the 25.0 limit instead of 2.0, in the 11-15 epoch band that walked qz5 and qz6
    off their solutions. A signal re-derived from a mutable external source is not
    the same signal.

    AlphaZero's improvement loop is a ratchet: iteration N's network starts from
    N-1's and is refined on games N-1 played. Training a fresh network every
    iteration instead makes the loop a fixed-point iteration -- the net is only
    ever as good as what `--steps` from random can extract from one replay window,
    and the games it then generates are no better, so the whole thing settles at a
    level and stays there. That is what run qz5 did: 280 iterations after the
    bootstrap tether was removed, win rates against all three opponents had slopes
    statistically indistinguishable from zero.

    A missing warm start is invisible in the loss curve, because a fresh net's
    start-of-training loss looks like a fresh net's loss whether or not one was
    intended. Hence `--require-init`: from iteration 1 the orchestrator demands
    the load, so a broken path fails the iteration instead of quietly costing a
    run.
    """
    if args.init is None:
        if args.require_init:
            raise SystemExit("--require-init was set but no --init was given")
        print("init: FRESH random weights (no --init)")
        return False
    if not args.init.exists():
        message = f"--init checkpoint does not exist: {args.init}"
        if args.require_init:
            raise SystemExit(message)
        print(f"init: {message}; falling back to fresh weights")
        return False

    payload = torch.load(args.init, map_location="cpu", weights_only=True)
    state = payload.get("model", payload)
    # Strict everywhere it was strict before: a shape or key mismatch means the
    # architecture moved under us, and silently loading the overlap would warm-start part
    # of a net and randomise the rest -- worse than either alternative and hard to see.
    #
    # The ONE relaxation is the auxiliary heads, and it is deliberate: an aux arm seeds
    # from a CHAMPION checkpoint, which has no aux parameters, so plain strict loading
    # would refuse it at iteration 1 and the experiment could never start. Missing aux
    # keys keep their zero init; a missing trunk parameter and an unexpected key are both
    # still fatal. See model.load_state_dict_with_aux.
    fresh = load_state_dict_with_aux(model, state)["fresh_aux"]
    if fresh:
        heads = sorted({k.split(".")[0] for k in fresh})
        print(f"init: auxiliary heads start fresh (zero-init): {', '.join(heads)}")
    channels = payload.get("channels")
    blocks = payload.get("blocks")
    if channels is not None and channels != args.channels:
        raise SystemExit(f"--init has {channels} channels, --channels says {args.channels}")
    if blocks is not None and blocks != args.blocks:
        raise SystemExit(f"--init has {blocks} blocks, --blocks says {args.blocks}")
    print(f"init: warm-started from {args.init}")
    return True


def run_bench(model, device) -> None:
    model.eval()
    print(f"parameters: {model.parameter_count():,}")
    with torch.no_grad():
        for batch in (1, 256):
            x = torch.rand(batch, INPUT_PLANES, BOARD_ROWS, BOARD_COLS, device=device)
            for _ in range(5):
                model(x)
            if device.type == "mps":
                torch.mps.synchronize()
            reps = 50 if batch == 1 else 10
            start = time.perf_counter()
            for _ in range(reps):
                model(x)
            if device.type == "mps":
                torch.mps.synchronize()
            elapsed = (time.perf_counter() - start) / reps
            print(f"forward batch {batch:>3}: {elapsed * 1e3:8.3f} ms "
                  f"({elapsed * 1e3 / batch:.4f} ms/position)")


def run_overfit(model, device, args) -> bool:
    """The real proof the pipeline learns: one fixed tiny batch, a few hundred
    steps. If the loss does not fall substantially, the pipeline is broken."""
    data = synthetic_batchset(args.overfit_size, seed=1234).to(device)
    batch = data.all()
    # The policy cross-entropy cannot fall below the entropy of the target
    # distributions, so the quantity that proves learning is the KL gap
    # CE - H(target), which a memorising network drives toward zero.
    floor = float(target_entropy(batch[1]))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"fixed batch: {len(data)} SYNTHETIC records; "
          f"policy CE floor H(target) = {floor:.4f}")
    first = None
    for step in range(args.steps):
        p, v, _ = train_step(model, optimizer, batch, weight_decay=0.0)
        if first is None:
            first = (p, v)
        if step % max(1, args.steps // 10) == 0 or step == args.steps - 1:
            print(f"  step {step:>4}  policy {p:.4f} (KL {p - floor:.4f})  value {v:.6f}")
    last = (p, v)
    print(f"\noverfit start: policy {first[0]:.4f} (KL {first[0] - floor:.4f})  "
          f"value {first[1]:.4f}")
    print(f"overfit end:   policy {last[0]:.4f} (KL {last[0] - floor:.4f})  "
          f"value {last[1]:.6f}")
    ok = ((last[0] - floor) < (first[0] - floor) * 0.25
          and last[1] < max(first[1] * 0.05, 1e-4))
    print("VERDICT: " + ("loss dropped substantially — pipeline learns"
                         if ok else "LOSS DID NOT DROP — PIPELINE IS BROKEN"))
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Quoridor Zero Stage 4 training")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, nargs="+", metavar="SHARD",
                        help="self-play shard file(s): .bin (binary) or .jsonl (legacy)")
    source.add_argument("--data-list", type=Path, metavar="FILE",
                        help="file holding one shard path per line (avoids a huge argv "
                             "when the replay window spans hundreds of shards)")
    source.add_argument("--synthetic", type=int, metavar="N",
                        help="fabricate N well-formed random records (teaches nothing real)")
    parser.add_argument("--no-validate", action="store_true",
                        help="skip the record-contract checks on binary shards "
                             "(measurement only — never in a real run)")
    parser.add_argument("--soft-value", action="store_true",
                        help="accept continuous value targets in [-1, 1] instead of "
                             "requiring z in {-1, 0, +1}. For a value-distillation "
                             "corpus, whose z is a search's root value rather than a "
                             "game outcome. Per run and off by default: the exact "
                             "check is the only thing standing between a misaligned "
                             "shard and a run that looks healthy.")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--no-amp", action="store_true",
                        help="disable bf16 autocast / channels_last (fp32 reference path)")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--augment", choices=SYMMETRY_CHOICES, default=None,
                        help="per-sample symmetry augmentation: mirror (2-fold) or group (4-fold)")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--channels", type=int, default=DEFAULT_CHANNELS)
    parser.add_argument("--blocks", type=int, default=DEFAULT_BLOCKS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="where to WRITE the trained checkpoint")
    parser.add_argument("--init", type=Path, default=None,
                        help="checkpoint to warm-start FROM. Without it every iteration "
                             "trains a freshly initialised net, so nothing accumulates "
                             "across iterations and the loop has no improvement ratchet.")
    parser.add_argument("--require-init-optimizer", action="store_true",
                        help="fail if --init carries no optimizer state, rather than "
                             "silently starting Adam's moments at zero")
    parser.add_argument("--reset-heads", action="store_true",
                        help="After warm-starting, re-initialise the policy and value "
                             "heads and drop THEIR optimizer moments; keep the trunk and "
                             "its moments. Tests whether the loop is stuck in the basin "
                             "it was seeded from (primacy bias) rather than out of data.")
    parser.add_argument("--gpool-blocks", default=None,
                        help="Comma-separated block indices carrying a global-pooling "
                             "bias, e.g. 4,9,14. Empty (default) is the classic trunk.")
    parser.add_argument("--value-bins", type=int, default=0,
                        help="Bins for a categorical value head trained by "
                             "cross-entropy. 0 (default) is the scalar tanh head.")
    parser.add_argument("--require-init", action="store_true",
                        help="fail if --init is missing or unreadable instead of silently "
                             "falling back to a fresh net. The orchestrator sets this from "
                             "iteration 1 on, because a silent fallback is exactly the "
                             "failure that is invisible in the loss curve.")
    parser.add_argument("--bench", action="store_true", help="param count + forward timings")
    parser.add_argument("--overfit", action="store_true", help="fixed-batch overfit check")
    parser.add_argument("--overfit-size", type=int, default=32)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    print(f"device: {device.type}")
    model = build_model(args).to(device)
    warm_started = load_init_weights(model, args)
    # AFTER the load, not instead of it: the trunk must arrive warm, and only the
    # readouts are discarded. Refused on a cold start, where it would be a no-op that
    # silently reads as a configured arm -- the failure mode this campaign keeps paying
    # for is a knob that looks armed and did nothing.
    # Fail fast, before minutes of shard loading, using the SAME predicate the real
    # call below enforces -- an early check with its own rule is a rule that drifts.
    if args.reset_heads and not warm_started:
        raise SystemExit(HEAD_RESET_NEEDS_WARM_START)

    if args.bench:
        run_bench(model, device)
        if not (args.overfit or args.data or args.synthetic):
            return 0

    if args.overfit:
        ok = run_overfit(model, device, args)
        if args.checkpoint:
            torch.save({"model": model.state_dict(), "synthetic": True}, args.checkpoint)
            print(f"checkpoint (SYNTHETIC-TRAINED): {args.checkpoint}")
        return 0 if ok else 1

    if args.data or args.data_list:
        paths = list(args.data) if args.data else [
            Path(line) for line in
            args.data_list.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        data = load_shards(paths, validate=not args.no_validate,
                           soft_value=parse_soft_value(args.soft_value or None))
    elif args.synthetic:
        data = synthetic_batchset(args.synthetic, seed=args.seed)
    else:
        parser.error("one of --data, --data-list, --synthetic, --bench or --overfit is required")
    print(f"data: {len(data)} records from {data.source}")
    if data.source.startswith("SYNTHETIC"):
        print("WARNING: synthetic data. Any resulting weights are noise-fitted "
              "and have no playing strength.")

    # The same gate /train applies, on the CLI path -- which is the path the incident
    # actually came in on. Defining the function in this module is not applying it: the
    # only call site was the HTTP handler, so
    #
    #     train.py --data-list window.txt --init parent.pt --steps 3000 --batch-size 256
    #
    # over a 7,210-position corpus reproduced the 106.5-epoch shape and trained to
    # completion, with no refusal and nothing in the log to say a guard existed. That
    # is also exactly what `orchestrate.mjs` spawns, and its own defaults are
    # steps=3000 and batchSize=256. A guard covering one of two paths reads as coverage
    # and is not one.
    #
    # SYNTHETIC is exempt: it already announces that its weights are noise, it exists to
    # smoke-test the loop shape, and over-walking a generated corpus destroys nothing.
    # `--overfit` and `--bench` never reach here; both return above.
    if not data.source.startswith("SYNTHETIC"):
        # THE FACT OF THE LOAD, not a re-derivation of it. Two wrong versions preceded
        # this one, in opposite directions:
        #
        #   `args.init is not None`  -- `load_init_weights` warns and continues with a
        #     RANDOM net when the path does not exist, so a typo made a genuinely cold
        #     run judged under the warm limit, refusing the shipped 4000-step recipe at
        #     15.3 epochs while citing a parent checkpoint that was never loaded.
        #   `args.init.exists()`     -- re-asks the FILESYSTEM 53 lines and one
        #     multi-second `load_shards` after the load. Delete or rotate the checkpoint
        #     in that window and a genuinely warm net reads as cold and takes the 25.0
        #     limit instead of 2.0. That inverts the safe direction, into the 11-15
        #     epoch band that walked qz5 and qz6 off their solutions.
        #
        # `load_init_weights` already knows. Asking anything else is a chance to be
        # wrong.
        warm = warm_started
        epochs = check_corpus_scale(len(data), args.steps, args.batch_size, warm_start=warm)
        print(f"QZTRAIN_SCALE positions={len(data)} steps={args.steps} "
              f"batch={args.batch_size} epochs={epochs:.3f} warm={warm} "
              f"allowEpochs=None", flush=True)
        # After the scale line, before the optimizer: the corpus-scale gate bounds how
        # many times a run walks the corpus, this one bounds how far it moves the net.
        dose = check_training_dose(args.steps, args.lr, warm_start=warm)
        print(f"QZTRAIN_DOSE steps={args.steps} lr={args.lr:.3g} dose={dose:.4g} warm={warm}",
              flush=True)
    symmetry = Symmetry(args.augment, device) if args.augment else None
    if symmetry is not None:
        print(f"QZTRAIN_AUGMENT mode={symmetry.mode} elements={len(symmetry.elements)}", flush=True)

    _t = _time.time(); data = data.to(device)
    print(f"PHASE to_device {_time.time()-_t:.1f}s", flush=True)
    # channels_last suits conv trunks on tensor cores; the board is 9x9 so the
    # layout conversion is trivial next to what it saves in the convolutions.
    # bf16 autocast and channels_last were tried and MEASURED WORSE here:
    # 24.3 ms/step against fp32's 21.2 at batch 256 on a datacenter GPU. This model is
    # launch-overhead-bound, not compute-bound -- step time is ~20 ms whether the
    # batch is 256 or 1024 -- so casting adds work without any tensor-core win to
    # collect. Keep fp32 unless the batch grows enough to become compute-bound.
    # tf32 is free and does help the matmuls in the heads.
    amp_dtype = None
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    generator = torch.Generator(device=device.type).manual_seed(args.seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    load_init_optimizer(optimizer, args, device)
    # Adam's moments for a re-initialised head describe the OLD head's gradient scale.
    # Kept, they would apply the champion's per-parameter step sizes to random weights;
    # dropped, Adam re-estimates them over the next few steps the way it does for any
    # fresh parameter. The trunk's moments are deliberately untouched -- that is the half
    # of the warm start being preserved.
    try:
        apply_head_reset(model, optimizer, requested=bool(args.reset_heads),
                         warm_started=warm_started)
    except ValueError as exc:
        # A CLI exits with a message; only the server needs the ordinary exception.
        raise SystemExit(str(exc)) from exc
    log_every = max(1, args.steps // 20)
    _tloop = _time.time()
    for step in range(args.steps):
        batch = data.sample(args.batch_size, generator, symmetry)
        p, v, d = train_step(model, optimizer, batch, args.weight_decay, amp_dtype)
        if step % log_every == 0 or step == args.steps - 1:
            # H(target) is the FLOOR of the policy cross-entropy, so the only
            # learnable part of it is the KL gap CE - H(target). Raw CE hid a
            # floor-pinned target for six runs: it read a perfectly ordinary
            # 2.0-2.4 the whole time while KL sat at ~0 and there was nothing in
            # the data to learn. Same quantity, same names, as the --overfit path.
            #
            # Computed HERE, inside the logging branch, and only from this
            # batch's target: it costs one extra device op and it rides the
            # synchronisation this branch already pays for. On the 19-in-20 steps
            # that are not logged, neither happens -- see train_step's docstring
            # for why a per-step sync is not affordable. Stacking the four
            # scalars means ONE .tolist() sync instead of four separate float()s.
            h = target_entropy(batch[1])
            pf, vf, df, hf = torch.stack((p, v, d, h)).tolist()
            # The new fields are APPENDED, never inserted. The orchestrator parses
            # this line with awk anchored on /^step +[0-9]+ +policy/, reads $4 as
            # the policy loss and $6 as the value loss positionally, and finds the
            # KL by scanning for a field equal to the literal `kl` and taking the
            # next one. So: `kl` stays lower case, stays a bare token (no parens,
            # no `kl=`), and stays last. H(target) rides along at $9/$10 -- the
            # floor itself, which is the number that was invisible for six runs.
            print(f"step {step:>5}  policy {pf:.4f}  value {vf:.4f}  wd {df:.4f}"
                  f"  H(target) {hf:.4f}  kl {pf - hf:.4f}")

    print(f"PHASE steps {_time.time()-_tloop:.1f}s", flush=True)
    if args.checkpoint:
        _t = _time.time()
        torch.save({
            "model": model.state_dict(),
            # AlphaZero is ONE continuous training run, not a sequence of
            # restarts, so the optimizer travels with the weights. Without this a
            # warm-started iteration begins with Adam's moment estimates at zero;
            # after bias correction the first steps are full-sized, which walks a
            # converged net straight off its solution. That -- not warm start
            # itself -- is what collapsed qz5 at iteration 319.
            "optimizer": optimizer.state_dict(),
            "channels": args.channels,
            "blocks": args.blocks,
            "synthetic": bool(args.synthetic),
        }, args.checkpoint)
        print(f"PHASE save {_time.time()-_t:.1f}s", flush=True)
        print(f"checkpoint: {args.checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
