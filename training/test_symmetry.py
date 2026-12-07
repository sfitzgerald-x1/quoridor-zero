#!/usr/bin/env python3
"""Symmetry augmentation: the permutations are exact, the sampler applies them, and
switching it off leaves training bit-identical.

Run: .venv/bin/python test_symmetry.py

When CPU time is limited, set OMP_NUM_THREADS and MKL_NUM_THREADS to fit the
available CPU before running this test. On 2026-08-22 one case took 13 seconds
with a thread limit and over 10 minutes without it, at 880% CPU. These tests
run train.py directly, outside the inference server's thread guard.

The permutations in distributed/symmetry-perms.json were verified against the ENGINE on
5,437 real records (research/R4). This file does not repeat that; it pins what the
trainer does with them: involution/bijection (a permutation file that drifted would
fail here), mass conservation inside the legal mask, z untouched, the swap flip on
exactly the side_to_move plane, a per-sample draw that actually mixes elements, and
-- the case that matters most for every comparison in the ledger -- that with
augmentation OFF the batch stream is byte-identical to the pre-augmentation sampler.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from test_corpus_scale import FAILURES, SKIPS, _run_cli, _trained, _write_shard, check
from train import (FEATURE_LEN, POLICY_SIZE, SYMMETRY_CHOICES, SYMMETRY_PERMS_PATH, Batchset,
                   Symmetry)

PINNED_SHA = "3ecc8d84cb2cb81a"   # distributed/symmetry-perms.json as verified in research/R4


def _batchset(n: int, seed: int = 7) -> Batchset:
    g = torch.Generator().manual_seed(seed)
    f = torch.rand((n, 10, 9, 9), generator=g)
    f[:, 7] = (torch.rand((n, 1, 1), generator=g) > 0.5).float().expand(n, 9, 9)  # side_to_move is 0/1
    m = (torch.rand((n, POLICY_SIZE), generator=g) > 0.6).float()
    m[:, 0] = 1.0                                                          # never an empty mask
    p = torch.rand((n, POLICY_SIZE), generator=g) * m
    p = p / p.sum(dim=1, keepdim=True)
    z = torch.randint(-1, 2, (n, 1), generator=g).float()
    return Batchset(f, p, m, z, "synthetic")


def test_perm_file_is_the_verified_one() -> None:
    """Pins the BYTES, which is not the same as pinning that they are right.

    Everything else in this file derives its expectations from this same JSON, so the
    suite is self-consistent by construction: a CONSISTENTLY wrong pair -- both
    transforms treating the vertical-wall plane's anchors as cells rather than edges --
    is a valid involution, a bijection, commutes, and yields four distinct elements. It
    passes every case here and only trips this line. And updating this line is exactly
    what a legitimate regeneration does, so on its own it is a tripwire, not evidence.

    The evidence is distributed/symmetry-perms.test.mjs, which re-derives all 810 feature
    and 209 policy indices from NN_PLANE_LAYOUT and the engine's action codec and then
    corroborates them by replaying transformed games through the real engine. From
    the training directory, run:

        node distributed/symmetry-perms.test.mjs \
          distributed/symmetry-perms.json

    Run it whenever this sha changes. It catches that sabotaged pair 9 ways.
    """
    sha = hashlib.sha256(SYMMETRY_PERMS_PATH.read_bytes()).hexdigest()[:16]
    check("symmetry-perms.json sha256 prefix", sha, PINNED_SHA)
    if sha != PINNED_SHA:
        FAILURES.append("symmetry-perms.json changed: re-run distributed/symmetry-perms.test.mjs "
                        "against the new file BEFORE updating PINNED_SHA. The sha proves "
                        "nothing about correctness; that script does.")


def test_perms_are_involutions() -> None:
    spec = json.loads(SYMMETRY_PERMS_PATH.read_text())
    for name in ("mirror", "swap"):
        for key, n in (("features", FEATURE_LEN), ("policy", POLICY_SIZE)):
            arr = spec[name][key]
            check(f"{name}.{key} length", len(arr), n)
            check(f"{name}.{key} bijection", sorted(arr), list(range(n)))
            check(f"{name}.{key} involution", all(arr[arr[i]] == i for i in range(n)), True)
    check("swap.flip is exactly the side_to_move plane", spec["swap"]["flip"], list(range(567, 648)))
    for bad in ("rotate", "", None):
        try:
            Symmetry(bad, torch.device("cpu")); FAILURES.append(f"Symmetry accepted mode {bad!r}")
        except ValueError:
            pass


def test_apply_conserves_mass_and_legality() -> None:
    bs = _batchset(512)
    for mode in SYMMETRY_CHOICES:
        sym = Symmetry(mode, torch.device("cpu"))
        g = torch.Generator().manual_seed(1)
        f, p, m = sym.apply(bs.features, bs.policy, bs.mask, g)
        check(f"{mode}: feature shape", tuple(f.shape), tuple(bs.features.shape))
        check(f"{mode}: policy sums preserved", torch.allclose(p.sum(1), bs.policy.sum(1), atol=1e-6), True)
        check(f"{mode}: mask counts preserved", torch.equal(m.sum(1), bs.mask.sum(1)), True)
        check(f"{mode}: no policy mass outside the permuted mask", bool(((m < 0.5) & (p > 0)).any()), False)
        # the side_to_move plane stays 0/1 everywhere (swap flips it, mirror permutes it)
        check(f"{mode}: side_to_move stays binary", bool(((f[:, 7] != 0) & (f[:, 7] != 1)).any()), False)
        # every element is an involution, so applying the SAME element twice is identity;
        # drive that directly rather than via the random draw
        for fperm, pperm, flip in sym.elements:
            flat = bs.features.reshape(512, -1)
            once = flat.index_select(1, fperm)
            if flip is not None:
                once = once.clone(); once[:, flip] = 1.0 - once[:, flip]
            twice = once.index_select(1, fperm)
            if flip is not None:
                twice = twice.clone(); twice[:, flip] = 1.0 - twice[:, flip]
            check(f"{mode}: element is an involution on features", torch.equal(twice, flat), True)
            check(f"{mode}: element is an involution on policy",
                  torch.equal(bs.policy.index_select(1, pperm).index_select(1, pperm), bs.policy), True)


def test_swap_flips_side_to_move_and_mirror_does_not() -> None:
    bs = _batchset(256)
    sym = Symmetry("group", torch.device("cpu"))
    flat = bs.features.reshape(256, -1)
    mf, mp, mflip = sym.elements[0]; sf, sp, sflip = sym.elements[1]
    check("mirror carries no flip", mflip, None)
    mirrored = flat.index_select(1, mf)
    check("mirror leaves side_to_move plane values unchanged", torch.equal(mirrored[:, 567:648].sum(1), flat[:, 567:648].sum(1)), True)
    swapped = flat.index_select(1, sf).clone(); swapped[:, sflip] = 1.0 - swapped[:, sflip]
    # swap = rot180 on the plane's cells, THEN x -> 1-x. Check against exactly that.
    expect = 1.0 - flat.index_select(1, sf)[:, 567:648]
    check("swap inverts side_to_move after rotating it", torch.equal(swapped[:, 567:648], expect), True)
    # and it really inverts: on a constant plane the result is the complement
    check("swap complements a constant side_to_move plane", torch.equal(swapped[:, 567:648], 1.0 - flat[:, 567:648]), True)


def test_sampler_mixes_elements_and_z_is_untouched() -> None:
    bs = _batchset(4096)
    g = torch.Generator().manual_seed(3)
    sym = Symmetry("group", torch.device("cpu"))
    f, p, m, z = bs.sample(4096, g, sym)
    check("z untouched by augmentation (values)", bool(((z != -1) & (z != 0) & (z != 1)).any()), False)
    # Which rows changed? Compare against the un-augmented draw with the SAME index stream.
    g2 = torch.Generator().manual_seed(3)
    idx = torch.randint(0, 4096, (4096,), generator=g2)
    raw = bs.features[idx].reshape(4096, -1)
    changed = (f.reshape(4096, -1) != raw).any(1).float().mean().item()
    # identity is 1 of 4 elements; a mirror of a random board differs from it a.s.
    check("about 3/4 of samples transformed under group", 0.68 < changed < 0.82, True)
    check("z matches the un-augmented draw", torch.equal(z, bs.z[idx]), True)


def test_apply_output_rows_are_exact_group_images() -> None:
    """Goes THROUGH apply(): each output row must equal exactly one element of the group
    applied to its input row -- identity, mirror, swap, or mirror.swap -- and all four
    must occur. A dropped flip, a wrong composition, or a permutation applied to the
    policy but not the features all produce rows that match no element."""
    bs = _batchset(2048)
    sym = Symmetry("group", torch.device("cpu"))
    g = torch.Generator().manual_seed(5)
    f, p, m, z = bs.sample(2048, g, sym)
    g2 = torch.Generator().manual_seed(5)
    idx = torch.randint(0, 2048, (2048,), generator=g2)
    fin = bs.features[idx].reshape(2048, -1); pin = bs.policy[idx]; min_ = bs.mask[idx]
    fout = f.reshape(2048, -1)
    # independent construction of the four images (NOT via sym.elements' composition)
    spec = json.loads(SYMMETRY_PERMS_PATH.read_text())
    mf = torch.tensor(spec["mirror"]["features"]); mp = torch.tensor(spec["mirror"]["policy"])
    sf = torch.tensor(spec["swap"]["features"]); sp = torch.tensor(spec["swap"]["policy"]); fl = torch.tensor(spec["swap"]["flip"])
    check("mirror and swap commute on features", torch.equal(mf[sf], sf[mf]), True)
    check("mirror and swap commute on policy", torch.equal(mp[sp], sp[mp]), True)
    def img_f(x, perm, flip):
        y = x.index_select(1, perm).clone()
        if flip: y[:, fl] = 1.0 - y[:, fl]
        return y
    images_f = [fin, img_f(fin, mf, False), img_f(fin, sf, True), img_f(fin, sf[mf], True)]
    images_p = [pin, pin.index_select(1, mp), pin.index_select(1, sp), pin.index_select(1, sp[mp])]
    images_m = [min_, min_.index_select(1, mp), min_.index_select(1, sp), min_.index_select(1, sp[mp])]
    which = torch.full((2048,), -1, dtype=torch.long)
    for k in range(4):
        hit = (fout == images_f[k]).all(1) & (p == images_p[k]).all(1) & (m == images_m[k]).all(1)
        which[hit & (which < 0)] = k
    check("every output row is an exact image of its input under one element", int((which < 0).sum()), 0)
    counts = torch.bincount(which.clamp_min(0), minlength=4)
    check("all four group elements occur", bool((counts > 0).all()), True)
    check("elements are roughly uniform", bool((counts > 2048 * 0.18).all() and (counts < 2048 * 0.32).all()), True)


def test_mirror_mode_is_two_fold_and_actually_mirrors() -> None:
    """MODE `mirror` must augment, and nothing else pinned that it does.

    Every other case that exercises `mirror` -- mass, legality, the bijection checks --
    is satisfied by a no-op, and the three that pin behaviour all pass `group`. Setting
    `self.elements = []` for this mode therefore left the whole suite green: the run
    would print `QZTRAIN_AUGMENT mode=mirror elements=0`, the /train reply would say
    `"augment": "mirror"`, and it would be an unaugmented run wearing an augmented
    label -- the one failure this project keeps paying for.

    So: two-fold exactly (identity + mirror, no swap), both images occur, and each
    output row is an exact image. Same construction as the group case, one element.
    """
    bs = _batchset(1024)
    sym = Symmetry("mirror", torch.device("cpu"))
    check("mirror mode carries exactly one non-identity element", len(sym.elements), 1)
    g = torch.Generator().manual_seed(11)
    f, p_, m, _z = bs.sample(1024, g, sym)
    g2 = torch.Generator().manual_seed(11)
    idx = torch.randint(0, 1024, (1024,), generator=g2)
    fin = bs.features[idx].reshape(1024, -1); pin = bs.policy[idx]; min_ = bs.mask[idx]
    spec = json.loads(SYMMETRY_PERMS_PATH.read_text())
    mf = torch.tensor(spec["mirror"]["features"]); mp = torch.tensor(spec["mirror"]["policy"])
    images_f = [fin, fin.index_select(1, mf)]
    images_p = [pin, pin.index_select(1, mp)]
    images_m = [min_, min_.index_select(1, mp)]
    which = torch.full((1024,), -1, dtype=torch.long)
    for k in range(2):
        hit = (f.reshape(1024, -1) == images_f[k]).all(1) & (p_ == images_p[k]).all(1) & (m == images_m[k]).all(1)
        which[hit & (which < 0)] = k
    check("every mirror-mode row is an exact image", int((which < 0).sum()), 0)
    counts = torch.bincount(which.clamp_min(0), minlength=2)
    check("both identity and mirror occur", bool((counts > 0).all()), True)
    # The decisive one: a no-op would leave every row identical to its input and still
    # satisfy "every row is an exact image", because identity IS one of the images.
    changed = int((f.reshape(1024, -1) != fin).any(1).sum())
    check("mirror mode actually transforms roughly half the batch",
          bool(1024 * 0.35 < changed < 1024 * 0.65), True)
    # And it must NOT be the 4-group wearing the other name.
    sf = torch.tensor(spec["swap"]["features"])
    swapped = int((f.reshape(1024, -1) == fin.index_select(1, sf)).all(1).sum())
    check("no swap images appear in mirror mode", swapped, 0)


def test_off_is_bit_identical_to_before() -> None:
    """Every number in the ledger was produced by sample() without augmentation. With
    augmentation off the index stream and the tensors must be IDENTICAL, or every
    comparison against an older run is silently void."""
    bs = _batchset(1000)
    g1 = torch.Generator().manual_seed(11); g2 = torch.Generator().manual_seed(11)
    a = bs.sample(256, g1)
    idx = torch.randint(0, 1000, (256,), generator=g2)          # the pre-augmentation sampler, verbatim
    b = (bs.features[idx], bs.policy[idx], bs.mask[idx], bs.z[idx])
    for name, x, y in zip(("features", "policy", "mask", "z"), a, b):
        check(f"off: {name} bit-identical", torch.equal(x, y), True)
    # and the generator state after the call is the same as the old sampler's
    check("off: generator advanced identically", torch.equal(torch.rand(3, generator=g1), torch.rand(3, generator=g2)), True)


def test_cli_path_is_wired() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        shard = Path(tmp) / "shard-0000.bin"; _write_shard(shard, 5000)
        r = _run_cli(["--data", str(shard), "--steps", "3", "--batch-size", "16", "--augment", "group"])
        out = r.stdout + r.stderr
        check("augmented CLI run exits zero", r.returncode, 0)
        check("augmented CLI run announces itself", "QZTRAIN_AUGMENT mode=group elements=3" in out, True)
        if not _trained(out):
            FAILURES.append("augmented CLI run did not train\n" + out[-1200:])
        r = _run_cli(["--data", str(shard), "--steps", "3", "--batch-size", "16", "--augment", "rotate"])
        check("bogus augment mode refused by the CLI", r.returncode != 0, True)


def main_() -> int:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                # A crash is a failure with a name, not a missing verdict. The first
                # draft let a corrupted permutation file abort the run before any
                # verdict line was printed.
                FAILURES.append(f"{name}: crashed: {type(exc).__name__}: {exc}")
    for s in SKIPS: print(f"SKIP: {s}")
    if FAILURES:
        print(f"FAIL ({len(FAILURES)})"); [print(f"  {f}") for f in FAILURES]; return 1
    print("all symmetry augmentation checks passed"); return 0


if __name__ == "__main__":
    raise SystemExit(main_())
