"""Self-checks for the Quoridor Zero Stage 4 pipeline.

Run: .venv/bin/python test_pipeline.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch

import train
from export_weights import build_blob, export, folded_tensors, reference_forward
from model import (
    BOARD_COLS,
    BOARD_ROWS,
    INPUT_PLANES,
    PLANE_NAMES,
    POLICY_SIZE,
    POLICY_SLICES,
    WALL_COLS,
    WALL_ROWS,
    QuoridorZeroNet,
    masked_log_softmax,
    masked_softmax,
    pick_device,
    policy_value_loss,
    target_entropy,
)

CHECKS = []


def check(fn):
    CHECKS.append(fn)
    return fn


@check
def test_shape_contract():
    assert INPUT_PLANES == 10 and BOARD_ROWS == 9 and BOARD_COLS == 9
    assert POLICY_SIZE == 209 == 81 + 2 * 8 * 8
    assert PLANE_NAMES == (
        "mover_pawn", "opponent_pawn", "wall_horizontal", "wall_vertical",
        "mover_stock", "opponent_stock", "goal_proximity", "side_to_move",
        "mover_path_distance", "opponent_path_distance",
    ), "plane order must match NN_PLANE_LAYOUT"

    model = QuoridorZeroNet()
    logits, value = model(torch.rand(3, 10, 9, 9))
    assert logits.shape == (3, 209), logits.shape
    assert value.shape == (3,), value.shape
    assert torch.all(value.abs() <= 1.0)
    for bad in [(3, 9, 9, 9), (3, 10, 8, 9), (3, 810)]:
        try:
            model(torch.rand(*bad))
        except ValueError:
            continue
        raise AssertionError(f"accepted bad input shape {bad}")


@check
def test_policy_codes_round_trip_through_the_conv_head():
    """Every one of the 209 action codes must reach a distinct head output and
    read back as the code it started from.

    The head emits 3 planes and the 209 codes are read out of them by slicing,
    so a transposed or off-by-one slice would still produce a (N, 209) tensor
    of plausible logits — and would train the policy on permuted labels for the
    whole run without a single error. So the mapping is checked by construction:
    each head slot is stamped with a unique marker, and every code must come
    back carrying the marker of the slot the engine says it owns.

    Ground truth is the engine's own `decodeAction` rule, restated here:

        code < 81            pawn to (code // 9, code % 9)
        81  <= code < 145    wall "H-{a // 8}-{a % 8}", a = code - 81
        145 <= code < 209    wall "V-{a // 8}-{a % 8}", a = code - 145

    It is pinned to the real engine on the Rust side by
    `policy_codes_round_trip_through_the_convolutional_head_layout`, which runs
    the same check through `encode_action`/`decode_action` themselves.
    """
    model = QuoridorZeroNet()

    # Stamp every slot of the head's 3 x 9 x 9 output with a unique marker, so
    # any permutation shows up as a value landing at the wrong code.
    planes = torch.arange(3 * BOARD_ROWS * BOARD_COLS, dtype=torch.float32)
    planes = planes.reshape(1, 3, BOARD_ROWS, BOARD_COLS)
    logits = model.policy_logits_from_planes(planes)
    assert logits.shape == (1, POLICY_SIZE), logits.shape

    def marker(plane: int, r: int, c: int) -> float:
        return float(plane * BOARD_ROWS * BOARD_COLS + r * BOARD_COLS + c)

    seen: dict[float, int] = {}
    for code in range(POLICY_SIZE):
        if code < BOARD_ROWS * BOARD_COLS:
            want = marker(0, code // BOARD_COLS, code % BOARD_COLS)
        elif code < BOARD_ROWS * BOARD_COLS + WALL_ROWS * WALL_COLS:
            anchor = code - BOARD_ROWS * BOARD_COLS
            want = marker(1, anchor // WALL_COLS, anchor % WALL_COLS)
        else:
            anchor = code - BOARD_ROWS * BOARD_COLS - WALL_ROWS * WALL_COLS
            want = marker(2, anchor // WALL_COLS, anchor % WALL_COLS)
        got = float(logits[0, code])
        assert got == want, f"code {code}: head slot {got} but engine says {want}"
        assert got not in seen, f"code {code} collides with code {seen[got]}"
        seen[got] = code

    assert len(seen) == POLICY_SIZE, f"only {len(seen)} distinct head outputs"

    # The wall planes' last row and column address no anchor and must not leak
    # into any code — 3 * 81 = 243 slots exist, only 209 are addressable.
    unused = {marker(p, r, c)
              for p in (1, 2)
              for r in range(BOARD_ROWS)
              for c in range(BOARD_COLS)
              if r >= WALL_ROWS or c >= WALL_COLS}
    assert not (unused & set(seen)), "a discarded wall-plane cell reached a policy code"

    # POLICY_SLICES must describe the same layout the forward pass implements.
    assert [offset for _, offset, _, _ in POLICY_SLICES] == [0, 81, 145]


@check
def test_masked_softmax_gives_illegal_actions_exactly_zero():
    torch.manual_seed(0)
    logits = torch.randn(16, POLICY_SIZE) * 25.0  # deliberately large
    mask = (torch.rand(16, POLICY_SIZE) < 0.2).float()
    mask[:, 0] = 1.0  # guarantee at least one legal action per row
    probs = masked_softmax(logits, mask)

    illegal = probs[mask == 0]
    assert illegal.numel() > 0
    assert torch.all(illegal == 0.0), f"max illegal prob {illegal.max().item()!r}, expected exactly 0"
    assert torch.allclose(probs.sum(-1), torch.ones(16), atol=1e-5)
    assert torch.all(torch.isfinite(masked_log_softmax(logits, mask)[mask > 0]))
    # Gradients must not leak through masked entries either.
    logits.requires_grad_(True)
    masked_softmax(logits, mask).sum().backward()
    assert torch.all(logits.grad[mask == 0] == 0.0), "gradient leaked to illegal logits"


@check
def test_loss_reports_two_terms():
    torch.manual_seed(1)
    data = train.synthetic_batchset(8, seed=7)
    model = QuoridorZeroNet()
    logits, value = model(data.features)
    p, v = policy_value_loss(logits, value, data.policy, data.mask, data.z)
    assert p.ndim == 0 and v.ndim == 0
    assert torch.isfinite(p) and torch.isfinite(v) and p > 0
    # A perfect value prediction drives only the value term to zero.
    _, vz = policy_value_loss(logits, data.z, data.policy, data.mask, data.z)
    assert float(vz) < 1e-12


@check
def test_jsonl_roundtrip_and_validation():
    records = train.synthetic_records(5, seed=3)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ok.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        data = train.load_jsonl(path)
        assert len(data) == 5
        assert data.features.shape == (5, 10, 9, 9)
        assert data.policy.shape == (5, 209) and data.mask.shape == (5, 209)
        # plane-major then row-major must survive the reshape
        flat = np.asarray(records[0]["features"], dtype=np.float32)
        assert np.allclose(data.features[0].reshape(-1).numpy(), flat)

        corruptions = {
            "short features": lambda r: r.update(features=r["features"][:-1]),
            "policy not summing to 1": lambda r: r.update(
                policyTarget=[x * 0.5 for x in r["policyTarget"]]),
            "mass on an illegal action": lambda r: _mass_on_illegal(r),
            "non-binary mask": lambda r: r.update(legalMask=[0.5] * POLICY_SIZE),
            "bad z": lambda r: r.update(z=2),
            "missing z": lambda r: r.pop("z"),
        }
        for label, corrupt in corruptions.items():
            bad = json.loads(json.dumps(records[0]))
            corrupt(bad)
            bad_path = Path(tmp) / "bad.jsonl"
            bad_path.write_text(json.dumps(bad) + "\n", encoding="utf-8")
            try:
                train.load_jsonl(bad_path)
            except train.DataError:
                continue
            raise AssertionError(f"loader accepted corrupt data: {label}")


def _records_to_arrays(records):
    return (
        np.asarray([r["features"] for r in records], dtype=np.float32),
        np.asarray([r["policyTarget"] for r in records], dtype=np.float32),
        np.asarray([r["legalMask"] for r in records], dtype=np.float32),
        np.asarray([r["z"] for r in records], dtype=np.float32),
    )


@check
def test_bin_roundtrip_is_bit_identical():
    """The point of the format: what the writer held is what the trainer gets,
    with no decimal-text detour. Assert bit-identity, not closeness."""
    records = train.synthetic_records(37, seed=5)
    f, p, m, z = _records_to_arrays(records)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "shard-0000.bin"
        size = train.write_bin_shard(path, f, p, m, z)
        assert size == train.SHARD_HEADER_BYTES + 37 * train.RECORD_BYTES
        assert path.stat().st_size == size
        assert train.RECORD_BYTES == 4916 and train.RECORD_FLOATS == 1229

        data = train.load_shards([path])
        assert len(data) == 37
        assert data.features.shape == (37, INPUT_PLANES, BOARD_ROWS, BOARD_COLS)
        # Bit-identical, every field, every record.
        assert np.array_equal(data.features.reshape(37, -1).numpy(), f)
        assert np.array_equal(data.policy.numpy(), p)
        assert np.array_equal(data.mask.numpy(), m)
        assert np.array_equal(data.z.numpy(), z)
        assert data.features.numpy().dtype == np.float32

        # ...and identical to what the JSONL path would have produced, so this
        # is a serialisation change and nothing else.
        jsonl = Path(tmp) / "same.jsonl"
        jsonl.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        via_text = train.load_jsonl(jsonl)
        assert np.array_equal(via_text.features.numpy(), data.features.numpy())
        assert np.array_equal(via_text.policy.numpy(), data.policy.numpy())
        assert np.array_equal(via_text.mask.numpy(), data.mask.numpy())
        assert np.array_equal(via_text.z.numpy(), data.z.numpy())


@check
def test_v2_shards_load_and_v1_still_does():
    """Schema v2 appends `ply | historyStartPly | windowLen` after `z`.

    The trainer does not want them -- they exist so a reanalyse pass can
    re-search the exact state the game was in -- but the window will be v2
    shortly and it has to load it, at the right stride, without picking up a
    column it has no use for. The failure being guarded is silent: reading a
    1232-float record at a 1229-float stride does not raise, it slides every
    record three floats later than the last and trains on a smear.
    """
    records = train.synthetic_records(23, seed=11)
    f, p, m, z = _records_to_arrays(records)
    # Plausible state columns: ply climbing, a window opened at ply 4, lengths
    # of 1 or 2. Nothing here is read by the trainer; it is on disk to be
    # skipped correctly.
    state = np.stack([
        np.arange(23, dtype=np.float32),
        np.full(23, 4.0, dtype=np.float32),
        np.where(np.arange(23) % 3 == 0, 2.0, 1.0).astype(np.float32),
    ], axis=1)

    with tempfile.TemporaryDirectory() as tmp:
        v1 = Path(tmp) / "shard-0000.bin"
        v2 = Path(tmp) / "shard-0001.bin"
        train.write_bin_shard(v1, f, p, m, z)
        size = train.write_bin_shard(v2, f, p, m, z, state=state)

        head1 = train._bin_header(v1)
        head2 = train._bin_header(v2)
        assert head1["version"] == 1 and head1["stateLen"] == 0
        assert head1["recordFloats"] == 1229
        assert head2["version"] == 2 and head2["stateLen"] == 3
        assert head2["recordFloats"] == 1232
        assert size == train.SHARD_HEADER_BYTES + 23 * 1232 * 4
        assert v2.stat().st_size == size

        # The v1 PREFIX of a v2 shard is the v1 shard, byte for byte -- the same
        # claim the engine's golden makes about the writer, checked here about
        # the file.
        b1 = v1.read_bytes()[train.SHARD_HEADER_BYTES:]
        b2 = v2.read_bytes()[train.SHARD_HEADER_BYTES:]
        for i in range(23):
            assert b1[i * 4916:(i + 1) * 4916] == b2[i * 4928:i * 4928 + 4916], \
                f"record {i}: the v1 prefix of the v2 shard is not the v1 record"

        # Both load, and to the same tensors: the state columns are skipped, not
        # smeared into z or into the next record's features.
        one = train.load_shards([v1])
        two = train.load_shards([v2])
        for name in ("features", "policy", "mask", "z"):
            assert np.array_equal(getattr(one, name).numpy(), getattr(two, name).numpy()), \
                f"v2 shard loaded a different {name} than the identical v1 shard"
        assert np.array_equal(two.z.numpy(), z), "z read at the wrong column"

        # And a mixed window -- which is exactly what the cutover produces --
        # loads as the concatenation of the two.
        mixed = train.load_shards([v1, v2])
        assert len(mixed) == 46
        assert np.array_equal(mixed.z.numpy()[:23], z)
        assert np.array_equal(mixed.z.numpy()[23:], z)


@check
def test_bin_header_and_truncation_are_rejected():
    """A silently truncated or mis-shaped shard must fail loudly. Training on
    garbage that merely looks like floats is the failure this format's header
    exists to prevent."""
    records = train.synthetic_records(9, seed=6)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "shard-0000.bin"
        train.write_bin_shard(path, *_records_to_arrays(records))
        good = path.read_bytes()

        def rejects(label, blob):
            bad = Path(tmp) / "bad.bin"
            bad.write_bytes(blob)
            try:
                train.load_shards([bad])
            except train.DataError:
                return
            raise AssertionError(f"loader accepted a corrupt shard: {label}")

        # Truncation, at three different granularities.
        rejects("truncated mid-record", good[:-7])
        rejects("truncated by whole records", good[:len(good) - train.RECORD_BYTES])
        rejects("header only", good[:train.SHARD_HEADER_BYTES])
        rejects("shorter than the header", good[:20])
        rejects("empty file", b"")
        # Trailing garbage is a length mismatch too, and must not be ignored.
        rejects("trailing bytes", good + b"\0" * 16)

        rejects("bad magic", b"NOTASHRD" + good[8:])
        rejects("future version", good[:8] + (7).to_bytes(4, "little") + good[12:])
        # Version 2 is a REAL version now, so this is no longer "an unknown
        # number". It is the version-vs-stateLen disagreement: a header claiming
        # to carry ply/historyStartPly/windowLen over records that do not have
        # them. Both directions, because either one leaves two readers of the
        # same file disagreeing about the stride.
        rejects("v2 header over v1 records",
                good[:8] + (2).to_bytes(4, "little") + good[12:])
        rejects("v1 header with stateLen set",
                good[:44] + (3).to_bytes(4, "little") + good[48:])
        rejects("wrong headerBytes", good[:12] + (32).to_bytes(4, "little") + good[16:])
        rejects("unknown dtype", good[:40] + (7).to_bytes(4, "little") + good[44:])
        # recordCount inflated: the file is now too short for what it claims.
        rejects("overstated recordCount", good[:16] + (10).to_bytes(4, "little") + good[20:])
        # Field sizes that disagree with the model, and with recordFloats.
        rejects("wrong featureLen", good[:20] + (648).to_bytes(4, "little") + good[24:])
        rejects("recordFloats disagrees with fields",
                good[:36] + (1230).to_bytes(4, "little") + good[40:])
        # A JSONL shard renamed to .bin must not be read as binary.
        rejects("jsonl misnamed .bin",
                ("".join(json.dumps(r) + "\n" for r in records)).encode("utf-8"))


@check
def test_bin_record_contract_is_validated():
    """The binary loader enforces the same record contract as the text one --
    vectorised, but not weaker."""
    records = train.synthetic_records(4, seed=7)
    f, p, m, z = _records_to_arrays(records)

    corruptions = {
        "policy not summing to 1": lambda a: a[1].__setitem__((2, slice(None)), a[1][2] * 0.5),
        "mass on an illegal action": lambda a: a[1].__setitem__(
            (0, int(np.flatnonzero(a[2][0] == 0.0)[0])), 0.5),
        "non-binary mask": lambda a: a[2].__setitem__((3, 5), 0.5),
        "empty mask": lambda a: (a[2].__setitem__((1, slice(None)), 0.0),
                                 a[1].__setitem__((1, slice(None)), 0.0)),
        "bad z": lambda a: a[3].__setitem__(2, 2.0),
        "non-finite feature": lambda a: a[0].__setitem__((3, 17), np.inf),
        "nan in policy": lambda a: a[1].__setitem__((0, 0), np.nan),
        "negative policy entry": lambda a: (a[1].__setitem__((2, 4), -0.5),
                                            a[1].__setitem__((2, 5), a[1][2][5] + 0.5)),
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad.bin"
        for label, corrupt in corruptions.items():
            arrays = (f.copy(), p.copy(), m.copy(), z.copy())
            corrupt(arrays)
            train.write_bin_shard(path, *arrays)
            try:
                train.load_shards([path])
            except train.DataError:
                continue
            raise AssertionError(f"binary loader accepted corrupt data: {label}")
        # ...and the same file loads once the corruption is not applied.
        train.write_bin_shard(path, f, p, m, z)
        assert len(train.load_shards([path])) == 4


@check
def test_mixed_window_loads_both_formats():
    """A replay window spans several iterations, so during the cutover it holds
    both formats. Neither may be dropped."""
    records = train.synthetic_records(12, seed=8)
    f, p, m, z = _records_to_arrays(records)
    with tempfile.TemporaryDirectory() as tmp:
        binp = Path(tmp) / "shard-0000.bin"
        train.write_bin_shard(binp, f[:7], p[:7], m[:7], z[:7])
        textp = Path(tmp) / "shard-0001.jsonl"
        textp.write_text("".join(json.dumps(r) + "\n" for r in records[7:]), encoding="utf-8")

        data = train.load_shards([binp, textp])
        assert len(data) == 12
        assert np.array_equal(data.features.reshape(12, -1).numpy(), f)
        assert np.array_equal(data.policy.numpy(), p)
        assert np.array_equal(data.z.numpy(), z)

        # Several binary shards concatenate in listed order.
        second = Path(tmp) / "shard-0002.bin"
        train.write_bin_shard(second, f[7:], p[7:], m[7:], z[7:])
        both = train.load_shards([binp, second])
        assert len(both) == 12
        assert np.array_equal(both.features.reshape(12, -1).numpy(), f)


def _mass_on_illegal(record):
    mask = record["legalMask"]
    policy = list(record["policyTarget"])
    idx = mask.index(0.0)
    donor = max(range(POLICY_SIZE), key=lambda i: policy[i])
    policy[idx] = policy[donor]
    policy[donor] = 0.0
    record["policyTarget"] = policy


@check
def test_synthetic_records_are_wellformed():
    for i, record in enumerate(train.synthetic_records(20, seed=11), 1):
        assert record["synthetic"] is True
        train.parse_record(record, i)  # raises if not well-formed


@check
def test_bn_fold_matches_eager_model():
    torch.manual_seed(5)
    model = QuoridorZeroNet().eval()
    # Give BN non-trivial running stats so the fold is actually exercised.
    model.train()
    with torch.no_grad():
        for _ in range(3):
            model(torch.randn(16, 10, 9, 9))
    model.eval()
    x = torch.rand(4, 10, 9, 9)
    with torch.no_grad():
        want_logits, want_value = model(x)
        tensors = folded_tensors(model)
        got_logits, got_value = reference_forward(tensors, x, model.blocks_n)
    assert torch.allclose(want_logits, got_logits, atol=2e-3), \
        f"policy fold drift {float((want_logits - got_logits).abs().max())}"
    assert torch.allclose(want_value, got_value, atol=2e-4), \
        f"value fold drift {float((want_value - got_value).abs().max())}"


@check
def test_export_is_deterministic_and_readable():
    torch.manual_seed(9)
    model = QuoridorZeroNet()
    with tempfile.TemporaryDirectory() as tmp:
        blob_path, manifest_path = Path(tmp) / "w.bin", Path(tmp) / "w.manifest.json"
        first = export(model, blob_path, manifest_path)
        blob_a = blob_path.read_bytes()
        second = export(model, blob_path, manifest_path)
        assert first["blobSha256"] == second["blobSha256"] == \
            __import__("hashlib").sha256(blob_a).hexdigest()
        assert first == second, "manifest is not deterministic"

        manifest = json.loads(manifest_path.read_text())
        assert manifest["byteOrder"] == "little" and manifest["layout"] == "C-contiguous"
        assert manifest["input"]["planeOrder"] == list(PLANE_NAMES)
        assert manifest["policySize"] == 209
        assert manifest["batchNorm"] == "folded into the preceding convolution"

        # Offsets tile the blob exactly, and tensors read back bit-identical.
        expected_offset = 0
        tensors = folded_tensors(model)
        for entry in manifest["tensors"]:
            assert entry["byteOffset"] == expected_offset, entry["name"]
            assert entry["byteLength"] == 4 * int(np.prod(entry["shape"]))
            expected_offset += entry["byteLength"]
            raw = blob_a[entry["byteOffset"]:entry["byteOffset"] + entry["byteLength"]]
            array = np.frombuffer(raw, dtype="<f4").reshape(entry["shape"])
            assert np.array_equal(array, tensors[entry["name"]].numpy()), entry["name"]
        assert expected_offset == len(blob_a) == manifest["blobBytes"]
        assert manifest["parameterCount"] == len(blob_a) // 4
        # No BN tensors survive the export.
        assert not any("bn" in e["name"] or "running" in e["name"]
                       for e in manifest["tensors"])


@check
def test_overfit_small_batch_learns():
    """Short version of the headline overfit proof, on CPU for determinism."""
    torch.manual_seed(21)
    device = torch.device("cpu")
    model = QuoridorZeroNet(channels=32, blocks=2).to(device)
    data = train.synthetic_batchset(8, seed=99).to(device)
    batch = data.all()
    floor = float(target_entropy(batch[1]))  # CE cannot go below this
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(300):
        p, v, _ = train.train_step(model, optimizer, batch, weight_decay=0.0)
        if first is None:
            first = (p, v)
    assert (p - floor) < (first[0] - floor) * 0.25, \
        f"policy KL {first[0] - floor:.4f} -> {p - floor:.4f}: not learning"
    assert v < first[1] * 0.2 + 1e-3, f"value loss {first[1]:.4f} -> {v:.4f}: not learning"


def run() -> int:
    print(f"device available for training: {pick_device().type}")
    failures = 0
    for fn in CHECKS:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - report every failure
            failures += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok   {fn.__name__}")
    print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(run())
