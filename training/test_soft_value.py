"""Self-checks for the per-run soft-value contract.

Run: .venv/bin/python test_soft_value.py

WHAT THIS IS FOR. `QZ_SOFT_VALUE` used to be a module-level env read in
train.py, evaluated once at import. Two things were wrong with it at the same
time: nothing anywhere set it, so the feature did not work; and on the `/train`
path train.py is imported ONCE by the inference server at boot, so had anything
set it, one run's relaxation would have applied to every training request that
server ever handled -- silently, in a process that serves `/infer` concurrently.

The replacement is a per-request `softValue` field and a `--soft-value` flag,
both resolved through `train.parse_soft_value` so the two entry points refuse
the same shapes. The property that matters is not "soft values can be turned
on"; it is that turning them on for ONE run leaves every other caller with the
exact z in {-1, 0, +1} check. So most of what is below is about the default.

The binary and the JSONL paths are both exercised. The old global reached only
`validate_block`, so `parse_record`'s independent z check was ungated and a
soft-value corpus in legacy JSONL was refused however the flag was set.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train  # noqa: E402

FAILURES: list[str] = []


def check(label: str, got, want) -> None:
    if got != want:
        FAILURES.append(f"{label}: got {got!r}, want {want!r}")


def _arrays(n: int, z_values):
    """n well-formed records, with z supplied by the caller."""
    rng = np.random.default_rng(7)
    feats = rng.random((n, train.FEATURE_LEN), dtype=np.float32)
    masks = np.zeros((n, train.POLICY_SIZE), dtype=np.float32)
    pols = np.zeros((n, train.POLICY_SIZE), dtype=np.float32)
    for i in range(n):
        legal = rng.choice(train.POLICY_SIZE, size=4, replace=False)
        masks[i, legal] = 1.0
        pols[i, legal] = 0.25
    zs = np.asarray(z_values, dtype=np.float32)
    return feats, pols, masks, zs


def _bin_shard(tmp: Path, name: str, z_values):
    path = tmp / name
    train.write_bin_shard(path, *_arrays(len(z_values), z_values))
    return path


def _jsonl_shard(tmp: Path, name: str, z_values):
    path = tmp / name
    feats, pols, masks, _ = _arrays(len(z_values), z_values)
    with path.open("w", encoding="utf-8") as handle:
        for i, z in enumerate(z_values):
            handle.write(json.dumps({
                "features": feats[i].tolist(),
                "policyTarget": pols[i].tolist(),
                "legalMask": masks[i].tolist(),
                "z": z,
            }) + "\n")
    return path


def _loads(path, **kwargs) -> bool:
    """True if the shard was accepted."""
    try:
        train.load_shards([path], **kwargs)
        return True
    except train.DataError:
        return False


# ------------------------------------------------------------------ the parser
def test_parse_soft_value_shapes() -> None:
    check("absent means off", train.parse_soft_value(None), False)
    check("false means off", train.parse_soft_value(False), False)
    check("true means on", train.parse_soft_value(True), True)
    # Truthiness would take all of these; each is someone saying something they
    # did not mean, and `"false"` is the one that would invert an explicit
    # refusal into the loosest possible setting.
    for value in [1, 0, "1", "0", "true", "false", "", 1.0, [], {}]:
        try:
            train.parse_soft_value(value)
        except ValueError:
            continue
        FAILURES.append(f"softValue={value!r}: accepted, want ValueError")


def test_parse_soft_value_names_the_wire_field() -> None:
    try:
        train.parse_soft_value("yes")
    except ValueError as exc:
        if "softValue" not in str(exc):
            FAILURES.append(f"error names the parameter, not the wire field: {exc}")
    else:
        FAILURES.append("softValue='yes': accepted, want ValueError")


# ------------------------------------------------------- the default is strict
def test_default_still_refuses_continuous_z(tmp: Path) -> None:
    outcomes = _bin_shard(tmp, "outcomes.bin", [-1.0, 0.0, 1.0, -1.0])
    soft = _bin_shard(tmp, "soft.bin", [-1.0, 0.5, 0.0, 0.25])
    check("outcome z loads by default", _loads(outcomes), True)
    check("continuous z is refused by default", _loads(soft), False)
    check("continuous z is refused when explicitly off",
          _loads(soft, soft_value=False), False)
    check("continuous z loads when this run asks", _loads(soft, soft_value=True), True)
    # And asking does not weaken anything else about the record contract.
    check("outcome z still loads with soft on", _loads(outcomes, soft_value=True), True)


def test_default_message_points_at_the_per_run_switch(tmp: Path) -> None:
    soft = _bin_shard(tmp, "soft-msg.bin", [-1.0, 0.5])
    try:
        train.load_shards([soft])
    except train.DataError as exc:
        text = str(exc)
        if "softValue" not in text or "--soft-value" not in text:
            FAILURES.append(f"refusal does not name the per-run switch: {text}")
        if "QZ_SOFT_VALUE" in text:
            FAILURES.append(f"refusal still advertises the removed global: {text}")
    else:
        FAILURES.append("a continuous z loaded with no soft-value request")


def test_range_is_enforced_even_when_soft(tmp: Path) -> None:
    for label, z in [("above 1", 1.5), ("below -1", -1.5),
                     ("nan", float("nan")), ("inf", float("inf"))]:
        shard = _bin_shard(tmp, f"range-{label.replace(' ', '-')}.bin", [0.0, z])
        if _loads(shard, soft_value=True):
            FAILURES.append(f"soft z {label} ({z!r}): accepted, want DataError")
    edges = _bin_shard(tmp, "edges.bin", [-1.0, 1.0, 0.999, -0.999])
    check("the endpoints themselves are in range", _loads(edges, soft_value=True), True)


def test_the_global_is_gone(tmp: Path) -> None:
    check("no module-level SOFT_VALUE remains", hasattr(train, "SOFT_VALUE"), False)
    # Behavioural, not a grep for the old spelling: the docstring quotes it on
    # purpose, and an assertion about source text would have failed for that and
    # passed for a live env read written any other way. The property is that the
    # environment no longer decides.
    soft = _bin_shard(tmp, "env-soft.bin", [-1.0, 0.5, 0.0, 0.25] * 8)
    out = _run_cli(["--data", str(soft)], tmp, env={"QZ_SOFT_VALUE": "1"})
    combined = out.stdout + out.stderr
    if "z must be -1, 0 or +1" not in combined:
        FAILURES.append("QZ_SOFT_VALUE=1 in the environment still relaxes the z check: "
                        f"rc={out.returncode} {combined[-300:]}")


# ---------------------------------------------------------------- JSONL parity
def test_jsonl_path_is_gated_the_same_way(tmp: Path) -> None:
    outcomes = _jsonl_shard(tmp, "outcomes.jsonl", [-1, 0, 1])
    soft = _jsonl_shard(tmp, "soft.jsonl", [-1, 0.5, 0.25])
    check("jsonl outcome z loads by default", _loads(outcomes), True)
    check("jsonl continuous z is refused by default", _loads(soft), False)
    # The gap the old global left: `parse_record` was never gated, so this was
    # refused however the flag was set.
    check("jsonl continuous z loads when this run asks", _loads(soft, soft_value=True), True)
    bad = _jsonl_shard(tmp, "soft-range.jsonl", [0, 1.5])
    check("jsonl soft z out of range is refused", _loads(bad, soft_value=True), False)
    text = _jsonl_shard(tmp, "soft-text.jsonl", [0, 0.5])
    lines = text.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[1])
    record["z"] = "0.5"
    lines[1] = json.dumps(record)
    text.write_text("\n".join(lines) + "\n", encoding="utf-8")
    check("jsonl soft z as a string is refused", _loads(text, soft_value=True), False)


# ------------------------------------------------------- the CLI, behaviourally
def _run_cli(extra, tmp: Path, env: dict | None = None) -> subprocess.CompletedProcess:
    import os
    return subprocess.run(
        [sys.executable, str(HERE / "train.py"), "--device", "cpu",
         "--channels", "8", "--blocks", "1", "--steps", "1", "--batch-size", "2",
         *extra],
        capture_output=True, text=True, cwd=HERE, timeout=600,
        env={**os.environ, **(env or {})},
    )


def test_cli_flag_is_wired(tmp: Path) -> None:
    """A source-level assertion cannot see a flag parsed and then ignored."""
    soft = _bin_shard(tmp, "cli-soft.bin", [-1.0, 0.5, 0.0, 0.25] * 8)
    without = _run_cli(["--data", str(soft)], tmp)
    if "z must be -1, 0 or +1" not in (without.stdout + without.stderr):
        FAILURES.append("train.py --data accepted a continuous z with no --soft-value: "
                        f"rc={without.returncode} {(without.stdout + without.stderr)[-300:]}")
    with_flag = _run_cli(["--data", str(soft), "--soft-value"], tmp)
    combined = with_flag.stdout + with_flag.stderr
    if with_flag.returncode != 0:
        FAILURES.append(f"train.py --soft-value failed: rc={with_flag.returncode} "
                        f"{combined[-300:]}")
    if "QZTRAIN_SOFT_VALUE=1" not in combined:
        FAILURES.append("--soft-value ran without logging QZTRAIN_SOFT_VALUE=1")


def test_default_run_says_nothing_about_soft_value(tmp: Path) -> None:
    hard = _bin_shard(tmp, "cli-hard.bin", [-1.0, 0.0, 1.0, -1.0] * 8)
    out = _run_cli(["--data", str(hard)], tmp)
    combined = out.stdout + out.stderr
    if out.returncode != 0:
        FAILURES.append(f"an ordinary run failed: rc={out.returncode} {combined[-300:]}")
    if "QZTRAIN_SOFT_VALUE" in combined:
        FAILURES.append("an ordinary run announced the soft-value relaxation")


# ------------------------------------------ the /train spec, through train.py
def test_spec_field_resolves_like_the_server_resolves_it(tmp: Path) -> None:
    """`inference-server.py` does no validation of its own; this is the shape it
    calls, which is the same reason `check_corpus_scale` lives in train.py."""
    soft = _bin_shard(tmp, "spec-soft.bin", [-1.0, 0.5])
    for spec, want in [({}, False), ({"softValue": False}, False),
                       ({"softValue": True}, True)]:
        resolved = train.parse_soft_value(spec.get("softValue"))
        check(f"spec {spec} resolves to {want}", resolved, want)
        check(f"spec {spec} loads a continuous corpus", _loads(soft, soft_value=resolved), want)
    for bad in [{"softValue": 1}, {"softValue": "true"}, {"softValue": "false"}]:
        try:
            train.parse_soft_value(bad.get("softValue"))
        except ValueError:
            continue
        FAILURES.append(f"spec {bad}: accepted, want ValueError")


def main_() -> int:
    import tempfile
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        for name, fn in sorted(globals().items()):
            if not name.startswith("test_") or not callable(fn):
                continue
            if fn.__code__.co_argcount:
                fn(tmp)
            else:
                fn()
    if FAILURES:
        print(f"FAIL ({len(FAILURES)})")
        for f in FAILURES:
            print(f"  {f}")
        return 1
    print("all soft-value checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_())
