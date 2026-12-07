"""Self-checks for the corpus-scale gate.

Run: .venv/bin/python test_corpus_scale.py

When CPU time is limited, set OMP_NUM_THREADS and MKL_NUM_THREADS to fit the
available CPU before running this test. On 2026-08-22 one case took 13 seconds
with a thread limit and over 10 minutes without it, at 880% CPU. These tests
run train.py directly, outside the inference server's thread guard.

The gate refuses training runs that would overwrite a net instead of adapting it.
On 2026-08-16 a warm-start run did 3000 steps x batch 256 over 7,210 positions --
106.5 epochs -- and the result lost 0-0-200 to the checkpoint it started from.

Several of these cases exist because a review found the first cut of the gate failing
them, and they are all the same species of bug: a guard that reads as armed while
something can still walk past it.

  * `test_cli_path_is_wired` -- `check_corpus_scale` was DEFINED in train.py and
    called only from the HTTP handler, so `train.py --data-list ... --steps 3000`
    (what orchestrate.mjs spawns, at its own default of 3000 steps x batch 256)
    reproduced the incident shape untouched. Defining a guard is not applying it.
  * `test_cold_has_a_ceiling` -- the hard ceiling was applied on the warm branch
    only, so a cold run could pass `allowEpochs: 1e9` and take 1,024,000 epochs.
  * `test_request_can_only_tighten` -- env was read only when the request field was
    absent, so a per-request `allowEpochs` beat a tightened deployment setting.
  * `test_missing_init_is_not_warm` -- `--init` at a path that does not exist warns
    and continues with a RANDOM net, but was still classified warm, so one typo
    refused a legitimate cold run while citing a parent that was never loaded.

Two kinds of case here, deliberately. Most are pure arithmetic over three numbers
and need no torch. `test_cli_path_is_wired` and the ones below it SPAWN train.py on
a real shard, because the finding they guard was a gate that existed and did not
fire -- and the specific attack of moving the gate after the training loop can only
be caught by observing that no gradient step ran. A source-text assertion cannot
see that, and the version of this file that used one passed with the call commented
out entirely.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from train import FEATURE_LEN, POLICY_SIZE, check_corpus_scale, write_bin_shard

HERE = Path(__file__).resolve().parent
FAILURES: list[str] = []
# A SKIP used to be indistinguishable from a pass: `main_()` reports only FAILURES, so a
# case that never staged its scenario produced the same green line as one that proved
# something. On a loaded box that reads as coverage it does not have.
SKIPS: list[str] = []

# The gate is arithmetic over positions, steps and batch size and is completely
# indifferent to net size, but the behavioural cases spawn train.py, which builds and
# trains whatever net it is told to. At the 128x15 default that is 4.46M parameters and a
# ~53 MB checkpoint per case, and the suite took over five minutes -- long enough that
# people start skipping a safety suite. A tiny net exercises every assertion here at the
# same strength.
TINY_NET = ["--channels", "8", "--blocks", "1"]


def check(label: str, got, want) -> None:
    if got != want:
        FAILURES.append(f"{label}: got {got!r}, want {want!r}")


def allowed(label: str, **kwargs) -> None:
    """The gate must let this through."""
    try:
        check_corpus_scale(**kwargs)
    except ValueError as exc:
        FAILURES.append(f"{label}: refused, want allowed ({exc})")


def refused(label: str, **kwargs) -> None:
    """The gate must stop this."""
    try:
        epochs = check_corpus_scale(**kwargs)
    except ValueError:
        return
    FAILURES.append(f"{label}: allowed {epochs:.2f} epochs, want refused")


def with_env(**env):
    """Set env for one case and restore it, so ordering cannot leak between cases."""
    class _Scope:
        def __enter__(self):
            self.old = {k: os.environ.get(k) for k in env}
            for k, v in env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        def __exit__(self, *exc):
            for k, v in self.old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            return False
    return _Scope()


# --- the incident, and the recipes that must keep working ---------------------

def test_the_incident_is_refused() -> None:
    refused("incident (warm, 106.5 epochs)",
            positions=7210, steps=3000, batch_size=256, warm_start=True)


def test_shipped_cold_recipe_is_allowed() -> None:
    # 4000 steps x 256 over ~67k positions = 15.3 epochs. A single limit tight enough
    # to catch the incident refuses this, and three refusals trip halt_run -- a guard
    # that bricks every fresh run is worse than the bug it prevents.
    allowed("shipped cold start (15.3 epochs)",
            positions=67000, steps=4000, batch_size=256, warm_start=False)


def test_shipped_warm_iteration_is_allowed() -> None:
    # Warm iteration 1 uses the warm_min=300 step floor over ~70-89k positions.
    allowed("shipped warm iteration (1.1 epochs)",
            positions=70000, steps=300, batch_size=256, warm_start=True)


def test_cold_incident_shape_still_refused() -> None:
    # The incident was warm, but the same shape on a cold start is still 106.5 epochs
    # and still far past the 25.0 cold limit.
    refused("incident shape, cold",
            positions=7210, steps=3000, batch_size=256, warm_start=False)


# --- the three review findings ------------------------------------------------

def _write_shard(path: Path, n: int) -> None:
    """A small but VALID shard, written by train.py's own writer."""
    features = np.zeros((n, FEATURE_LEN), dtype="<f4")
    mask = np.zeros((n, POLICY_SIZE), dtype="<f4")
    mask[:, :4] = 1.0                                    # four legal moves everywhere
    policy = np.zeros((n, POLICY_SIZE), dtype="<f4")
    policy[:, :4] = 0.25                                 # uniform over legal, sums to 1
    z = np.resize(np.array([-1.0, 0.0, 1.0], dtype="<f4"), (n, 1))
    write_bin_shard(path, features, policy, mask, z)


def _run_cli(extra: list[str], env: dict | None = None) -> subprocess.CompletedProcess:
    """Run the CLI. A timeout is a FAILED CASE, not a crashed harness.

    The over-limit budgets below are deliberately small -- large enough to be far past
    the limit, small enough that a run which does NOT refuse still finishes in seconds.
    The first cut used the incident's own 3000 steps, so removing the gate made the case
    train for real and blow the timeout: the attack was detected only by the harness
    dying, which is slow, and reported as a traceback rather than as a named failure.
    """
    try:
        return subprocess.run(
            [sys.executable, str(HERE / "train.py"), "--device", "cpu", *TINY_NET, *extra],
            capture_output=True, text=True, cwd=HERE, timeout=600,
            env={**os.environ, **(env or {})},
        )
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or "") + (exc.stderr or "")
        return subprocess.CompletedProcess(exc.cmd, -1, out if isinstance(out, str) else "",
                                           "TIMEOUT: the run did not finish")


def _trained(out: str) -> bool:
    """Did gradient steps actually run?

    Two independent signals, because the attack this has to catch is the gate being
    MOVED AFTER the training loop -- which refuses, exits nonzero, and has already
    spent the whole step budget by the time it does.
    """
    return bool(re.search(r"^step\s+\d+", out, re.M)) or "PHASE steps" in out


def test_cli_path_is_wired() -> None:
    """F1: the gate must FIRE on the CLI path, and fire BEFORE any gradient step.

    This was a source-text check (`"check_corpus_scale(" in inspect.getsource(main)`)
    and review broke it four ways on a clean copy of the fixed file: commenting the call
    out, `if False and ...`, gating it on an env var, and moving the whole block after
    the training loop all left the test passing. That is the same bug class the gate
    itself exists to eliminate -- a check that reads as armed and cannot fire -- so it
    has to be behavioural. A substring match structurally cannot catch the reordering.
    """
    with tempfile.TemporaryDirectory() as tmp:
        shard = Path(tmp) / "shard-0000.bin"
        _write_shard(shard, 100)                          # 300 x 256 / 100 = 768 epochs

        r = _run_cli(["--data", str(shard), "--steps", "300", "--batch-size", "256"])
        out = r.stdout + r.stderr
        check("over-limit CLI run exits nonzero", r.returncode != 0, True)
        check("over-limit CLI run names the gate", "corpus-scale gate" in out, True)
        # The half that catches a gate moved after the loop.
        if _trained(out):
            FAILURES.append("over-limit CLI run trained before refusing: the gate ran too late")

        # And the gate must not block a legitimate run -- otherwise the case above would
        # pass for any reason at all, including train.py being broken outright.
        r = _run_cli(["--data", str(shard), "--steps", "2", "--batch-size", "8"])
        out = r.stdout + r.stderr
        check("compliant CLI run exits zero", r.returncode, 0)
        if not _trained(out):
            FAILURES.append(f"compliant CLI run did not train; the refusal case proves nothing\n"
                            f"      {out.strip().splitlines()[-1] if out.strip() else ''}")


def test_warm_split_is_behavioural() -> None:
    """A REAL warm start must be judged warm, end to end.

    Every other behavioural case here is cold -- none passes a loadable `--init` -- so
    replacing the classification with a bare `warm = False` passed the entire suite
    while handing every warm run the 25.0 cold limit. That covers the 11-15 epoch band
    the orchestrator blames for walking qz5 and qz6 off their solutions, and the
    incident itself was a warm fine-tune. A gate whose warm/cold split is untested is
    a gate with one working half.

    6.4 epochs is chosen to sit between the two limits: refused as warm, allowed as
    cold. A test at 100 epochs would pass under either classification and prove
    nothing about the split.
    """
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "parent.pt"
        made = _run_cli(["--synthetic", "64", "--steps", "1", "--checkpoint", str(ckpt)])
        if not ckpt.exists():
            FAILURES.append(f"could not build a parent checkpoint; exit {made.returncode}\n"
                            f"      {(made.stdout + made.stderr).strip().splitlines()[-1:]}")
            return

        shard = Path(tmp) / "shard-0000.bin"
        _write_shard(shard, 4000)                      # 100 x 256 / 4000 = 6.4 epochs
        warm_args = ["--data", str(shard), "--init", str(ckpt),
                     "--steps", "100", "--batch-size", "256"]

        r = _run_cli(warm_args)
        out = r.stdout + r.stderr
        check("real --init is reported warm", "warm=True" in out or "warm-start" in out, True)
        check("6.4 epochs is refused as warm", r.returncode != 0, True)
        # `corpus-scale gate (`, not just `warm-start fine-tune`. The dose gate's refusal
        # carries the same parenthetical, so once both gates existed this assertion could
        # be satisfied by the WRONG gate: mutating train.py to pass warm_start=False here
        # -- every warm CLI run judged under the 25.0 cold limit -- left this suite green,
        # because the run was still refused, just by dose instead of by epochs. Name the
        # gate as well as the branch. test_training_dose.py:69 already does the converse.
        check("and names the warm branch", "warm-start fine-tune" in out, True)
        check("and it is the CORPUS-SCALE gate refusing, not the dose gate",
              "corpus-scale gate (" in out, True)
        if _trained(out):
            FAILURES.append("warm over-limit run trained before refusing")

        # The same corpus and budget, cold, is under the 25.0 limit and must train --
        # otherwise the case above would pass for any reason at all.
        r = _run_cli(["--data", str(shard), "--steps", "100", "--batch-size", "256"])
        out = r.stdout + r.stderr
        check("the same 6.4 epochs is allowed cold", r.returncode, 0)
        if not _trained(out):
            FAILURES.append("cold 6.4-epoch run did not train; the warm case proves nothing")


def test_warm_survives_the_checkpoint_vanishing() -> None:
    """The classification must come from the LOAD, not from the filesystem afterwards.

    `args.init.exists()` re-asked the filesystem at the gate, which runs one
    multi-second `load_shards` after the load. Delete or rotate the checkpoint in that
    window -- a weights prune, or filesystem attribute-cache staleness on the shared volume -- and a
    genuinely warm-started net read as COLD and took the 25.0 limit instead of 2.0,
    landing in the 11-15 epoch band that walked qz5 and qz6 off their solutions. That
    inverts the safe direction, so it is worth a real test rather than a source check.

    Made deterministic rather than racy: the data list repeats one small shard many
    times, so the parse phase is seconds of work off ~20 MB of disk, and the deletion
    is triggered by OBSERVING `init: warm-started` on stdout rather than by sleeping.
    If the parse still wins the race the case SKIPS with a message -- a flaky guard in
    the suite would be worse than none.
    """
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "parent.pt"
        # `bool(CompletedProcess)` is always True, so testing the call itself checks
        # nothing; the exit code has to be read explicitly.
        built = _run_cli(["--synthetic", "64", "--steps", "1",
                          "--checkpoint", str(ckpt), *TINY_NET])
        if built.returncode != 0 or not ckpt.exists():
            FAILURES.append(f"could not build a parent checkpoint for the TOCTOU case "
                            f"(exit {built.returncode})")
            return
        shard = Path(tmp) / "shard-0000.bin"
        _write_shard(shard, 4000)
        listing = Path(tmp) / "shards.txt"
        listing.write_text("\n".join([str(shard)] * 60), encoding="utf-8")

        proc = subprocess.Popen(
            [sys.executable, "-u", str(HERE / "train.py"), "--device", "cpu", *TINY_NET,
             "--data-list", str(listing), "--init", str(ckpt),
             "--steps", "100", "--batch-size", "256"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=HERE,
            env={**os.environ},
        )
        deleted = False
        lines = []
        try:
            for line in proc.stdout:
                lines.append(line)
                if not deleted and "init: warm-started" in line:
                    ckpt.unlink()                 # vanishes AFTER the load, BEFORE the gate
                    deleted = True
                if "QZTRAIN_SCALE" in line:
                    proc.kill()
                    break
            proc.wait(timeout=120)
        except Exception:
            proc.kill()
        out = "".join(lines)

        if not deleted:
            SKIPS.append("TOCTOU: never observed the warm-start line; race not staged")
            return
        if "QZTRAIN_SCALE" not in out:
            # A dead process is NOT a lost race. Without this the case reported a skip
            # when the run had crashed between the load and the gate.
            if proc.returncode not in (0, -9, None):
                FAILURES.append(f"TOCTOU case: the run died before the gate "
                                f"(exit {proc.returncode})")
            else:
                SKIPS.append("TOCTOU: the parse finished before the gate; race not staged")
            return
        # 60 x 4000 = 240,000 positions, so the ratio itself is far under either limit.
        # The assertion is purely about which limit was chosen.
        check("warm survives the checkpoint vanishing mid-run", "warm=True" in out, True)


def test_cli_reports_the_ratio() -> None:
    """The ratio has to be greppable from the CLI too, not just from /train."""
    with tempfile.TemporaryDirectory() as tmp:
        shard = Path(tmp) / "shard-0000.bin"
        _write_shard(shard, 100)
        r = _run_cli(["--data", str(shard), "--steps", "2", "--batch-size", "8"])
        out = r.stdout + r.stderr
        check("CLI prints QZTRAIN_SCALE", "QZTRAIN_SCALE" in out, True)
        check("and the computed epochs", "epochs=0.160" in out, True)


def test_env_raise_must_be_recorded() -> None:
    """Raising the limit by env is allowed, but never silently."""
    with tempfile.TemporaryDirectory() as tmp:
        shard = Path(tmp) / "shard-0000.bin"
        _write_shard(shard, 100)
        over = ["--data", str(shard), "--steps", "300", "--batch-size", "256"]

        # Env alone re-opens the gate: that is the two-token CLI bypass.
        r = _run_cli(over, env={"QZ_MAX_EPOCHS_COLD": "100000",
                                "QZ_MAX_EPOCHS_HARD_COLD": "100000"})
        out = r.stdout + r.stderr
        check("silent env raise is refused", r.returncode != 0, True)
        check("and says why", "QZ_EPOCH_OVERRIDE_REASON" in out, True)
        if _trained(out):
            FAILURES.append("silent env raise trained anyway")

        # With a reason it proceeds AND leaves a greppable record.
        r = _run_cli(["--data", str(shard), "--steps", "20", "--batch-size", "256"],
                     env={"QZ_MAX_EPOCHS_COLD": "100000",
                          "QZ_MAX_EPOCHS_HARD_COLD": "100000",
                          "QZ_EPOCH_OVERRIDE_REASON": "test: deliberate over-epoching"})
        out = r.stdout + r.stderr
        check("recorded override proceeds", r.returncode, 0)
        check("and stamps the run", "QZTRAIN_EPOCH_OVERRIDE" in out, True)
        check("with the reason", "deliberate over-epoching" in out, True)


def test_missing_init_is_not_warm() -> None:
    """A --init that does not exist is a COLD run, and must be judged as one.

    `load_init_weights` warns and continues with a random net, so `args.init is not
    None` classified a genuinely cold run as warm: the shipped 4000-step cold recipe
    was refused at 15.3 epochs against the 2.0 warm limit, citing a parent checkpoint
    that had never been loaded.
    """
    with tempfile.TemporaryDirectory() as tmp:
        shard = Path(tmp) / "shard-0000.bin"
        _write_shard(shard, 4000)                          # 20 x 256 / 4000 = 1.28 epochs
        missing = Path(tmp) / "nope" / "missing.pt"
        r = _run_cli(["--data", str(shard), "--init", str(missing),
                      "--steps", "20", "--batch-size", "256"])
        out = r.stdout + r.stderr
        check("missing --init run is judged cold and proceeds", r.returncode, 0)
        check("and reports warm=False", "warm=False" in out, True)


def test_cold_has_a_ceiling() -> None:
    """F2: allowEpochs must not be an unbounded raise on the cold branch."""
    refused("cold, allowEpochs=1e9",
            positions=7210, steps=3000, batch_size=256, warm_start=False,
            allow_epochs=1e9)
    refused("cold, allowEpochs=1e300 over a 1-position corpus",
            positions=1, steps=4000, batch_size=256, warm_start=False,
            allow_epochs=1e300)


def test_request_can_only_tighten() -> None:
    """F3: a per-request allowEpochs must never loosen a deployment setting."""
    with with_env(QZ_MAX_EPOCHS_WARM="0.5"):
        refused("warm, env tightened to 0.5, no request field",
                positions=36000, steps=1000, batch_size=256, warm_start=True)
        refused("warm, env tightened to 0.5, allowEpochs=8 tries to loosen",
                positions=36000, steps=1000, batch_size=256, warm_start=True,
                allow_epochs=8)
    with with_env(QZ_MAX_EPOCHS_COLD="1.0"):
        refused("cold, env tightened to 1.0, allowEpochs=99999 tries to loosen",
                positions=7210, steps=3000, batch_size=256, warm_start=False,
                allow_epochs=99999)
    # And with no env set, the request field must not raise the built-in default.
    refused("warm, allowEpochs=8 tries to raise the 2.0 default",
            positions=36000, steps=1000, batch_size=256, warm_start=True,
            allow_epochs=8)
    # Tightening is the one direction that must work.
    refused("warm, allowEpochs=0.5 tightens below an otherwise-passing 1.1",
            positions=70000, steps=300, batch_size=256, warm_start=True,
            allow_epochs=0.5)


def test_tightening_request_is_not_a_bypass() -> None:
    """A request that lands STRICTER than the default is not an override.

    The reason check ran before the `allowEpochs` clamp, so
    `QZ_MAX_EPOCHS_WARM=1000` with `allowEpochs: 1.0` -- an effective limit of 1.0,
    tighter than the 2.0 default -- was refused as a bypass. On /train that is a 500
    and a failed iteration for being more conservative than asked.
    """
    with with_env(QZ_MAX_EPOCHS_WARM="1000", QZ_EPOCH_OVERRIDE_REASON=None):
        try:
            check_corpus_scale(positions=700000, steps=300, batch_size=256,
                               warm_start=True, allow_epochs=1.0)
        except ValueError as exc:
            FAILURES.append(f"a tightening allowEpochs was refused: {exc}")
        # And it really is in force: 1.1 epochs is under 2.0 but over the 1.0 asked for.
        refused("effective limit 1.0 still refuses 1.1 epochs",
                positions=70000, steps=300, batch_size=256, warm_start=True,
                allow_epochs=1.0)


def test_deployment_env_is_itself_clamped() -> None:
    """An operator's env may tune the limit, but not past the hard ceiling."""
    with with_env(QZ_MAX_EPOCHS_WARM="1000"):
        refused("warm, env raised to 1000, still clamped by QZ_MAX_EPOCHS_HARD",
                positions=7210, steps=3000, batch_size=256, warm_start=True)
    with with_env(QZ_MAX_EPOCHS_COLD="1000000"):
        refused("cold, env raised to 1e6, still clamped by QZ_MAX_EPOCHS_HARD_COLD",
                positions=1, steps=4000, batch_size=256, warm_start=False)


# --- input hazards ------------------------------------------------------------

def test_rejects_shapes_that_silently_mean_something_else() -> None:
    base = dict(positions=70000, steps=300, batch_size=256, warm_start=True)
    for label, value in [
        ("inf", float("inf")), ("nan", float("nan")), ("negative", -1), ("zero", 0),
        ("1e400 -> inf", float("1e400")), ("True", True), ("False", False),
    ]:
        try:
            check_corpus_scale(**base, allow_epochs=value)
        except ValueError:
            continue
        FAILURES.append(f"allowEpochs={label}: accepted, want ValueError")
    # A zero-position corpus must raise rather than divide.
    try:
        check_corpus_scale(positions=0, steps=300, batch_size=256, warm_start=True)
        FAILURES.append("positions=0: accepted, want ValueError")
    except ValueError:
        pass


def test_env_hazards_fail_closed() -> None:
    for bad in ["inf", "nan", "-1", "0", "1e400"]:
        with with_env(QZ_MAX_EPOCHS_WARM=bad):
            try:
                check_corpus_scale(positions=70000, steps=300, batch_size=256,
                                   warm_start=True)
                FAILURES.append(f"QZ_MAX_EPOCHS_WARM={bad}: accepted, want ValueError")
            except ValueError:
                pass
    # Unset and empty both fall through to the default, which allows 1.1 epochs.
    for empty in [None, ""]:
        with with_env(QZ_MAX_EPOCHS_WARM=empty):
            allowed(f"QZ_MAX_EPOCHS_WARM={empty!r} falls back to the default",
                    positions=70000, steps=300, batch_size=256, warm_start=True)


def test_returns_the_computed_epochs() -> None:
    epochs = check_corpus_scale(positions=70000, steps=300, batch_size=256,
                                warm_start=True)
    check("returned epochs", round(epochs, 4), round(300 * 256 / 70000, 4))


def main_() -> int:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    for skipped in SKIPS:
        print(f"SKIP: {skipped}")
    if FAILURES:
        print(f"FAIL ({len(FAILURES)})")
        for f in FAILURES:
            print(f"  {f}")
        return 1
    tail = f" ({len(SKIPS)} skipped)" if SKIPS else ""
    print(f"all corpus-scale gate checks passed{tail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_())
