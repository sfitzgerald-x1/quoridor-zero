#!/usr/bin/env python3
"""The training-dose gate: refuse warm-start runs that move a converged net too far.

Run: .venv/bin/python test_training_dose.py

When CPU time is limited, set OMP_NUM_THREADS and MKL_NUM_THREADS to fit the
available CPU before running this test. On 2026-08-22 one case took 13 seconds
with a thread limit and over 10 minutes without it, at 880% CPU. These tests
run train.py directly, outside the inference server's thread guard.

The corpus-scale gate bounds epochs and is NOT sufficient: on 2026-08-20 a warm-start
fine-tune at 1.012 epochs -- inside the 2.0 limit, no override -- lost 262 Elo to its
own parent, because the learning rate was the historical loop's 2e-4 applied to a converged
net. (train.py's own from-scratch default is 2e-3, higher still.) The quantity that predicted every outcome that week was DOSE = steps x
lr: 0.024 gained +79, 0.060 lost 123 and 0.24 lost 262 -- all against BASE. The two
0.048 arms are -13 and -35 vs base (under one sd, so not measurably harmful) and -92 /
-114 vs the PEAK; an earlier version of this header reported the vs-peak figures as
"lost ~100" against base, which overstated them. They are gated because they give the
peak back, not because they were shown harmful. This file pins the gate to those
measurements, and to the fact that the from-scratch default is 2e-3, not 2e-4.

Every case that claims the gate FIRES is paired with one that claims it does NOT, so a
train.py that is simply broken cannot pass. The CLI case is behavioural -- the gate has
to refuse BEFORE a gradient step -- for the reason test_corpus_scale.py documents: a
source-text check was defeated four ways by review. Helpers are imported from that
file so the two suites cannot drift apart on what "trained" means.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import test_corpus_scale as base
from test_corpus_scale import (FAILURES, SKIPS, _run_cli, _trained, _write_shard, check,
                               with_env)
from train import DOSE_HARD_DEFAULT, DOSE_WARM_DEFAULT, check_training_dose


def refused(label: str, *, needle: str = "training-dose gate", **kwargs) -> None:
    try:
        check_training_dose(**kwargs)
    except ValueError as exc:
        check(f"{label}: names the gate", needle in str(exc), True)
        return
    FAILURES.append(f"{label}: was ALLOWED, expected a refusal ({kwargs})")


def allowed(label: str, **kwargs) -> float | None:
    try:
        return check_training_dose(**kwargs)
    except ValueError as exc:
        FAILURES.append(f"{label}: was REFUSED, expected allowed ({kwargs}): {exc}")
        return None


# --- the measured curve, as cases -------------------------------------------------

def test_the_incident_is_refused() -> None:
    # 1200 x 2e-4 = 0.24 -> -262 Elo. Inside the epoch gate; this is what it missed.
    refused("dose 0.24 (the -262 run)", steps=1200, lr=2e-4, warm_start=True)


def test_the_silent_default_is_refused() -> None:
    # 800 steps at train.py's 2e-3 default on a warm start: what happens when nobody
    # passes an lr. dose 1.6.
    refused("silent from-scratch default on a warm start", steps=800, lr=2e-3, warm_start=True)


def test_measured_harmful_doses_are_refused() -> None:
    refused("dose 0.060 (1200 @ 5e-5, -123)", steps=1200, lr=5e-5, warm_start=True)
    refused("dose 0.048 (2400 @ 2e-5, -114)", steps=2400, lr=2e-5, warm_start=True)


def test_the_peak_is_allowed() -> None:
    d = allowed("dose 0.024 (1200 @ 2e-5, +79)", steps=1200, lr=2e-5, warm_start=True)
    check("returned dose", None if d is None else round(d, 6), 0.024)
    allowed("dose 0.012 (1200 @ 1e-5, +56)", steps=1200, lr=1e-5, warm_start=True)


def test_dose_not_lr_is_the_quantity() -> None:
    # Same lr as the peak, double the steps: refused. Double the lr, half the steps
    # (same dose as the peak): allowed. The gate is on the product.
    refused("2400 @ 2e-5", steps=2400, lr=2e-5, warm_start=True)
    allowed("600 @ 4e-5 (dose-matched to the peak)", steps=600, lr=4e-5, warm_start=True)


def test_cold_start_is_not_gated() -> None:
    # The shipped cold recipe is 4000 x 2e-3 = dose 8.0 and has nothing to forget.
    d = allowed("cold start at the from-scratch recipe", steps=4000, lr=2e-3, warm_start=False)
    check("cold returns the dose anyway", None if d is None else round(d, 6), 8.0)


# --- the override machinery, mirrored from the epoch gate --------------------------

def test_env_raise_must_be_recorded() -> None:
    with with_env(QZ_MAX_DOSE_WARM="0.1", QZ_DOSE_OVERRIDE_REASON=""):
        refused("env raise without a reason", needle="must be recorded",
                steps=1200, lr=5e-5, warm_start=True)
    with with_env(QZ_MAX_DOSE_WARM="0.1", QZ_DOSE_OVERRIDE_REASON="LR probe, FOOTPRINT 2026-08-20"):
        allowed("env raise with a reason", steps=1200, lr=5e-5, warm_start=True)


def test_request_reason_admits_up_to_hard() -> None:
    # The loop sends its reason on the request, with NO env raise on the server: that
    # alone must admit its dose (0.24) and print the override line. Without the reason
    # the same request is refused. Above the hard ceiling a reason does not help.
    with with_env(QZ_MAX_DOSE_WARM="", QZ_DOSE_OVERRIDE_REASON=""):
        refused("loop dose, no reason", steps=1200, lr=2e-4, warm_start=True)
        allowed("loop dose, reason on the request", steps=1200, lr=2e-4, warm_start=True,
                override_reason="self-play loop: lr 2e-4 from the loop configuration")
        refused("above the hard ceiling even with a reason", steps=10000, lr=1e-2, warm_start=True,
                override_reason="trying it on")
        refused("blank reason is no reason", steps=1200, lr=2e-4, warm_start=True, override_reason="   ")


def test_hard_ceiling_clamps_the_env() -> None:
    # The env cannot open the gate wider than the hard ceiling, reason or not.
    with with_env(QZ_MAX_DOSE_WARM="1000", QZ_DOSE_OVERRIDE_REASON="trying it on"):
        refused("above the hard ceiling", steps=10000, lr=1e-2, warm_start=True)  # dose 100
        allowed("below the hard ceiling, with reason", steps=1200, lr=2e-3, warm_start=True)  # 2.4
    with with_env(QZ_MAX_DOSE_HARD="0.1", QZ_MAX_DOSE_WARM="", QZ_DOSE_OVERRIDE_REASON=""):
        # a tightened hard ceiling binds the request path too
        refused("request reason cannot pass a tightened hard ceiling", steps=1200, lr=2e-4,
                warm_start=True, override_reason="loop")


def test_request_can_only_tighten() -> None:
    # allowDose above the default is ignored; below the default it binds.
    refused("allowDose cannot raise", steps=1200, lr=5e-5, warm_start=True, allow_dose=1.0)
    refused("allowDose can lower", steps=1200, lr=2e-5, warm_start=True, allow_dose=0.01)
    with with_env(QZ_MAX_DOSE_WARM="1000", QZ_DOSE_OVERRIDE_REASON=""):
        # Env raised but request tightens it back under the default: not a bypass.
        allowed("tightening request is not a bypass", steps=1200, lr=2e-5, warm_start=True,
                allow_dose=0.025)


def test_rejects_nonsense() -> None:
    refused("negative steps", needle="non-negative", steps=-1, lr=1e-5, warm_start=True)
    refused("negative lr", needle="non-negative", steps=10, lr=-1e-5, warm_start=True)


def test_defaults_are_the_measured_ones() -> None:
    # If someone edits the constants, the docstring's numbers and this file disagree
    # loudly rather than the gate silently moving.
    check("warm default", DOSE_WARM_DEFAULT, 0.03)
    check("hard default", DOSE_HARD_DEFAULT, 5.0)


# --- the CLI path, behaviourally --------------------------------------------------

def test_cli_path_is_wired() -> None:
    """The gate must fire on the CLI path, BEFORE any gradient step, and only on warm."""
    with tempfile.TemporaryDirectory() as tmp:
        shard = Path(tmp) / "shard-0000.bin"
        _write_shard(shard, 100000)            # big enough that the EPOCH gate stays quiet
        ckpt = Path(tmp) / "parent.pt"
        made = _run_cli(["--synthetic", "64", "--steps", "1", "--checkpoint", str(ckpt)])
        if made.returncode != 0 or not ckpt.exists():
            FAILURES.append(f"could not build a parent checkpoint; exit {made.returncode}\n"
                            f"{made.stdout[-800:]}\n{made.stderr[-800:]}")
            return

        # Warm, 50 steps at the from-scratch default: dose 0.1, over the gate. 50 steps
        # x 256 over 100k positions is 0.128 epochs, so ONLY the dose gate can refuse.
        r = _run_cli(["--data", str(shard), "--init", str(ckpt), "--steps", "50",
                      "--batch-size", "256", "--lr", "2e-3"])
        out = r.stdout + r.stderr
        check("over-dose warm CLI run exits nonzero", r.returncode != 0, True)
        check("over-dose warm CLI run names THIS gate", "training-dose gate" in out, True)
        # The epoch gate's refusal opens with "corpus-scale gate (warm-start"; the dose
        # gate's message merely MENTIONS the corpus-scale gate. Match the refusal, not
        # the word.
        check("over-dose warm CLI run was not the epoch gate", "corpus-scale gate (" in out, False)
        if _trained(out):
            FAILURES.append("over-dose warm CLI run trained before refusing: the gate ran too late")

        # Same run inside the gate: must train. Otherwise the refusal above proves nothing.
        r = _run_cli(["--data", str(shard), "--init", str(ckpt), "--steps", "50",
                      "--batch-size", "256", "--lr", "2e-5"])
        out = r.stdout + r.stderr
        check("compliant warm CLI run exits zero", r.returncode, 0)
        check("compliant warm CLI run reports the dose", "QZTRAIN_DOSE" in out, True)
        if not _trained(out):
            FAILURES.append("compliant warm CLI run did not train; the refusal case proves nothing\n"
                            + out[-1200:])

        # And cold at the same over-dose must train: the gate is warm-only.
        r = _run_cli(["--data", str(shard), "--steps", "50", "--batch-size", "256",
                      "--lr", "2e-3"])
        out = r.stdout + r.stderr
        check("cold CLI run at dose 0.1 exits zero", r.returncode, 0)
        if not _trained(out):
            FAILURES.append("cold CLI run did not train; the warm/cold split is broken\n" + out[-1200:])


def test_http_handler_is_wired() -> None:
    """The /train handler must call the gate before the optimizer exists.

    Behavioural on the real handler: _train_blocking is driven with a spec that is
    INSIDE the epoch gate and OVER the dose gate, against a tiny net, and must raise
    the dose gate's error without having trained. No HTTP, no GPU: the handler is a
    plain method on the engine object.
    """
    try:
        import importlib.util, sys, torch  # noqa: F401
        spec = importlib.util.spec_from_file_location("isrv", base.HERE / "distributed" / "inference-server.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["isrv"] = mod
        try:
            spec.loader.exec_module(mod)
        except SystemExit:
            pass
    except Exception as exc:  # noqa: BLE001
        SKIPS.append(f"http handler not importable here: {exc}")
        return
    with tempfile.TemporaryDirectory() as tmp:
        shard = Path(tmp) / "shard-0000.bin"
        _write_shard(shard, 100000)
        lst = Path(tmp) / "shards.txt"; lst.write_text(str(shard) + "\n")
        ckpt = Path(tmp) / "parent.pt"
        made = _run_cli(["--synthetic", "64", "--steps", "1", "--checkpoint", str(ckpt)])
        if made.returncode != 0 or not ckpt.exists():
            SKIPS.append("http handler case: could not build a parent checkpoint")
            return
        # The handler is a method on Server; build the object without its socket or
        # engine. Only the attributes _train_blocking reads BEFORE the gate are set --
        # if the gate is moved after self.engine is touched, this raises AttributeError
        # and the case records it, which is the right outcome for a gate that moved.
        engine = mod.Server.__new__(mod.Server)
        engine.device = torch.device("cpu"); engine.dtype = torch.float32
        engine.default_channels = 8; engine.default_blocks = 1
        over = {"shardList": str(lst), "steps": 50, "lr": 2e-3, "batchSize": 256,
                "channels": 8, "blocks": 1, "init": str(ckpt), "requireInitOptimizer": False}
        try:
            engine._train_blocking(over)
            FAILURES.append("/train handler trained at dose 0.1 on a warm start: gate not wired")
        except ValueError as exc:
            check("/train refusal names the dose gate", "training-dose gate" in str(exc), True)
        except Exception as exc:  # noqa: BLE001
            # NOT a skip. The spec is valid and the stub carries everything the handler
            # reads up to the gate, so the only way to get here is to have gone PAST the
            # gate -- into the optimizer, the engine, the GPU. Mutation-verified: with
            # the handler's call removed this arrived as AttributeError('engine'), and
            # the first draft filed it as a skip. A skip on the one mutation the case
            # exists to catch is a green light on a broken gate.
            FAILURES.append(f"/train handler went past the dose gate: {type(exc).__name__}: {exc}")


def test_a_reason_cannot_defeat_a_deliberate_cap() -> None:
    """THE BLOCKING ONE. A per-request cap that any per-request string defeats is not a cap.

    The gate compared the dose against the HARD ceiling on the override path and discarded
    the resolved limit, so `allowDose: 0.001` admitted dose 0.24 -- while the refusal text
    promised "'allowDose' can only LOWER this limit". Same for a deployment that had
    tightened QZ_MAX_DOSE_WARM. A reason may excuse exceeding the BUILT-IN default; nothing
    excuses exceeding what the caller or the deployment asked for on top of it.
    """
    refused("allowDose 0.001 is not defeated by a reason", needle="set deliberately",
            steps=1200, lr=2e-4, warm_start=True, allow_dose=0.001,
            override_reason="the loop's standing reason")
    with with_env(QZ_MAX_DOSE_WARM="0.001", QZ_DOSE_OVERRIDE_REASON="tightened on purpose"):
        refused("a tightened QZ_MAX_DOSE_WARM is not defeated by a reason",
                needle="set deliberately", steps=1200, lr=2e-4, warm_start=True,
                override_reason="the loop's standing reason")
    # And the capability itself still works: above the BUILT-IN default, with a reason.
    allowed("a reason still admits above the built-in default", steps=1200, lr=2e-4,
            warm_start=True, override_reason="L1 of the augmented-loop plan runs here on purpose")


def test_the_hard_ceiling_cannot_be_raised_by_env() -> None:
    """Raising QZ_MAX_DOSE_HARD used to widen the override path AND go unrecorded.

    _epoch_limit demands QZ_DOSE_OVERRIDE_REASON only when the resolved LIMIT exceeds the
    built-in default -- and raising the hard env alone leaves the limit at 0.03, so nothing
    asked why. Combined with any request reason that admitted dose 20000. The epoch gate's
    analogue refuses; this now matches it.
    """
    with with_env(QZ_MAX_DOSE_HARD="1e9"):
        refused("a raised hard env does not open the override path", needle="hard ceiling",
                steps=1000, lr=20.0, warm_start=True, override_reason="anything at all")
    # Below the built-in hard ceiling it still works, so the clamp is a clamp and not a ban.
    with with_env(QZ_MAX_DOSE_HARD="1e9"):
        allowed("and still admits inside the built-in hard ceiling", steps=1200, lr=2e-3,
                warm_start=True, override_reason="deliberate, 2.4")


def test_a_nan_learning_rate_is_refused() -> None:
    """NaN compares False against everything, so `lr < 0` waved it through and so did
    `dose > limit`. The run trained with dose=nan and the gate reported success.
    Reachable as `--lr nan`, and over HTTP because json.loads accepts bare NaN."""
    refused("nan lr", needle="finite", steps=1200, lr=float("nan"), warm_start=True)
    refused("nan lr is refused even with a reason", needle="finite", steps=1200,
            lr=float("nan"), warm_start=True, override_reason="loop")
    refused("inf lr", needle="dose gate", steps=1200, lr=float("inf"), warm_start=True)


def test_the_override_log_line_names_the_dose() -> None:
    """`limit=` used to carry the DOSE, under the key the epoch gate uses for the resolved
    limit -- `limit=8 default=0.03` for a dose of 8 against a limit of 0.03. A grep-based
    audit read the wrong number off the gate's own record."""
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        check_training_dose(1200, 2e-4, warm_start=True, override_reason="on purpose")
    line = next((l for l in buf.getvalue().splitlines() if "QZTRAIN_DOSE_OVERRIDE" in l), "")
    check("the override line is emitted", bool(line), True)
    check("it reports the dose under dose=", "dose=0.24" in line, True)
    check("and the limit under limit=", f"limit={DOSE_WARM_DEFAULT:.10g}" in line, True)


def main_() -> int:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            # A crash in one case must not swallow the rest, or a single unrelated
            # breakage hides every other verdict AND the SKIP lines below.
            # test_symmetry.py:238 does the same.
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                FAILURES.append(f"{name}: crashed: {type(exc).__name__}: {exc}")
    for skipped in SKIPS:
        print(f"SKIP: {skipped}")
    if FAILURES:
        print(f"FAIL ({len(FAILURES)})")
        for f in FAILURES:
            print(f"  {f}")
        return 1
    tail = f" ({len(SKIPS)} skipped)" if SKIPS else ""
    print(f"all training-dose gate checks passed{tail}")
    return 0


def test_stated_cap_binds_even_with_a_reason() -> None:
    """A cap someone NAMES is not excused by a reason, whichever side of the default.

    `_epoch_limit` enforces can-only-tighten by clamping a spec value DOWN to the
    default, so a caller naming 0.05 had that number discarded and the resolved limit
    came back as 0.03 -- downstream, indistinguishable from naming nothing. The reason
    branch then opened to the hard ceiling. Measured before the fix: allowDose=0.05
    plus reason "x" admitted dose 4.9, 98x the stated cap.

    The realistic trigger is a dropped QZ_TRAIN_LR passthrough (twice now; see
    the historical passthrough tests) falling back to the 2e-3 default -- the shape
    that walked qz5 and qz6 off their solutions -- training under a reason the operator
    wrote believing they had capped an order of magnitude lower.
    """
    refused("allowDose=0.05 above the default", steps=24500, lr=2e-4, warm_start=True,
            allow_dose=0.05, override_reason="x")
    refused("allowDose=0.24 above the default", steps=12000, lr=2e-4, warm_start=True,
            allow_dose=0.24, override_reason="x")
    # The override is bounded, not removed.
    allowed("inside the stated cap", steps=1000, lr=2e-4, warm_start=True,
            allow_dose=0.24, override_reason="x")
    refused("sub-default cap still binds", steps=1200, lr=2e-4, warm_start=True,
            allow_dose=0.001, override_reason="x")


def test_a_request_cap_cannot_beat_a_tighter_deployment_cap() -> None:
    """The ceiling is the MINIMUM over every stated cap, never one-or-the-other.

    The first cut of the above fix read `allow_dose if allow_dose is not None else
    env`, which let a per-request field beat a tighter deployment cap. Measured:
    QZ_MAX_DOSE_WARM=0.001 with allowDose=5.0 and a reason admitted dose 2.4 -- the
    qz5/qz6 collapse shape, through a cap set 2400x lower -- in a change whose own
    description claimed it was strictly tightening. `_epoch_limit` records fixing this
    same request-beats-deployment shape once already.

    This combination is the case the original regression test omitted, which is exactly
    where the defect lived.
    """
    with with_env(QZ_MAX_DOSE_WARM="0.001"):
        refused("env 0.001 vs allowDose 5.0", steps=1200, lr=2e-3, warm_start=True,
                allow_dose=5.0, override_reason="x")
    with with_env(QZ_MAX_DOSE_WARM="0.01"):
        refused("env 0.01 vs allowDose 0.5", steps=2000, lr=2e-4, warm_start=True,
                allow_dose=0.5, override_reason="x")
    # And the tighter side wins when the REQUEST is the tighter one.
    with with_env(QZ_MAX_DOSE_WARM="0.5"):
        refused("allowDose 0.01 vs env 0.5", steps=1200, lr=2e-4, warm_start=True,
                allow_dose=0.01, override_reason="x")


if __name__ == "__main__":
    raise SystemExit(main_())
