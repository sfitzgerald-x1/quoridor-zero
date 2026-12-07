"""Self-checks for train-to-KL-threshold ("absorption") stopping.

Run: .venv/bin/python test_kl_threshold.py

Covers the decision rule in train.kl_stop plus a simulated training loop that
mirrors the server's loop structure in distributed/inference-server.py, so the
interaction between klCheckEvery, klWindow and the step cap is exercised without
needing a GPU, a checkpoint or shard files.
"""

from __future__ import annotations

from train import kl_stop

FAILURES: list[str] = []


def check(label: str, got, want) -> None:
    if got != want:
        FAILURES.append(f"{label}: got {got!r}, want {want!r}")


# ---------------------------------------------------------------- decision rule

# No target => never stops. This is what keeps fixed-step runs untouched, so it
# is checked even against readings that would trivially satisfy any threshold.
check("no target", kl_stop([0.0, 0.0, 0.0, 0.0], 4, 1000, 0, None), False)

# Window not yet full => no decision. Prevents a stop on the very first reading.
check("window not full", kl_stop([0.10], 4, 1000, 0, 0.40), False)
check("window exactly full", kl_stop([0.1, 0.1, 0.1, 0.1], 4, 1000, 0, 0.40), True)

# minSteps is a floor that outranks the threshold.
check("below minSteps", kl_stop([0.1] * 4, 4, 99, 100, 0.40), False)
check("at minSteps", kl_stop([0.1] * 4, 4, 100, 100, 0.40), True)

# The mean decides, not the last reading. A single dip under the target with the
# window still above it must NOT stop -- this is the noise case the rule exists
# for. Mean here is (0.60+0.60+0.60+0.10)/4 = 0.475, above 0.40.
check("single dip does not stop", kl_stop([0.60, 0.60, 0.60, 0.10], 4, 1000, 0, 0.40), False)
# ...and a single spike does not veto a converged window either:
# (0.10+0.10+0.10+0.60)/4 = 0.225, at or under 0.40.
check("single spike does not veto", kl_stop([0.10, 0.10, 0.10, 0.60], 4, 1000, 0, 0.40), True)

# Only the trailing window counts; earlier history must not drag the mean.
check("uses trailing window only",
      kl_stop([9.0, 9.0, 0.1, 0.1, 0.1, 0.1], 4, 1000, 0, 0.40), True)

# Boundary: equality stops (the target is "at or under", not "strictly under").
check("equality stops", kl_stop([0.40] * 4, 4, 1000, 0, 0.40), True)
check("just above does not", kl_stop([0.4001] * 4, 4, 1000, 0, 0.40), False)

# Degenerate window sizes must not stop rather than dividing by zero.
check("zero window", kl_stop([0.1, 0.1], 0, 1000, 0, 0.40), False)


# ------------------------------------------------------- simulated server loop

def simulate(kl_series, steps, kl_target, kl_check_every=25, kl_window=4,
             min_steps=0):
    """Mirror of the server loop: returns (steps_taken, stop_reason).

    kl_series(step) supplies the KL reading a check at that step would see.
    """
    kl_recent: list[float] = []
    kl_stop_step = None
    steps_taken = 0
    for step in range(steps):
        steps_taken = step + 1
        if kl_target is not None and steps_taken % kl_check_every == 0:
            kl_recent.append(kl_series(steps_taken))
            del kl_recent[:-kl_window]
            if kl_stop(kl_recent, kl_window, steps_taken, min_steps, kl_target):
                kl_stop_step = steps_taken
                break
    reason = ("klTarget" if kl_stop_step is not None
              else ("cap" if kl_target is not None else "fixed"))
    return steps_taken, reason


# A net that converges: KL decays from 0.60 toward 0.30. With target 0.40 it
# should stop well before the 4000-step cap, and report klTarget.
taken, reason = simulate(lambda s: 0.30 + 0.30 * (0.999 ** s), 4000, 0.40)
check("converging run stops early on klTarget", reason, "klTarget")
check("converging run stopped before cap", taken < 4000, True)

# A target below the irreducible floor must degrade to the cap, not spin.
taken, reason = simulate(lambda s: 0.46, 4000, 0.05)
check("unreachable target runs to cap", (taken, reason), (4000, "cap"))

# No target at all: full budget, reported as a fixed-step run.
taken, reason = simulate(lambda s: 0.46, 4000, None)
check("no target runs full budget", (taken, reason), (4000, "fixed"))

# The stop point must not depend on the cap. Same data, different caps => same
# steps spent. This is why the KL check uses klCheckEvery and not log_every,
# which is derived from `steps`.
a, _ = simulate(lambda s: 0.30 + 0.30 * (0.999 ** s), 4000, 0.40)
b, _ = simulate(lambda s: 0.30 + 0.30 * (0.999 ** s), 12000, 0.40)
check("stop point independent of cap", a, b)

# minSteps must be respected even when the very first window qualifies.
taken, reason = simulate(lambda s: 0.10, 4000, 0.40, min_steps=500)
check("minSteps floor honoured", taken >= 500, True)
check("minSteps run still stops on target", reason, "klTarget")

# A checked step is always a multiple of klCheckEvery.
taken, _ = simulate(lambda s: 0.10, 4000, 0.40, kl_check_every=25)
check("stops on a check boundary", taken % 25, 0)


if FAILURES:
    print(f"FAIL ({len(FAILURES)})")
    for f in FAILURES:
        print(f"  {f}")
    raise SystemExit(1)
print("test_kl_threshold: all checks passed")
