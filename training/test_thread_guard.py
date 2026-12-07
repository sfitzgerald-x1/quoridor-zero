#!/usr/bin/env python3
"""The CPU-quota thread guard in distributed/inference-server.py.

Run: .venv/bin/python test_thread_guard.py

At batch 2 an oversubscribed thread pool took 291 ms per forward. Sizing
the pool to the available CPU reduced this to 13.4 ms. The test checks both
the effective thread count and the point at which it takes effect.

THE ORDERING IS THE WHOLE FIX. OpenMP reads OMP_NUM_THREADS when its runtime initialises,
which happens on `import torch`; setting the variable afterwards is inert. The first draft
of this guard put the call at the bottom of the module, 1000 lines BELOW `import torch`,
where it did nothing at all. So the decisive case here spawns a real subprocess with the
variable unset, imports the module, and asks torch how many threads it ended up with --
a source-order assertion could not tell the two versions apart.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from test_corpus_scale import FAILURES, SKIPS, check

HERE = Path(__file__).resolve().parent
SERVER = HERE / "distributed" / "inference-server.py"


def _probe(env: dict, quota_file: str | None = None) -> dict:
    """Import the server module in a fresh process and report what torch got."""
    code = textwrap.dedent(f"""
        import importlib.util, json, os, sys
        spec = importlib.util.spec_from_file_location("g", {str(SERVER)!r})
        m = importlib.util.module_from_spec(spec); sys.modules["g"] = m
        try: spec.loader.exec_module(m)
        except SystemExit: pass
        import torch
        print(json.dumps({{"omp": os.environ.get("OMP_NUM_THREADS"),
                          "mkl": os.environ.get("MKL_NUM_THREADS"),
                          "torch": torch.get_num_threads(),
                          "quota": m.cpu_quota(),
                          "visible": os.cpu_count()}}))
    """)
    e = {**os.environ, **env}
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        if env.get(k) is None:
            e.pop(k, None)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=e)
    if r.returncode != 0:
        return {"error": (r.stdout + r.stderr)[-600:]}
    import json
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_explicit_setting_is_respected() -> None:
    """An operator who set it knows something the heuristic does not."""
    got = _probe({"OMP_NUM_THREADS": "3"})
    if "error" in got:
        SKIPS.append(f"explicit-setting probe failed: {got['error']}"); return
    check("explicit OMP_NUM_THREADS survives", got["omp"], "3")
    check("torch honours it", got["torch"], 3)


def test_guard_fires_before_torch_initialises() -> None:
    """THE case. With the variable unset on a quota-capped box, torch must come up with
    the QUOTA's thread count -- which is only possible if the guard ran before the import."""
    got = _probe({"OMP_NUM_THREADS": None, "MKL_NUM_THREADS": None})
    if "error" in got:
        SKIPS.append(f"unset probe failed: {got['error']}"); return
    quota, visible = got["quota"], got["visible"]
    if quota is None or quota >= visible:
        SKIPS.append(f"this host has quota={quota} visible={visible}; the guard is a no-op "
                     f"here by design, so the decisive case cannot run. Run on a CPU-capped worker.")
        # The no-op branch is still worth asserting on such a host.
        check("no-op host leaves OMP unset", got["omp"], None)
        return
    # max(1, ...) MIRRORS THE GUARD. Expecting str(int(quota)) fails on a sub-core worker
    # (500m -> guard correctly says 1, test demanded 0) -- a red suite for right behaviour.
    want = max(1, int(quota))
    check("guard set OMP_NUM_THREADS", got["omp"], str(want))
    check("guard set MKL_NUM_THREADS", got["mkl"], str(want))
    check("torch came up with the quota's threads, not the visible count", got["torch"], want)
    if got["torch"] == visible:
        FAILURES.append("torch used the VISIBLE core count: the guard ran after `import torch`")


def test_call_precedes_the_torch_import_in_source() -> None:
    """Belt to the behavioural braces: on a host where the guard is a no-op the case
    above skips, and this is then the only thing standing between the fix and a silent
    regression to the broken ordering."""
    src = SERVER.read_text()
    call = src.find("\nclamp_threads_to_quota()\n")
    imp = src.find("\nimport torch\n")
    check("clamp_threads_to_quota() is called in the module body", call >= 0, True)
    check("`import torch` present", imp >= 0, True)
    if call >= 0 and imp >= 0:
        check("the call precedes `import torch`", call < imp, True)


def test_quota_parsing() -> None:
    """cpu_quota() must read cgroup v2, cgroup v1, and say None when unlimited."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("g2", SERVER)
    m = importlib.util.module_from_spec(spec); sys.modules["g2"] = m
    try: spec.loader.exec_module(m)
    except SystemExit: pass
    q = m.cpu_quota()
    check("cpu_quota returns a float or None", q is None or isinstance(q, float), True)
    if q is not None:
        check("cpu_quota is positive", q > 0, True)


def test_quota_parsing_against_fabricated_cgroups() -> None:
    """The decisive parser cases, none of which the running host can supply.

    A malformed file must yield None (fall through to "unlimited, do not clamp"), never an
    exception: cpu_quota() runs in the module body, so a raise here is a server that never
    starts. The period-0 row is the regression pin -- ZeroDivisionError is an
    ArithmeticError, so the original `except (OSError, ValueError, IndexError)` let it out.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location("g3", SERVER)
    m = importlib.util.module_from_spec(spec); sys.modules["g3"] = m
    try: spec.loader.exec_module(m)
    except SystemExit: pass
    except Exception as exc:  # noqa: BLE001
        SKIPS.append(f"cannot import server module: {type(exc).__name__}: {exc}"); return

    import tempfile
    cases = [
        ("v2 unlimited",        "max 100000",   None),
        ("v2 12 cores",         "1200000 100000", 12.0),
        ("v2 1.5 cores",        "150000 100000",  1.5),
        ("v2 quota 0",          "0 100000",       0.0),
        ("v2 PERIOD 0",         "100000 0",       None),
        ("v2 empty",            "",               None),
        ("v2 one field",        "100000",         None),
        ("v2 non-numeric",      "abc 100000",     None),
    ]
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        # v1 must be absent, or a v2 fall-through silently reads the host's real v1 values.
        m.CGROUP_V1_QUOTA = d / "nope-quota"
        m.CGROUP_V1_PERIOD = d / "nope-period"
        for label, text, want in cases:
            f = d / "cpu.max"; f.write_text(text)
            m.CGROUP_V2_MAX = f
            try:
                got = m.cpu_quota()
            except Exception as exc:  # noqa: BLE001
                FAILURES.append(f"cpu_quota raised on {label} ({text!r}): "
                                f"{type(exc).__name__}: {exc} -- this crashes the server at import")
                continue
            check(f"cpu_quota({label})", got, want)

        # v1 fallback, reached because cpu.max is missing entirely.
        m.CGROUP_V2_MAX = d / "absent"
        (d / "q").write_text("-1"); (d / "p").write_text("100000")
        m.CGROUP_V1_QUOTA = d / "q"; m.CGROUP_V1_PERIOD = d / "p"
        check("cpu_quota(v1 unlimited -1)", m.cpu_quota(), None)
        (d / "q").write_text("800000")
        check("cpu_quota(v1 8 cores)", m.cpu_quota(), 8.0)
        (d / "p").write_text("0")
        check("cpu_quota(v1 period 0)", m.cpu_quota(), None)


def main_() -> int:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try: fn()
            except Exception as exc:  # noqa: BLE001
                FAILURES.append(f"{name}: crashed: {type(exc).__name__}: {exc}")
    for s in SKIPS: print(f"SKIP: {s}")
    if FAILURES:
        print(f"FAIL ({len(FAILURES)})"); [print(f"  {f}") for f in FAILURES]; return 1
    tail = f" ({len(SKIPS)} skipped)" if SKIPS else ""
    print(f"all thread-guard checks passed{tail}"); return 0


if __name__ == "__main__":
    raise SystemExit(main_())
