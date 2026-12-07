#!/usr/bin/env python3
"""Adam's moments must follow the PARAMETER, not its position in the list.

Run: .venv/bin/python test_warm_start_moments.py

THE PRODUCTION FAILURE THIS EXISTS FOR. `nl-gpool` and `nl-cat` both died at their very
first training with

    RuntimeError: The size of tensor a (3) must match the size of tensor b (128)
                  at non-singleton dimension 3

and then spent three hours in restart loops. It is not a shape bug. Adam's state is keyed
by INDEX into the parameter list, and `load_optimizer_with_aux` restores it positionally
on the documented assumption that new parameters occupy the tail -- "the aux parameters
are constructed last". That is true of the aux heads and of nothing else:

  * a pooling block's parameters are INTERLEAVED into the trunk (blocks.4.gpool.* sits
    between blocks.4 and blocks.5), so every index after the first pooled block shifts
    and each restored moment lands on a DIFFERENT weight than the one it was measured
    for;
  * a categorical head keeps the parameter COUNT and changes a shape, which the length
    check the positional path relies on never looks at.

Every unit test passed while this was live, because they all built a FRESH optimizer.
The warm-start path is the one production uses and the one nothing exercised.

What is asserted here is not "it runs" but "every moment landed on its own parameter",
which is the property that was actually violated -- a run that merely does not crash can
still be applying one weight's second moment to another.
"""
import copy
import sys

import torch

import train
from model import (GPOOL_BLOCKS_DEFAULT, VALUE_BINS_DEFAULT, QuoridorZeroNet,
                   load_optimizer_by_name, load_state_dict_with_aux)

FAIL = 0
def check(name, ok):
    global FAIL
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAIL += 1


def champion():
    """A checkpoint with real, distinguishable Adam moments on every parameter."""
    torch.manual_seed(5)
    net = QuoridorZeroNet()
    opt = torch.optim.Adam(net.parameters(), lr=2e-5)
    logits, value = net(torch.randn(6, 10, 9, 9))
    (logits.square().mean() + value.square().mean()).backward()
    opt.step()
    by_name = {n: opt.state[p]["exp_avg"].clone()
               for n, p in net.named_parameters() if p in opt.state}
    return net.state_dict(), opt.state_dict(), by_name


state, saved_opt, champion_moments = champion()
batch = (torch.randn(8, 10, 9, 9), torch.zeros(8, 209), torch.ones(8, 209),
         torch.sign(torch.randn(8)))
batch[1][:, 0] = 1.0

CASES = [
    ("classic", QuoridorZeroNet(), 0),
    ("pooling", QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT), 4 * len(GPOOL_BLOCKS_DEFAULT)),
    ("categorical", QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT), 2),
    ("aux", QuoridorZeroNet(aux=True), 6),
]

for label, net, expected_fresh in CASES:
    load_state_dict_with_aux(net, state)
    opt = torch.optim.Adam(net.parameters(), lr=2e-5)
    # A DEEP COPY per case. `optimizer.load_state_dict` shares storage with what it is
    # handed, so the first case's `train_step` mutates the very tensors the later cases
    # compare against -- the checks below then fail for a reason that has nothing to do
    # with the code under test. Found by this file failing three cases and passing the
    # first, which is the shape of state bleeding between fixtures rather than a bug.
    fresh = load_optimizer_by_name(opt, net, copy.deepcopy(saved_opt), state)
    check(f"{label}: exactly {expected_fresh} parameter(s) start without moments "
          f"(got {fresh})", fresh == expected_fresh)

    # THE PROPERTY. Every restored moment must equal the champion's moment for the
    # parameter of the SAME NAME. Positional restoration satisfies "it ran"; only this
    # catches a moment applied to the wrong weight.
    mispaired = []
    for name, param in net.named_parameters():
        if param not in opt.state:
            continue
        want = champion_moments.get(name)
        got = opt.state[param]["exp_avg"]
        if want is None or want.shape != got.shape or not torch.equal(want, got):
            mispaired.append(name)
    check(f"{label}: every restored moment is its own parameter's", mispaired == [])

    # And a step must actually run -- this is the exact production exception.
    try:
        train.train_step(net, opt, batch, weight_decay=0.0)
        ok = True
    except RuntimeError as exc:
        ok = False
        print(f"     {label}: {str(exc)[:100]}")
    check(f"{label}: a warm-started training step runs", ok)

# The fresh ones must be exactly the parameters the architecture added, not an arbitrary
# 12 that happen to number 12.
pooled = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
load_state_dict_with_aux(pooled, state)
opt = torch.optim.Adam(pooled.parameters(), lr=2e-5)
load_optimizer_by_name(opt, pooled, saved_opt, state)
check("the parameters without moments are exactly the pooling ones",
      all("gpool" in n for n, p in pooled.named_parameters() if p not in opt.state)
      and all(p in opt.state for n, p in pooled.named_parameters() if "gpool" not in n))

# --- THE SERVER MUST USE IT. Everything above tests the helper; this tests that the
# path production runs calls it. Parsed, not grepped: the positional helper is still
# present and still correct for its own case, so a substring search for its name proves
# nothing, and a server that quietly went back to it would reproduce the exact outage
# this file is named for.
import ast
from pathlib import Path

server = Path("distributed/inference-server.py").read_text(encoding="utf-8")
tree = ast.parse(server)
calls = [n for n in ast.walk(tree)
         if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
         and n.func.attr in ("load_optimizer_by_name", "load_optimizer_with_aux")]
names = [c.func.attr for c in calls]
check("the server restores moments BY NAME",
      names.count("load_optimizer_by_name") == 1)
check("and never positionally", "load_optimizer_with_aux" not in names)
if names.count("load_optimizer_by_name") == 1:
    call = next(c for c in calls if c.func.attr == "load_optimizer_by_name")
    # It needs the model and the checkpoint's model state to reconstruct the saved
    # order; called with the old two-argument shape it would silently mis-restore.
    check("with four arguments: optimizer, net, saved optimizer, saved model state",
          len(call.args) == 4)

print()
print("all warm-start moment checks passed" if FAIL == 0 else f"{FAIL} FAILED")
sys.exit(0 if FAIL == 0 else 1)
