#!/usr/bin/env python3
"""`build_module` must reconstruct whatever architecture a checkpoint carries.

Run: .venv/bin/python test_server_architecture.py

WHY THIS FILE EXISTS. `distributed/inference-server.py:build_module` is the ONE place every
serving copy of the network is built -- from a pointer, from a checkpoint on disk, or
from a just-trained net in this process -- and it took only `channels` and `blocks`. A
checkpoint carrying pooling parameters or a categorical head therefore failed its strict
load with `Unexpected key(s)`, and where that happens is what makes it serious:

  * on the PUBLISH path it runs AFTER model.pt is committed and weights.bin written, so
    the arm leaves both artifacts on disk with nothing published and the /train reply an
    error -- a run that produced a checkpoint nothing can serve;
  * on the SERVING path it is the wp-aux crash-loop that function's own docstring
    describes at length.

Neither is caught by any test of model.py, which is why two independent reviews were
needed to find it: every unit test passed and no such arm could complete one iteration.

The server module cannot be imported here (it opens sockets and parses argv), so the
function is extracted and executed against the same helper it calls.
"""
import ast
import sys
from pathlib import Path

import torch

import train as _trainer
from model import GPOOL_BLOCKS_DEFAULT, VALUE_BINS_DEFAULT, QuoridorZeroNet

FAIL = 0
def check(name, ok):
    global FAIL
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAIL += 1

SERVER = Path("distributed/inference-server.py")
source = SERVER.read_text(encoding="utf-8")

# Extract the SHIPPING function, never a retyped copy: this codebase has twice been
# bitten by a guard that tested its own re-implementation.
tree = ast.parse(source)
fn = next((n for n in tree.body
           if isinstance(n, ast.FunctionDef) and n.name == "build_module"), None)
check("build_module was found in the server", fn is not None)
if fn is None:
    sys.exit(1)

namespace = {"_TrainingNet": QuoridorZeroNet, "_trainer": _trainer, "torch": torch}
exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SERVER), "exec"), namespace)
build_module = namespace["build_module"]

device = torch.device("cpu")
cases = [
    ("classic", QuoridorZeroNet()),
    ("pooling", QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)),
    ("categorical", QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT)),
    ("both", QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT, value_bins=VALUE_BINS_DEFAULT)),
]
for label, net in cases:
    state = net.state_dict()
    try:
        built = build_module(state, 128, 15, device, torch.float32)
        ok = True
    except Exception as exc:                      # noqa: BLE001
        ok = False
        print(f"     {label}: {type(exc).__name__}: {str(exc)[:90]}")
    check(f"a {label} checkpoint can be published and served", ok)

# ...and the rebuilt module must actually BE that architecture, not merely load.
pooled_state = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT).state_dict()
rebuilt = build_module(pooled_state, 128, 15, device, torch.float32)
inner = getattr(rebuilt, "module", rebuilt)
check("the rebuilt module really carries the pooling blocks",
      [i for i, b in enumerate(inner.blocks) if b.gpool is not None]
      == list(GPOOL_BLOCKS_DEFAULT))
cat_state = QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT).state_dict()
inner2 = getattr(build_module(cat_state, 128, 15, device, torch.float32), "module", None)
inner2 = inner2 if inner2 is not None else build_module(cat_state, 128, 15, device, torch.float32)
check("and the categorical head, at the right bin count",
      getattr(inner2, "value_bins", 0) == VALUE_BINS_DEFAULT)

# The aux relaxation this function has always had must survive.
aux_state = QuoridorZeroNet(aux=True).state_dict()
try:
    build_module(aux_state, 128, 15, device, torch.float32)
    check("an aux checkpoint still serves (its heads are dropped here)", True)
except Exception as exc:                          # noqa: BLE001
    check(f"an aux checkpoint still serves ({type(exc).__name__})", False)

print()
print("all server-architecture checks passed" if FAIL == 0 else f"{FAIL} FAILED")
sys.exit(0 if FAIL == 0 else 1)
