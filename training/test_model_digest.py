#!/usr/bin/env python3
"""Check inference tensor identity. Run from training with python test_model_digest.py."""

import hashlib
import importlib.util
import tempfile
from pathlib import Path

import torch

from model import QuoridorZeroNet, state_dict_sha256


failures = 0


def check(name, ok):
    global failures
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        failures += 1


server_path = Path(__file__).resolve().parents[1] / "play" / "infer_server.py"
spec = importlib.util.spec_from_file_location("infer_server", server_path)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)

torch.manual_seed(7)
torch.set_num_threads(1)
net = QuoridorZeroNet(channels=16, blocks=1)
optimizer = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9)
weight = net.stem_conv.weight
weight.grad = torch.ones_like(weight)
optimizer.step()
state = net.state_dict()

with tempfile.TemporaryDirectory() as directory:
    engines = []
    files = []
    models = []
    for label, extra in [("full", {"optimizer": optimizer.state_dict()}), ("bare", {})]:
        path = Path(directory) / label / "model.pt"
        path.parent.mkdir()
        torch.save({"model": state, **extra}, path)
        files.append(hashlib.sha256(path.read_bytes()).hexdigest())
        models.append(state_dict_sha256(torch.load(path, weights_only=True)["model"]))
        engines.append(server.Engine(str(path), 16, 1, torch.device("cpu")))

    check("optimizer state changes the checkpoint file digest", files[0] != files[1])
    check("optimizer state leaves the tensor digest unchanged", models[0] == models[1])
    check("Engine reports the two distinct file digests", [e.sha256 for e in engines] == files)
    check("Engine reports the shared unfolded tensor digest", [e.model_sha256 for e in engines] == models)

    # Loading into a float32 net normalizes checkpoint dtypes before they affect inference.
    double_state = {k: v.double() if v.is_floating_point() else v for k, v in state.items()}
    path = Path(directory) / "double.pt"
    torch.save({"model": double_state}, path)
    engine = server.Engine(str(path), 16, 1, torch.device("cpu"))
    check("Engine hashes the parameter dtype it serves", engine.model_sha256 == models[0])

digest = state_dict_sha256(state)
check("key insertion order leaves the digest unchanged",
      state_dict_sha256(dict(reversed(state.items()))) == digest)
state["stem_bn.num_batches_tracked"].add_(1)
check("eval ignores num_batches_tracked", state_dict_sha256(state) == digest)
state["stem_conv.weight"][0, 0, 0, 0] += 1
check("changing one inference tensor changes the digest", state_dict_sha256(state) != digest)

scalar = torch.tensor(1, dtype=torch.bfloat16)
scalar_digest = state_dict_sha256({"a": scalar})
check("scalar shape is part of the digest", scalar_digest != state_dict_sha256({"a": scalar.view(1)}))
check("dtype is part of the digest", scalar_digest != state_dict_sha256({"a": scalar.view(torch.int16)}))
check("tensor name is part of the digest", scalar_digest != state_dict_sha256({"b": scalar}))

raise SystemExit(1 if failures else 0)
