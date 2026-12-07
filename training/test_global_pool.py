#!/usr/bin/env python3
"""Trunk global pooling: off by default, a no-op at init, and never silently exported.

Run: .venv/bin/python test_global_pool.py

The lever (NET-LEVERS-RESEARCH.md, Tier 1 D). Depth in this trunk is BFS iterations, so
15 blocks buy LOCAL reach and nothing global -- yet race tempo, wall stock and who is
ahead are board-level facts, and no convolution can condition its local features on them.
KataGo's ablation puts removing global pooling at 1.60x slower to a given strength.

Three properties, in the order they can hurt:

1. OFF IS OFF. The default builds the network every existing checkpoint was written
   from, parameter for parameter, so no run predating this can be perturbed.
2. ON IS A NO-OP AT INITIALISATION. The pooling FC is zero-initialised, so a net that
   warm-starts from a champion is BIT-IDENTICAL to it until training moves it. An arm
   then earns its divergence instead of starting with one.
3. IT CANNOT BE SILENTLY EXPORTED. The hand-written blob format enumerates tensors it
   knows; a pooling trunk would export a well-formed file describing a DIFFERENT network,
   every consumer would evaluate the plain block, and nothing would error. That is this
   project's defining failure, so the exporter refuses.
"""
import sys

import torch

from export_weights import folded_tensors
from model import (GPOOL_BLOCKS_DEFAULT, QuoridorZeroNet, load_state_dict_with_aux)

FAIL = 0
def check(name, ok):
    global FAIL
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAIL += 1

torch.manual_seed(3)
plain = QuoridorZeroNet()
pooled = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)

# --- 1. off is off
check("the default builds no pooling parameters",
      not any("gpool" in k for k in plain.state_dict()))
check("the default's parameter count is unchanged (4,453,956)",
      plain.parameter_count() == 4453956)
check("pooling is confined to the requested blocks",
      [i for i, b in enumerate(pooled.blocks) if b.gpool is not None]
      == list(GPOOL_BLOCKS_DEFAULT))

# --- 2. on is a no-op at init
result = load_state_dict_with_aux(pooled, plain.state_dict())
check("a champion checkpoint warm-starts a pooling net",
      len(result["fresh_gpool"]) == 21 and result["fresh_aux"] == [])
plain.eval()
pooled.eval()
x = torch.randn(4, 10, 9, 9)
with torch.no_grad():
    a_logits, a_value = plain(x)
    b_logits, b_value = pooled(x)
check("the warm-started pooling net is IDENTICAL to its seed",
      torch.allclose(a_logits, b_logits, atol=1e-6)
      and torch.allclose(a_value, b_value, atol=1e-6))
# ...because the bias is zero, not because the branch is skipped.
check("the pooling branch really runs (it is zero, not absent)",
      all(float(b.gpool(torch.randn(2, 128, 9, 9)).abs().max()) == 0.0
          for b in pooled.blocks if b.gpool is not None))
# Once trained away from zero it must actually change the output, or it is decoration.
with torch.no_grad():
    for block in pooled.blocks:
        if block.gpool is not None:
            block.gpool.fc.bias.add_(0.05)
    c_logits, c_value = pooled(x)
check("a non-zero bias changes the output",
      not torch.allclose(a_logits, c_logits, atol=1e-6))

# --- 3. it cannot be silently MISREAD
# The pooling tensors ARE exported -- this container is a named list of shaped float32
# tensors and can hold them -- but a reader built for the classic net would skip the
# ones it does not recognise and evaluate the plain block, computing a DIFFERENT network
# from a well-formed file. So the manifest's formatVersion moves, and the engine refuses
# on it (js/normal-duel-nn-runtime.mjs: 'unsupported_format_version'). The bump is the
# whole reason writing the extra tensors is safe.
import json
import tempfile
from pathlib import Path

import export_weights as ew

check("a classic net still exports exactly 70 tensors",
      len(folded_tensors(QuoridorZeroNet())) == 70)
pool_tensors = folded_tensors(QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT))
check("a pooling net exports four extra tensors per pooled block",
      len(pool_tensors) == 70 + 4 * len(GPOOL_BLOCKS_DEFAULT))
check("the pooling BatchNorm travels folded into a scale and a bias",
      "block4.gpool.bn.scale" in pool_tensors and "block4.gpool.bn.bias" in pool_tensors)

tmp = Path(tempfile.mkdtemp())
def manifest_for(net, name):
    blob, man = tmp / f"{name}.bin", tmp / f"{name}.json"
    ew.export(net, blob, man)
    return json.loads(man.read_text())

classic_manifest = manifest_for(QuoridorZeroNet(), "classic")
pool_manifest = manifest_for(QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT), "pool")
check("a classic net keeps formatVersion 1, so every existing reader is untouched",
      classic_manifest["formatVersion"] == 1)
check("a pooling net moves to formatVersion 2, which the engine refuses on",
      pool_manifest["formatVersion"] == 2)
check("the manifest names the architecture rather than leaving it implicit",
      classic_manifest["architecture"]["gpoolBlocks"] == []
      and pool_manifest["architecture"]["gpoolBlocks"] == list(GPOOL_BLOCKS_DEFAULT))

# --- the reset lever must not touch the trunk's pooling
fresh = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
check("reset_heads leaves pooling alone (it is trunk, not a head)",
      not any("gpool" in n for n in fresh.reset_heads()))
breakdown = fresh.parameter_breakdown()
check("pooling is counted in the trunk and the breakdown still sums",
      sum(breakdown.values()) == fresh.parameter_count()
      and breakdown["trunk"] > plain.parameter_breakdown()["trunk"])

# --- a genuinely missing trunk parameter is still fatal
try:
    state = plain.state_dict()
    state.pop("stem_conv.weight")
    load_state_dict_with_aux(QuoridorZeroNet(), state)
    check("a missing trunk parameter is still refused", False)
except ValueError as exc:
    check("a missing trunk parameter is still refused", "stem_conv" in str(exc))

print()
print("all global-pool checks passed" if FAIL == 0 else f"{FAIL} FAILED")
sys.exit(0 if FAIL == 0 else 1)
