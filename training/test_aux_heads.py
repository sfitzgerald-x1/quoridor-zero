#!/usr/bin/env python3
"""Auxiliary value-side heads: off is bit-identical, on is loadable, and the export
contract does not move.

Run: .venv/bin/python test_aux_heads.py

Set OMP_NUM_THREADS and MKL_NUM_THREADS to fit the available CPU. These tests
call the trainer directly, outside the inference server's thread guard.

These checks cover three failures that would otherwise surface during training.

  1. THE ARM THAT CANNOT START. `load_state_dict` is strict on purpose -- a shape or key
     mismatch means the architecture moved under us. But the aux arm seeds from a CHAMPION
     checkpoint, which has no aux parameters, so plain strict loading refuses it at
     iteration 1. The relaxation must be surgical: aux keys may be absent, everything else
     keeps the old strictness, and an unexpected key is still fatal.

  2. THE EXPORT THAT SILENTLY GREW. export-onnx.py traces `forward`, and the inference
     server's contract is exactly P+1 floats -- every consumer asserts it. If aux outputs
     leak into `forward`, an aux-trained checkpoint stops being a drop-in for the fleet.
     So `forward` returns two tensors whether or not the heads exist.

  3. THE CENSORED TARGET TRAINED ON ANYWAY. A ply-capped game has no finished race: its
     margin and plies-to-end are censored, not merely noisy, and training on them teaches
     that a cut-off game ended in a dead heat. Those rows arrive with valid=0 and must
     contribute exactly nothing -- not "nearly nothing".
"""
from __future__ import annotations

import copy

import torch

import model


FAILURES = 0


def check(label: str, got, want) -> None:
    global FAILURES
    if got == want:
        print(f"ok   {label}")
    else:
        FAILURES += 1
        print(f"FAIL {label}\n       got  {got!r}\n       want {want!r}")


def check_raises(label: str, fn, needle: str) -> None:
    global FAILURES
    try:
        fn()
    except Exception as err:  # noqa: BLE001 - the message is the assertion
        if needle in str(err):
            print(f"ok   {label}")
        else:
            FAILURES += 1
            print(f"FAIL {label} -- wrong error: {err}")
        return
    FAILURES += 1
    print(f"FAIL {label} -- did not raise")


def net(aux: bool = False, seed: int = 0) -> model.QuoridorZeroNet:
    torch.manual_seed(seed)
    return model.QuoridorZeroNet(channels=16, blocks=2, aux=aux)


# --- 1. off is bit-identical ----------------------------------------------------------
x = torch.randn(4, model.INPUT_PLANES, model.BOARD_ROWS, model.BOARD_COLS)
base, withaux = net(aux=False, seed=7), net(aux=True, seed=7)
check("a net without aux has the parameter set it always had",
      sorted(k for k in base.state_dict() if k.startswith("aux_")), [])
lg0, v0 = base(x)
# Same seed, same trunk: the aux heads are built after the shared modules, so they must
# not perturb the RNG stream the trunk was drawn from.
withaux.load_state_dict({k: v for k, v in base.state_dict().items()}, strict=False)
lg1, v1 = withaux(x)
check("adding aux heads leaves policy bit-identical", torch.equal(lg0, lg1), True)
check("adding aux heads leaves value bit-identical", torch.equal(v0, v1), True)

# --- 2. the export contract -----------------------------------------------------------
check("forward returns two tensors without aux", len(base(x)), 2)
check("forward returns two tensors WITH aux", len(withaux(x)), 2)
check("aux outputs are reachable only by the training path",
      [tuple(t.shape) for t in withaux.forward_with_aux(x)],
      [(4, model.POLICY_SIZE), (4,), (4,), (4, model.WALL_MAP_SIZE), (4,)])
check_raises("a net without aux refuses the aux forward",
             lambda: base.forward_with_aux(x), "without aux heads")
# The traced graph is what actually ships. Tracing `forward` on an aux net must produce
# the same two outputs, or the fleet's P+1 contract breaks on the next export.
traced = torch.jit.trace(withaux, x)
check("a traced aux net still has two outputs", len(traced(x)), 2)

# --- 3. zero-init: the heads start silent ---------------------------------------------
_, _, margin0, wall0, plies0 = withaux.forward_with_aux(x)
check("the aux heads emit exactly zero before training",
      [float(margin0.detach().abs().max()), float(wall0.detach().abs().max()), float(plies0.detach().abs().max())],
      [0.0, 0.0, 0.0])

# --- 4. loading a checkpoint that predates the heads -----------------------------------
champion = copy.deepcopy(base.state_dict())          # no aux keys, as on the cluster
fresh = net(aux=True, seed=99)
info = model.load_state_dict_with_aux(fresh, champion)
check("a champion checkpoint loads into an aux net",
      sorted(k.split(".")[0] for k in info["fresh_aux"]),
      ["aux_margin_fc", "aux_margin_fc", "aux_plies_fc", "aux_plies_fc",
       "aux_wall_conv", "aux_wall_conv"])
check("the trunk really came from the checkpoint",
      torch.equal(fresh.stem_conv.weight, base.stem_conv.weight), True)
check("and the fresh aux heads are still zero",
      float(fresh.aux_margin_fc.weight.detach().abs().max()), 0.0)

# An aux checkpoint round-trips with nothing left fresh.
aux_ckpt = copy.deepcopy(withaux.state_dict())
again = net(aux=True, seed=123)
check("an aux checkpoint loads completely",
      model.load_state_dict_with_aux(again, aux_ckpt)["fresh_aux"], [])

# The strictness that is KEPT. These are the architecture-moved cases, and relaxing them
# is what "silently warm-start half a net" looks like.
missing_trunk = {k: v for k, v in champion.items() if k != "stem_conv.weight"}
# "required", not "non-auxiliary": TWO families may now be absent from a checkpoint --
# the aux heads and a trunk block's zero-initialised GlobalPoolBias -- so a message
# naming only the aux ones would describe the rule inaccurately. Everything else missing
# is still the architecture-moved case.
check_raises("a checkpoint missing a TRUNK parameter is still refused",
             lambda: model.load_state_dict_with_aux(net(aux=True), missing_trunk),
             "missing required parameters")
stranger = dict(champion)
stranger["some_new_head.weight"] = torch.zeros(1)
check_raises("a checkpoint carrying unknown parameters is still refused",
             lambda: model.load_state_dict_with_aux(net(aux=True), stranger),
             "has parameters this model does not")
# An aux checkpoint must NOT quietly load into a net built without the heads: that is the
# same silent-partial-load hazard pointing the other way.
check_raises("an aux checkpoint is refused by a non-aux net",
             lambda: model.load_state_dict_with_aux(net(aux=False), aux_ckpt),
             "has parameters this model does not")

# --- 5. the losses, and the censored rows ----------------------------------------------
torch.manual_seed(3)
n = 6
margin = torch.randn(n)
wall = torch.randn(n, model.WALL_MAP_SIZE)
plies = torch.randn(n)
mt, wt, pt = torch.randn(n), (torch.rand(n, model.WALL_MAP_SIZE) > 0.5).float(), torch.randn(n)
all_valid = torch.ones(n)
half = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

full = model.aux_losses(margin, wall, plies, mt, wt, pt, all_valid)
part = model.aux_losses(margin, wall, plies, mt, wt, pt, half)
# Scoring only the first three rows must equal scoring those same three rows alone --
# masking has to divide by the VALID count, not the batch size, or the effective learning
# rate on these heads sags in batches that carry more capped games.
first3 = model.aux_losses(margin[:3], wall[:3], plies[:3], mt[:3], wt[:3], pt[:3], torch.ones(3))
for key in ("margin", "wall_map", "plies"):
    check(f"masked {key} loss equals the loss on the valid rows alone",
          bool(torch.allclose(part[key], first3[key], atol=1e-6)), True)

# Corrupting a masked-out row must not move the loss at all.
wrecked = margin.clone()
wrecked[4] = 1e6
part2 = model.aux_losses(wrecked, wall, plies, mt, wt, pt, half)
check("a censored row cannot influence the loss",
      bool(torch.equal(part["margin"], part2["margin"])), True)
check("...and would have, were it valid",
      bool(not torch.isclose(full["margin"],
                             model.aux_losses(wrecked, wall, plies, mt, wt, pt, all_valid)["margin"])),
      True)
check("an all-censored batch is finite, not a divide-by-zero",
      bool(torch.isfinite(model.aux_losses(margin, wall, plies, mt, wt, pt, torch.zeros(n))["margin"])),
      True)

# --- 6. the normalisation constants are the measured ones ------------------------------
# Calibrated on the 306-game A2 corpora: |margin| p50 5, p90 22, p99 31, max 36. A scale of
# 8 saturates the top decile into a constant target; these keep p90 inside tanh's
# informative range.
check("margin scale keeps the measured p90 unsaturated",
      bool(torch.tanh(torch.tensor(22.0 / model.MARGIN_TANH_SCALE)) < 0.95), True)
check("margin scale still resolves the measured median",
      bool(torch.tanh(torch.tensor(5.0 / model.MARGIN_TANH_SCALE)) > 0.25), True)



# --- 7. the optimizer state, one layer below the model --------------------------------
# This is the failure that hides behind a successful model load: the champion's Adam
# state covers the base parameters only, and an aux net has six more, so `plain
# load_state_dict` raises "a parameter group that doesn't match the size of optimizer's
# group" AFTER everything above it has gone right. Found by probing a live arm server,
# not by reading.
base_net = net(aux=False, seed=11)
base_opt = torch.optim.Adam(base_net.parameters(), lr=1e-3)
x2 = torch.randn(2, model.INPUT_PLANES, model.BOARD_ROWS, model.BOARD_COLS)
base_net(x2)[1].sum().backward()
base_opt.step()                                   # real Adam moments exist now
saved_opt = copy.deepcopy(base_opt.state_dict())
saved_model = copy.deepcopy(base_net.state_dict())

aux_net = net(aux=True, seed=12)
model.load_state_dict_with_aux(aux_net, saved_model)
aux_opt = torch.optim.Adam(aux_net.parameters(), lr=1e-3)
check_raises("a plain optimizer load still refuses the size mismatch",
             lambda: aux_opt.load_state_dict(saved_opt), "doesn't match")

aux_opt = torch.optim.Adam(aux_net.parameters(), lr=1e-3)
fresh = model.load_optimizer_with_aux(aux_opt, saved_opt)
check("exactly the six aux tensors start without moments", fresh, 6)
# The restored moments must be the SAVED ones, not a fresh zero state -- a warm start
# that silently drops Adam's moments is the reset class this project has paid for.
restored = aux_opt.state_dict()["state"]
check("the base parameters kept their saved moments",
      bool(torch.equal(restored[0]["exp_avg"], saved_opt["state"][0]["exp_avg"])), True)
check("and the group is widened to the whole parameter set",
      len(aux_opt.state_dict()["param_groups"][0]["params"]), len(list(aux_net.parameters())))
# A step must work, creating moments for the new tensors rather than erroring. Every
# output is summed, so every parameter gets a gradient -- backpropping through one head
# only would leave the other heads stateless for an honest reason and make the count
# below a puzzle rather than a check.
sum(t.sum() for t in aux_net.forward_with_aux(x2)).backward()
aux_opt.step()
check("a step creates moments for the fresh parameters",
      len(aux_opt.state_dict()["state"]), len(list(aux_net.parameters())))

# An exact match must still load exactly, and a SHRUNK architecture is still refused.
same_opt = torch.optim.Adam(net(aux=False, seed=13).parameters(), lr=1e-3)
check("an exactly-matching optimizer state loads with nothing fresh",
      model.load_optimizer_with_aux(same_opt, saved_opt), 0)
big = copy.deepcopy(aux_opt.state_dict())
check_raises("an optimizer state LARGER than the model is refused",
             lambda: model.load_optimizer_with_aux(
                 torch.optim.Adam(net(aux=False, seed=14).parameters(), lr=1e-3), big),
             "the architecture shrank")

print("\nall ok" if FAILURES == 0 else f"\n{FAILURES} FAILED")
raise SystemExit(0 if FAILURES == 0 else 1)
