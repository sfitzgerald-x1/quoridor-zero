#!/usr/bin/env python3
"""The categorical value head: classification instead of MSE, same serving contract.

Run: .venv/bin/python test_categorical_value.py

The lever (NET-LEVERS-RESEARCH.md, Tier 1 B). The value head's only teacher is a +/-1
outcome that is close to a coin flip over most of the wall phase, and MSE on a
saturating tanh has vanishing gradient exactly where that target carries the most
information. Farebrother et al. (ICML 2024) report that training value functions by
classification "yields substantial improvements in scalability at little-to-no cost",
crediting robustness to noisy targets and non-stationarity -- the self-play situation.

What is pinned, in the order it can hurt:

1. OFF IS OFF -- the default net is parameter-for-parameter the old one.
2. THE SERVING CONTRACT IS UNCHANGED. `forward` returns ONE scalar in [-1, 1] either
   way, so the ONNX graph and every consumer are untouched.
3. IT IS TRAINED AS A DISTRIBUTION. Regressing the expectation would look healthy --
   the loss falls, the value tracks z -- while being a slower scalar head wearing 51
   bins, so the trainer's use of cross-entropy is asserted directly.
4. ONE TRUNK PASS. Deriving the logits with a second forward would update every
   BatchNorm twice per step, and the served model would carry statistics from batches
   it never saw.
"""
import sys

import torch

import train
from model import (VALUE_BINS_DEFAULT, QuoridorZeroNet, categorical_value_loss,
                   hl_gauss_target, load_state_dict_with_aux)

FAIL = 0
def check(name, ok):
    global FAIL
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAIL += 1

torch.manual_seed(11)
scalar = QuoridorZeroNet()
cat = QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT)

# --- 1. off is off
check("the default is unchanged (4,453,956 parameters)",
      scalar.parameter_count() == 4453956)
check("the default has no bin support buffer",
      "value_support" not in dict(scalar.named_buffers()))
def raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False

check("value_bins=1 is refused (a one-bin distribution is not a distribution)",
      raises(lambda: QuoridorZeroNet(value_bins=1)))
check("a negative bin count is refused", raises(lambda: QuoridorZeroNet(value_bins=-3)))

# --- 2. the serving contract
x = torch.randn(6, 10, 9, 9)
scalar.eval(); cat.eval()
with torch.no_grad():
    _, vs = scalar(x)
    _, vc = cat(x)
check("both heads return one scalar per position",
      vs.shape == (6,) and vc.shape == (6,))
check("the categorical value is inside the support, without a tanh",
      bool((vc.abs() <= 1.0).all()))

# --- 3. the target and the loss
support = cat.value_support
z = torch.tensor([-1.0, -0.5, 0.0, 0.37, 1.0, 1.0])
target = hl_gauss_target(z, support, 0.75)
check("every target row is a distribution",
      torch.allclose(target.sum(-1), torch.ones(6), atol=1e-6))
# The peak bin is asserted by its VALUE, not its index: the support now runs slightly
# past +/-1 so the endpoints are interior, which shifts every index. Hardcoded indices
# would have to be rewritten for any support change, and a test that needs rewriting
# whenever the code changes is not pinning anything.
check("its mass sits on the bin nearest z",
      all(int((support - zi).abs().argmin()) == int(row.argmax())
          for zi, row in zip(z.tolist(), target)))
check("it is SMOOTH, not one-hot (neighbours share mass)",
      float(target[2].max()) < 0.9 and int((target[2] > 1e-4).sum()) >= 3)
# The renormalisation matters most where the corpus lives: z = +/-1, where half the
# Gaussian falls outside the support entirely.
check("an endpoint target still sums to one after the tail is folded back",
      abs(float(target[0].sum()) - 1.0) < 1e-6)

# --- 4. one trunk pass, and the trainer really uses the distribution
cat.train()
before = [m.num_batches_tracked.item() for m in cat.modules()
          if hasattr(m, "num_batches_tracked")]
logits, value, bins = cat.forward_with_value_logits(x)
after = [m.num_batches_tracked.item() for m in cat.modules()
         if hasattr(m, "num_batches_tracked")]
check("forward_with_value_logits runs the trunk exactly once",
      all(a - b == 1 for a, b in zip(after, before)))
check("it returns policy logits, a scalar value and the bin logits",
      logits.shape == (6, 209) and value.shape == (6,) and bins.shape == (6, 51))

# The trainer must minimise the CROSS-ENTROPY, not the MSE of the expectation. A head
# whose logits already match the target has ~zero CE; one whose expectation matches but
# whose distribution is wrong does not.
peaked = torch.log(hl_gauss_target(z, support, 0.75).clamp_min(1e-9))
flat = torch.zeros_like(peaked)
check("cross-entropy separates a correct distribution from a flat one",
      float(categorical_value_loss(peaked, z, support))
      < float(categorical_value_loss(flat, z, support)) - 1.0)

# --- warm start replaces only the final layer
fresh = QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT)
result = load_state_dict_with_aux(fresh, scalar.state_dict())
check("only the value head's final layer starts fresh",
      result["fresh_value"] == ["value_fc2.bias", "value_fc2.weight"])
check("the trunk and the policy head are carried over",
      torch.equal(fresh.stem_conv.weight, scalar.stem_conv.weight)
      and torch.equal(fresh.policy_conv.weight, scalar.policy_conv.weight)
      and torch.equal(fresh.value_fc1.weight, scalar.value_fc1.weight))

# --- 5. THE TRAINER, actually run. Everything above tests the pieces; this tests that
# train_step USES them. A trainer that quietly regressed the expectation would satisfy
# every check so far while being a slower scalar head wearing 51 bins. The two are
# unmistakable by scale: cross-entropy over 51 bins starts near log(51) = 3.93, an MSE
# against z in [-1, 1] cannot exceed ~1.
batch_n = 16
features = torch.randn(batch_n, 10, 9, 9)
policy_target = torch.zeros(batch_n, 209)
policy_target[:, 0] = 1.0
legal_mask = torch.ones(batch_n, 209)
zb = torch.sign(torch.randn(batch_n))

cat_train = QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT)
opt = torch.optim.Adam(cat_train.parameters(), lr=1e-4)
_, v_cat, *_ = train.train_step(
    cat_train, opt,
    (features, policy_target, legal_mask, zb),
    weight_decay=0.0,
)
check(f"train_step reports a CROSS-ENTROPY for a categorical head ({float(v_cat):.2f})",
      float(v_cat) > 1.5)

scalar_train = QuoridorZeroNet()
opt2 = torch.optim.Adam(scalar_train.parameters(), lr=1e-4)
_, v_sc, *_ = train.train_step(
    scalar_train, opt2,
    (features, policy_target, legal_mask, zb),
    weight_decay=0.0,
)
check(f"and an MSE for the scalar head, unchanged ({float(v_sc):.2f})",
      float(v_sc) <= 1.5)

# --- 6. the blob cannot be silently misread either.
# A categorical head widens value.fc2 from (1, 64) to (51, 64). The container holds it
# fine -- shapes are in the manifest -- but a reader assuming one output would read the
# first row and call it the value, computing a DIFFERENT network from a well-formed
# file. So the formatVersion moves and the engine refuses on it; verified by running
# js/normal-duel-nn-runtime.mjs against a version-2 manifest, which fails
# 'unsupported_format_version'.
import json
import tempfile
from pathlib import Path

import export_weights as ew

tmp = Path(tempfile.mkdtemp())
def manifest_for(net, name):
    blob, man = tmp / f"{name}.bin", tmp / f"{name}.json"
    ew.export(net, blob, man)
    return json.loads(man.read_text())

classic_m = manifest_for(QuoridorZeroNet(), "classic")
cat_m = manifest_for(QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT), "cat")
check("a scalar net keeps formatVersion 1, so existing readers are untouched",
      classic_m["formatVersion"] == 1 and classic_m["architecture"]["valueBins"] == 0)
check("a categorical net moves to formatVersion 2, which the engine refuses on",
      cat_m["formatVersion"] == 2 and cat_m["architecture"]["valueBins"] == 51)
check("the manifest says which head produced the file",
      classic_m["architecture"]["valueHead"] == "scalar tanh"
      and cat_m["architecture"]["valueHead"] == "categorical")
by_name = {t["name"]: t for t in cat_m["tensors"]}
check("the wider value layer is carried with its true shape",
      by_name["value.fc2.weight"]["shape"] == [51, 64])

# --- 7. THE POLICY HEAD IS IN THE GRAPH.
# The first cut returned `policy_logits_from_planes(h)` from the RAW trunk output,
# skipping policy_conv entirely. It does not crash: the helper indexes planes 0/1/2 of
# whatever it is handed and a 128-channel trunk has those, so it built 209 "logits" out
# of three arbitrary trunk channels -- all non-negative, since the trunk ends in ReLU.
# policy_conv was then absent from the graph and its gradient None, so a categorical arm
# would have trained the policy loss against garbage and never updated the policy head,
# with every loss curve healthy and all twelve suites green. Comparing the two forward
# paths is the check that catches it.
probe = QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT)
probe.eval()
xs = torch.randn(5, 10, 9, 9)
with torch.no_grad():
    f_logits, f_value = probe(xs)
    w_logits, w_value, _ = probe.forward_with_value_logits(xs)
check("forward_with_value_logits returns the SAME policy logits as forward",
      torch.allclose(f_logits, w_logits, atol=1e-6))
check("and the same value", torch.allclose(f_value, w_value, atol=1e-6))
probe.train()
pl, _, pb = probe.forward_with_value_logits(xs)
(pl.sum() + pb.sum()).backward()
check("policy_conv is in the graph and receives gradient",
      probe.policy_conv.weight.grad is not None
      and float(probe.policy_conv.weight.grad.abs().sum()) > 0.0)

# --- 8. the target is unbiased where the corpus lives
sup8 = probe.value_support
check("the support extends past +/-1 so the endpoints are interior",
      float(sup8[0]) < -1.0 and float(sup8[-1]) > 1.0)
zs = torch.tensor([0.0, 0.5, 0.9, 1.0, -1.0])
means = (hl_gauss_target(zs, sup8, 0.75) * sup8).sum(dim=-1)
check("every target mean sits on z, including at +/-1",
      bool((means - zs).abs().max() < 1e-3))
probe.eval()
with torch.no_grad():
    _, big = probe(torch.randn(64, 10, 9, 9))
check("the served value is still clamped to [-1, 1]", bool((big.abs() <= 1.0).all()))

# --- 9. the loader will not swallow a real architecture change
def loads(model_net, ckpt_state):
    try:
        load_state_dict_with_aux(model_net, ckpt_state)
        return True
    except (ValueError, RuntimeError):
        return False

narrow = QuoridorZeroNet(value_bins=21)
check("a 21-bin checkpoint is REFUSED by a 51-bin model, not silently discarded",
      not loads(QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT), narrow.state_dict()))
check("...even when the support buffer is filtered out, as the server filters it",
      not loads(QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT),
                {k: v for k, v in narrow.state_dict().items() if k != "value_support"}))
check("a scalar checkpoint is still accepted",
      loads(QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT), QuoridorZeroNet().state_dict()))

# --- 10. every rebuild site can reconstruct the architecture from the tensors
from model import architecture_from_state
for label, built in [("classic", QuoridorZeroNet()),
                     ("categorical", QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT))]:
    arch = architecture_from_state(built.state_dict())
    rebuilt = QuoridorZeroNet(**arch)
    try:
        rebuilt.load_state_dict(built.state_dict())
        ok = True
    except RuntimeError:
        ok = False
    check(f"a {label} checkpoint rebuilds and strict-loads from its own tensors", ok)

# --- 11. THE SUPPORT MUST TRAVEL, AND MATCH.
# `value_support` is a fixed buffer, so a checkpoint that omits it loads clean and the
# model keeps its OWN. A model whose support runs to 1.0638 reading a checkpoint trained
# against one that stopped at 1.0 misreads every value by a scale factor, and nothing
# anywhere reports it -- the hazard the buffer's own comment names.
trained = QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT)
check("a categorical checkpoint WITHOUT its support is refused",
      not loads(QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT),
                {k: v for k, v in trained.state_dict().items() if k != "value_support"}))
mismatched = dict(trained.state_dict())
mismatched["value_support"] = torch.linspace(-1.0, 1.0, VALUE_BINS_DEFAULT)
check("a checkpoint whose support differs is refused",
      not loads(QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT), mismatched))
check("a matching categorical checkpoint still loads",
      loads(QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT), trained.state_dict()))

# ...and it needs a wire representation, or every non-Python consumer has to re-derive
# `1 / (1 - 4 * sigma / (bins - 1))` from a constant it cannot see.
from export_weights import folded_tensors
cat_tensors = folded_tensors(QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT))
check("the support is carried in weights.bin",
      "value.support" in cat_tensors
      and tuple(cat_tensors["value.support"].shape) == (VALUE_BINS_DEFAULT,))
check("and is absent from a scalar net's blob",
      "value.support" not in folded_tensors(QuoridorZeroNet()))

# --- 12. THE SUPPORT CHECK MUST WORK ACROSS DEVICES.
# The checkpoint arrives via map_location="cpu"; the model lives on the accelerator. A
# direct torch.allclose between them raises "Expected all tensors to be on the same
# device" -- from inside a guard whose entire purpose is to produce a clear refusal.
#
# This is not hypothetical and it is not cheap: it cost nl-cat three iterations and
# thirteen hours in production. The check fires ONLY when the checkpoint carries a
# support, i.e. categorical warm-starting from categorical, so iteration 1 seeds from
# the scalar champion, skips it, and looks perfectly healthy; every iteration after it
# fails, each having already burnt 1280 games of self-play.
#
# Every earlier test here ran CPU-only and therefore could not have caught it. Skipped
# rather than silently passed when no second device exists, because a check that cannot
# run is not a check that passed.
second = None
if torch.backends.mps.is_available():
    second = torch.device("mps")
elif torch.cuda.is_available():
    second = torch.device("cuda")

if second is None:
    print("SKIP no second device: the cross-device support check cannot run here")
else:
    cpu_ckpt = QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT).state_dict()
    on_device = QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT).to(second)
    try:
        load_state_dict_with_aux(on_device, cpu_ckpt)
        crossed = True
    except RuntimeError:
        crossed = False
    check(f"a categorical checkpoint warm-starts onto {second.type} without a device error",
          crossed)

    wrong = dict(cpu_ckpt)
    wrong["value_support"] = torch.linspace(-1.0, 1.0, VALUE_BINS_DEFAULT)
    check("and a genuinely mismatched support is STILL refused across devices",
          not loads(QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT).to(second), wrong))

print()
print("all categorical-value checks passed" if FAIL == 0 else f"{FAIL} FAILED")
sys.exit(0 if FAIL == 0 else 1)
