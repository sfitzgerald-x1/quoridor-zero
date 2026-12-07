#!/usr/bin/env python3
"""The heads reset: what it discards, what it keeps, and that the LIVE path runs it.

Run: .venv/bin/python test_reset_heads.py

Coverage is deliberately split, because the first version of this file had it all in the
wrong place. It exercised `train.py --reset-heads`, an entry point the orchestrator itself
describes as "a python invocation that no longer exists", and guarded the path the cluster
actually uses -- POST /train in inference-server.py -- with two substring greps. Replacing
the server's reset with `if False and spec.get("resetHeads")` left every check green.

So: the reset logic now lives in ONE function that both callers go through, tested here by
execution; and the server's CALL SITE is checked by parsing its AST, which a `if False
and ...` or a `requested=False` cannot satisfy.

The bug that motivated the restructure is the one BLOCKING #1 found: the server's copy sat
inside `if init:`, so a request carrying resetHeads with no init was accepted and dropped
in silence. Reachable at iteration 0, where the loop has no BEST_WEIGHTS. The arm would run
thirty iterations labelled "reset" and read as a clean null.
"""
import ast
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

import train
from model import QuoridorZeroNet
from train import apply_head_reset, drop_head_optimizer_state

FAIL = 0
def check(name, ok):
    global FAIL
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAIL += 1

HEAD_PREFIXES = ("policy", "value", "aux")


def champion(aux: bool = False):
    """A net whose heads are unmistakably TRAINED, so 'reset' cannot be confused
    with 'never touched'. Every head parameter is perturbed, and the BatchNorm
    running statistics are pushed far from their init."""
    torch.manual_seed(7)
    net = QuoridorZeroNet(aux=aux)
    with torch.no_grad():
        for module in net.head_modules():
            for p in module.parameters():
                p.add_(torch.randn_like(p) * 0.5 + 1.0)
        net.value_bn.running_mean.fill_(3.0)
        net.value_bn.running_var.fill_(7.0)
        for n, p in net.named_parameters():
            if n.startswith(("stem", "blocks")):
                p.add_(torch.randn_like(p) * 0.1)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    logits, value = net(torch.randn(4, 10, 9, 9))
    (logits.square().mean() + value.square().mean()).backward()
    opt.step()  # every parameter now owns Adam moments
    return net, opt


# ---------------------------------------------------------------- what it changes
net, opt = champion()
before = {n: p.clone() for n, p in net.named_parameters()}
bn_mean_before = net.value_bn.running_mean.clone()
names = apply_head_reset(net, opt, requested=True, warm_started=True)

check("every returned name is a head",
      all(n.startswith(HEAD_PREFIXES) for n in names))
check("every head parameter is returned",
      sorted(names) == sorted(n for n, _ in net.named_parameters()
                              if n.startswith(HEAD_PREFIXES)))
# ALL, not ANY. With `any`, skipping reset_parameters() on value_fc1/value_fc2 while still
# returning their names passed every check in this file -- the value head kept the
# champion's weights AND lost its Adam moments, which is worse than either alone, and the
# log said "9 tensors RE-INITIALISED".
check("EVERY head parameter actually moved",
      all(not torch.equal(p, before[n]) for n, p in net.named_parameters()
          if n.startswith(HEAD_PREFIXES)))
check("trunk is bit-identical",
      all(torch.equal(p, before[n]) for n, p in net.named_parameters()
          if n.startswith(("stem", "blocks"))))
check("BatchNorm running statistics were reset too",
      not torch.equal(net.value_bn.running_mean, bn_mean_before)
      and torch.equal(net.value_bn.running_mean, torch.zeros_like(bn_mean_before)))
check("no reset head keeps its Adam moments",
      not any(p in opt.state for n, p in net.named_parameters()
              if n.startswith(HEAD_PREFIXES)))
check("the trunk keeps ALL of its Adam moments",
      all(p in opt.state for n, p in net.named_parameters()
          if n.startswith(("stem", "blocks"))))

# ---------------------------------------------------------------- the refusal
net2, opt2 = champion()
snapshot = {n: p.clone() for n, p in net2.named_parameters()}
try:
    apply_head_reset(net2, opt2, requested=True, warm_started=False)
    check("a reset without a warm start is REFUSED", False)
except ValueError as exc:
    check("a reset without a warm start is REFUSED", "warm start" in str(exc))
except SystemExit:
    # SystemExit is a BaseException. The server awaits this call under
    # `except Exception`, so raising one there does not return a 500 -- it unwinds
    # asyncio and KILLS THE SERVING PROCESS, on a path one mis-set knob reaches.
    check("the refusal is an ordinary exception, not SystemExit", False)
check("the refused net was not modified",
      all(torch.equal(p, snapshot[n]) for n, p in net2.named_parameters()))

net3, opt3 = champion()
snap3 = {n: p.clone() for n, p in net3.named_parameters()}
check("not requested -> no reset, no names",
      apply_head_reset(net3, opt3, requested=False, warm_started=True) == []
      and all(torch.equal(p, snap3[n]) for n, p in net3.named_parameters()))

# ---------------------------------------------------------------- auxiliary heads
# aux_margin_fc/aux_plies_fc read the pooled statistics value_conv/value_bn produce, so
# resetting the value head without them leaves two heads fitted to a distribution that no
# longer exists -- confident nonsense driven into the trunk at the champion's step sizes.
net4, opt4 = champion(aux=True)
names4 = apply_head_reset(net4, opt4, requested=True, warm_started=True)
aux_names = [n for n in names4 if n.startswith("aux")]
check("aux heads are reset too when present", len(aux_names) == 6)
check("aux heads come back ZERO, as __init__ builds them",
      all(float(p.detach().abs().max()) == 0.0
          for n, p in net4.named_parameters() if n.startswith("aux")))
check("aux heads lose their Adam moments as well",
      not any(p in opt4.state for n, p in net4.named_parameters()
              if n.startswith("aux")))

# ---------------------------------------------------------------- the LIVE call site
# Parsed, not grepped. The previous guard matched the text `spec.get("resetHeads")`
# anywhere in the file, so `if False and spec.get("resetHeads"):` satisfied it.
server_src = Path("distributed/inference-server.py").read_text(encoding="utf-8")
tree = ast.parse(server_src)

calls = [n for n in ast.walk(tree)
         if isinstance(n, ast.Call)
         and isinstance(n.func, ast.Attribute) and n.func.attr == "apply_head_reset"]
check("the server calls apply_head_reset exactly once", len(calls) == 1)

if calls:
    call = calls[0]
    kwargs = {k.arg: k.value for k in call.keywords}
    check("its `requested` is derived from spec resetHeads",
          "requested" in kwargs and "resetHeads" in ast.dump(kwargs["requested"]))
    check("its `warm_started` is derived from init",
          "warm_started" in kwargs
          and any(isinstance(x, ast.Name) and x.id == "init"
                  for x in ast.walk(kwargs["warm_started"])))

    # It must not sit inside ANY conditional. Blacklisting the one spelling
    # `if init:` is not enough: `if init is not None:`, `if bool(init):` and
    # `if init and True:` all reintroduce blocking bug #1 with the old check green.
    # The rule is structural instead -- an unconditional statement of its function --
    # which no rewriting of the test expression can satisfy.
    def contains(node, target):
        return any(n is target for n in ast.walk(node))

    conditional = [
        n for n in ast.walk(tree)
        if isinstance(n, (ast.If, ast.Try, ast.While))
        and any(contains(b, call) for b in getattr(n, "body", []))
    ]
    check("the call is unconditional -- inside no `if` at all (blocking bug #1)",
          conditional == [])

# ---------------------------------------------------------------- end to end, CLI
with tempfile.TemporaryDirectory() as td:
    ck = Path(td) / "model.pt"
    cnet, copt = champion()
    torch.save({"model": cnet.state_dict(), "optimizer": copt.state_dict(),
                "channels": 128, "blocks": 15}, ck)
    r = subprocess.run([sys.executable, "train.py", "--reset-heads", "--synthetic", "8",
                        "--steps", "1", "--no-validate"],
                       capture_output=True, text=True, timeout=600)
    check("cold start is refused by the CLI too",
          r.returncode != 0 and "warm start" in (r.stderr + r.stdout))
    r2 = subprocess.run([sys.executable, "train.py", "--reset-heads", "--init", str(ck),
                         "--require-init", "--synthetic", "64", "--steps", "2",
                         "--no-validate", "--device", "cpu"],
                        capture_output=True, text=True, timeout=900)
    out = r2.stdout + r2.stderr
    check("warm start + reset runs end to end and says so",
          r2.returncode == 0 and "heads RE-INITIALISED" in out
          and "trunk and its moments kept" in out)
    if r2.returncode != 0:
        print(out[-1200:])

print()
print("all reset-heads checks passed" if FAIL == 0 else f"{FAIL} FAILED")
sys.exit(0 if FAIL == 0 else 1)
