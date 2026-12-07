"""Uniform weight average over one replay window -- plan section 5a item 5.

ZERO training. If the average beats the arm's last checkpoint by > 30 Elo, the arm is
bouncing in a noise ball and the LR is too high; the published checkpoint should be the
average. L1's consecutive-delta cosine is -0.075 -- h2's random-walk value -- so this is
the test that says whether its +509 is a trajectory or a lucky point in the ball.

Averages floating parameters and buffers, including BatchNorm running statistics,
and retains integer buffers from the first checkpoint. Usage from training/:

    python distributed/polyak-window.py RUN_DIR FIRST LAST OUTPUT.pt
"""
import sys, torch
from pathlib import Path

arm, lo, hi, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
root = Path(arm) / "weights"
paths = []
for k in range(lo, hi + 1):
    dirname = f"iter-{k:03d}"
    distributed = root / dirname / "model.pt"
    local = root / f"{dirname}.pt"
    if distributed.is_file():
        paths.append(distributed)
    elif local.is_file():
        paths.append(local)
    else:
        print(f"missing iteration {k} in {root}", file=sys.stderr)
if len(paths) < 2:
    print(f"FAIL: only {len(paths)} checkpoints in {arm} [{lo},{hi}]"); sys.exit(1)

acc, n = None, 0
for p in paths:
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    if acc is None:
        acc = {k: v.clone().double() if torch.is_floating_point(v) else v.clone() for k, v in sd.items()}
    else:
        for k, v in sd.items():
            if torch.is_floating_point(acc[k]): acc[k] += v.double()
    n += 1
for k in acc:
    if torch.is_floating_point(acc[k]): acc[k] /= n

# Write in the same shape the loader expects: reuse the LAST checkpoint as the envelope
# so optimizer state / metadata keys keep whatever form the server reads.
ck = torch.load(paths[-1], map_location="cpu", weights_only=False)
ref = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
for k in ref:
    ref[k] = acc[k].to(ref[k].dtype) if torch.is_floating_point(acc[k]) else acc[k]
Path(out).parent.mkdir(parents=True, exist_ok=True)
torch.save(ck, out)
print(f"averaged {n} checkpoints ({paths[0].relative_to(root)}..{paths[-1].relative_to(root)}) -> {out}")
