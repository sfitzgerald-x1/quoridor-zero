"""Symmetry-KL and |dv| across the mirror -- plan section 5a item 4.

  Base (h2-iter-060): 0.53 / 0.29.  L1/L2 should drive these toward 0; L3 should not
  move much. This is the DIRECT test of whether augmentation was absorbed, and it is
  independent of Elo -- a net can score well and still not have learned the symmetry.

For each held-out position s with legal mask m:
    p       = softmax(logits(s))       restricted to m
    p_mirror= P^-1 . softmax(logits(M(s)))   mapped back through the policy permutation
    KL      = sum p log(p / p_mirror)   (symmetrised: mean of both directions)
    |dv|    = | v(s) - v(M(s)) |        the value head must agree with itself
M(s) is the left-right mirror from distributed/symmetry-perms.json -- the same file the
trainer augments with, so this measures the property that was actually trained.
"""
from pathlib import Path
import json, struct, sys
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_weights import load_model
from model import DEFAULT_BLOCKS, DEFAULT_CHANNELS

PERMS = json.load(open(Path(__file__).with_name("symmetry-perms.json")))
mf = np.array(PERMS["mirror"]["features"], dtype=np.int64)
mp = np.array(PERMS["mirror"]["policy"], dtype=np.int64)

HDR, MAGIC = 64, b"QZSHARD\0"
def read_shard(path, limit):
    buf = open(path, "rb").read()
    assert buf[:8] == MAGIC, path
    ver, hb, cnt, F, P, M, Z, RF, dt, SL = struct.unpack_from("<10I", buf, 8)
    rec = np.frombuffer(buf[HDR:], dtype="<f4").reshape(cnt, RF)
    n = min(cnt, limit)
    return rec[:n, :F].copy(), rec[:n, F+P:F+P+M].copy()

@torch.no_grad()
def measure(net, feats, mask):
    x  = torch.from_numpy(feats)
    xm = torch.from_numpy(feats[:, mf])
    lo, v  = net(x.reshape(len(feats), 10, 9, 9))
    lom, vm = net(xm.reshape(len(feats), 10, 9, 9))
    m = torch.from_numpy(mask)
    NEG = torch.finfo(lo.dtype).min
    p  = torch.softmax(lo.masked_fill(m == 0, NEG), dim=1)
    pm = torch.softmax(lom.masked_fill(torch.from_numpy(mask[:, mp]) == 0, NEG), dim=1)
    pm_back = torch.empty_like(pm); pm_back[:, torch.from_numpy(mp)] = pm   # map back
    eps = 1e-9
    kl_ab = (p * ((p + eps).log() - (pm_back + eps).log())).sum(1)
    kl_ba = (pm_back * ((pm_back + eps).log() - (p + eps).log())).sum(1)
    kl = 0.5 * (kl_ab + kl_ba)
    dv = (v.squeeze(-1) - vm.squeeze(-1)).abs()
    return float(kl.mean()), float(dv.mean())

shard = sys.argv[1]; limit = int(sys.argv[2])
feats, mask = read_shard(shard, limit)
print(f"held-out positions: {len(feats)} from {shard}\n")
print(f"  {'checkpoint':<34} {'symmetry-KL':>12} {'|dv| mirror':>12}")
for label, ck in [(a.split('=')[0], a.split('=')[1]) for a in sys.argv[3:]]:
    try:
        net, _ = load_model(Path(ck), DEFAULT_CHANNELS, DEFAULT_BLOCKS)
        kl, dv = measure(net.eval(), feats, mask)
        print(f"  {label:<34} {kl:12.4f} {dv:12.4f}")
    except Exception as e:
        print(f"  {label:<34}   FAILED: {type(e).__name__}: {e}")
