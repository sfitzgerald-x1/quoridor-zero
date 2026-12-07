#!/usr/bin/env python3
"""Strip the prior-shaped cluster from a corpus's policy targets (R2's arm A1').

    python3 distributed/corpus-strip-prior.py --in DIR --out DIR --teacher CKPT/model.pt [--tol 0.15] [--list FILE]

WHY. The engine that generated every distillation corpus this week (origin/main at
Quoridor Zero #35, wasm ce7de073) labels with an un-normalised completed-Q and completes
UNVISITED actions with the raw root net value. With a saturated value head that makes
the target a coin-flip mixture: ~36% near one-hot on the searched moves, ~30-45% equal
to the net's own prior RESTRICTED TO THE MOVES THE SEARCH DID NOT EXAMINE (research/R2,
2026-08-22). The second mode is an anti-search label. This tool removes it without
re-running any search: recover the teacher prior p on the legal set, find the cluster
of actions whose log(t/p) is constant (the unvisited set -- under either formula every
unvisited action shares one completion value, so their target ratio to the prior is
one number), and keep only the target mass OUTSIDE that cluster.

Per record, with L the legal set, t the recorded target, p = masked softmax of the
teacher logits:
  lr_a = ln(t_a / max(p_a, 1e-9))            for a in L with t_a > 0
  C    = { a : |lr_a - median(lr)| < tol }    the prior-shaped cluster
  if some t_a > 0 lies outside C:  t'_a = t_a * 1[a not in C] / sum     (searched moves only)
  else (search separated nothing, ~10%): keep t   -- the prior IS the right target there
  if the searched set underflowed to all-zero in f32 (~1%): keep t and count it
Records are never dropped: the output has the SAME positions in the SAME order as the
input, so a student trained on it differs from the winning recipe in one column only.
Invariants enforced per record: mass only inside L, sums to 1 within 1e-5, finite.
"""
from pathlib import Path
import argparse, importlib.util, json, os, struct, sys
import numpy as np, torch

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--teacher", required=True); ap.add_argument("--tol", type=float, default=0.15)
ap.add_argument("--list", default=None); ap.add_argument("--server", default=str(Path(__file__).with_name("inference-server.py")))
a = ap.parse_args()

spec = importlib.util.spec_from_file_location("isrv", a.server); m = importlib.util.module_from_spec(spec); sys.modules["isrv"] = m
try: spec.loader.exec_module(m)
except SystemExit: pass
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pl = torch.load(a.teacher, map_location="cpu", weights_only=True)
net = m._TrainingNet(channels=pl["channels"], blocks=pl["blocks"]); net.load_state_dict(pl["model"]); net.eval().to(dev)

HDR = 64; MAGIC = b"QZSHARD\0"
os.makedirs(a.out, exist_ok=True)
shards = sorted(f for f in os.listdir(a.inp) if f.startswith("shard-") and f.endswith(".bin"))
tot = dict(records=0, stripped=0, kept_no_separation=0, kept_underflow=0, ent_before=0.0, ent_after=0.0, top1_before=0.0, top1_after=0.0, flips=0, mass_removed=0.0)
def ent(p): q = p[p > 0]; return float(-(q * np.log(q)).sum())
for f in shards:
    buf = open(os.path.join(a.inp, f), "rb").read()
    assert buf[:8] == MAGIC, f
    ver, hb, cnt, F, P, M, Z, RF, dt, SL = struct.unpack_from("<10I", buf, 8)
    assert ver == 2 and hb == HDR and RF == F + P + M + Z + SL and len(buf) == HDR + cnt * RF * 4, f
    rec = np.frombuffer(buf[HDR:], dtype="<f4").reshape(cnt, RF).copy()
    feats = torch.from_numpy(rec[:, :F]).view(cnt, 10, 9, 9).to(dev)
    mask_t = torch.from_numpy(rec[:, F + P:F + P + M]).to(dev)
    with torch.no_grad():
        logits = torch.cat([net(feats[i:i + 2048])[0] for i in range(0, cnt, 2048)])
        prior = logits.masked_fill(mask_t < 0.5, -1e9).softmax(-1).cpu().numpy()
    for i in range(cnt):
        t = rec[i, F:F + P]; mk = rec[i, F + P:F + P + M] > 0.5; p = prior[i]
        tot["records"] += 1; tot["ent_before"] += ent(t); tot["top1_before"] += float(t.max()); a0 = int(t.argmax())
        nz = (t > 0) & mk
        if nz.sum() == 0:
            tot["kept_underflow"] += 1; tot["ent_after"] += ent(t); tot["top1_after"] += float(t.max()); continue
        lr = np.log(t[nz] / np.maximum(p[nz], 1e-9)); med = np.median(lr)
        in_cluster = np.zeros(P, bool); in_cluster[np.where(nz)[0]] = np.abs(lr - med) < a.tol
        outside = nz & ~in_cluster
        if outside.sum() == 0:
            tot["kept_no_separation"] += 1; tot["ent_after"] += ent(t); tot["top1_after"] += float(t.max()); continue
        t2 = np.where(outside, t, 0.0).astype(np.float64); s = t2.sum()
        if not s > 0:
            tot["kept_underflow"] += 1; tot["ent_after"] += ent(t); tot["top1_after"] += float(t.max()); continue
        tot["mass_removed"] += float(t[in_cluster].sum())
        t2 /= s
        assert np.isfinite(t2).all() and (t2[~mk] == 0).all() and abs(t2.sum() - 1) < 1e-5
        rec[i, F:F + P] = t2.astype("<f4"); tot["stripped"] += 1
        tot["ent_after"] += ent(t2); tot["top1_after"] += float(t2.max())
        if int(t2.argmax()) != a0: tot["flips"] += 1
    open(os.path.join(a.out, f), "wb").write(buf[:HDR] + rec.astype("<f4").tobytes())
    rw = os.path.join(a.inp, f + ".repwin")
    if os.path.exists(rw): open(os.path.join(a.out, f + ".repwin"), "wb").write(open(rw, "rb").read())
n = tot["records"]
man = {"tool": "corpus-strip-prior.py", "source": a.inp, "teacher": a.teacher, "tol": a.tol, "shards": len(shards), "records": n,
       "stripped": tot["stripped"], "keptNoSeparation": tot["kept_no_separation"], "keptUnderflow": tot["kept_underflow"],
       "meanMassRemovedOnStripped": tot["mass_removed"] / max(1, tot["stripped"]),
       "before": {"meanTargetEntropy": tot["ent_before"] / n, "meanTop1": tot["top1_before"] / n},
       "after": {"meanTargetEntropy": tot["ent_after"] / n, "meanTop1": tot["top1_after"] / n},
       "argmaxFlipFraction": tot["flips"] / n}
json.dump(man, open(os.path.join(a.out, "VARIANT.json"), "w"), indent=2)
if a.list: open(a.list, "w").write("\n".join(os.path.abspath(os.path.join(a.out, f)) for f in shards) + "\n")
print(json.dumps(man))
