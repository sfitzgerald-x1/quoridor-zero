"""Measure shard load time for a realistic replay window, binary vs JSONL.

The production number this replaces: `PHASE parse 73.4s for 481,521 records`,
42% of a 175s training phase. That was measured on a cluster GPU node; the
binary number below is measured here, so the run also parses a JSONL subsample
on this same machine to give a like-for-like ratio.

Run: .venv/bin/python bench_shard_load.py [--records 481521] [--shards 60]
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

import train
from model import FEATURE_LEN, POLICY_SIZE


def make_block(n: int, seed: int):
    """Well-formed records with the real shapes. Content is noise -- this
    measures serialisation, and the byte count is what drives that."""
    rng = np.random.default_rng(seed)
    # Indicator planes, not uniform noise. Irrelevant to the binary format (a
    # float32 is 4 bytes either way) but decisive for the JSONL comparison:
    # "0.0" is 3 characters where "0.8414709568023682" is 18, and the real
    # window is 2.62 GB of text for 2.04 GB of float32. Uniform noise would make
    # JSONL look ~3.5x worse than it is.
    features = (rng.random((n, FEATURE_LEN)) < 0.15).astype(np.float32)
    mask = (rng.random((n, POLICY_SIZE)) < 0.25).astype(np.float32)
    mask[mask.sum(axis=1) == 0, 0] = 1.0
    weights = rng.random((n, POLICY_SIZE)).astype(np.float32) * mask
    policy = (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32)
    # Renormalise in float32 so each row sums to 1 in the precision checked.
    policy[np.arange(n), policy.argmax(axis=1)] += (1.0 - policy.sum(axis=1)).astype(np.float32)
    z = rng.integers(-1, 2, size=n).astype(np.float32)
    return features, policy, mask, z


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=int, default=481_521, help="window size (production iteration)")
    ap.add_argument("--shards", type=int, default=60)
    ap.add_argument("--jsonl-sample", type=int, default=20_000,
                    help="records of JSONL to time and extrapolate from")
    ap.add_argument("--dir", type=Path, default=None, help="scratch dir (default: a temp dir)")
    args = ap.parse_args()

    scratch = args.dir or Path(tempfile.mkdtemp(prefix="qz-bench-"))
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        per = args.records // args.shards
        counts = [per] * args.shards
        counts[-1] += args.records - sum(counts)

        paths, total_bytes = [], 0
        t0 = time.time()
        for i, n in enumerate(counts):
            block = make_block(n, seed=i)
            path = scratch / f"shard-{i:04d}.bin"
            total_bytes += train.write_bin_shard(path, *block)
            paths.append(path)
        print(f"wrote {args.records:,} records into {args.shards} binary shards "
              f"({total_bytes / 1e9:.2f} GB) in {time.time()-t0:.1f}s")

        for label, validate in (("validated", True), ("--no-validate", False)):
            t = time.time()
            data = train.load_shards(paths, validate=validate)
            elapsed = time.time() - t
            assert len(data) == args.records
            print(f"LOAD bin {label:>13}: {elapsed:6.2f}s  "
                  f"({total_bytes / 1e9 / elapsed:.2f} GB/s)")
            del data

        # JSONL on a subsample, same machine, for a like-for-like ratio.
        n = min(args.jsonl_sample, args.records)
        f, p, m, z = make_block(n, seed=999)
        jpath = scratch / "sample.jsonl"
        with jpath.open("w", encoding="utf-8") as handle:
            for i in range(n):
                handle.write(json.dumps({
                    "features": f[i].tolist(), "policyTarget": p[i].tolist(),
                    "legalMask": m[i].tolist(), "z": float(z[i])}) + "\n")
        jbytes = jpath.stat().st_size
        t = time.time()
        train.load_jsonl(jpath)
        jelapsed = time.time() - t
        scaled = jelapsed * args.records / n
        print(f"LOAD jsonl {n:,} records: {jelapsed:6.2f}s "
              f"({jbytes / 1e9:.2f} GB) -> {scaled:.1f}s extrapolated to {args.records:,}")
        print(f"JSONL bytes for the full window would be ~{jbytes / n * args.records / 1e9:.2f} GB")
    finally:
        if args.dir is None:
            shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
