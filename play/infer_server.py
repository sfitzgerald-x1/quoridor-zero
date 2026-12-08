#!/usr/bin/env python3
"""Serve a local PyTorch checkpoint on MPS, CUDA or CPU.

POST /infer accepts one or more little-endian float32 feature rows (810 each).
Each output row contains 209 policy logits followed by one value. Every response
identifies the checkpoint file in X-Checkpoint-SHA256 and its unfolded inference
tensors in X-Model-SHA256. GET /healthz reports the same digests as sha256 and
modelSha256 alongside the checkpoint version, device, timing and fold diagnostics.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import hashlib
from pathlib import Path
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from model import QuoridorZeroNet, state_dict_sha256  # noqa: E402

def jsonable(x: float):
    """Finite float, or None. JSON has no infinity or NaN literal."""
    return x if isinstance(x, (int, float)) and math.isfinite(x) else None


FEATURES = 810          # 10 planes * 9 * 9
POLICY = 209            # pawn 9x9 | wall H 8x8 | wall V 8x8


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def fold_bn(module: nn.Module) -> nn.Module:
    """Fold every Conv2d->BatchNorm2d pair into a single convolution.

    Pure inference-time algebra: a batchnorm in eval mode is an affine map with fixed
    statistics, so it can be absorbed into the preceding convolution's weights and
    bias. The tower has 31 of them.

    MEASURED AT THE SERVING SHAPE, this is much bigger than the ~9% originally recorded
    here -- that figure was for CPU. At batch 1 on MPS, which is what a search actually
    does (one leaf at a time), the forward goes 1.881 ms -> 0.789 ms, a 58% reduction,
    because 31 BatchNorms are 31 kernel launches per call and launch overhead dominates
    at batch 1. That is ~0.56 s off a 512-simulation move.

    This project already folds for the JS runtime (export_weights.folded_tensors); the
    serving path simply never did. Equivalence is CHECKED at startup rather than
    assumed -- silently serving a subtly different network would be far worse than
    being slow.
    """
    for mod in module.modules():
        names = [name for name, _ in mod.named_children()]
        for i in range(len(names) - 1):
            first, second = getattr(mod, names[i]), getattr(mod, names[i + 1])
            if isinstance(first, nn.Conv2d) and isinstance(second, nn.BatchNorm2d):
                setattr(mod, names[i], fuse_conv_bn_eval(first, second))
                setattr(mod, names[i + 1], nn.Identity())
    return module


class Engine:
    def __init__(self, checkpoint: str, channels: int, blocks: int, device: torch.device):
        self.device = device
        # Serialize device work across HTTP threads. Concurrent Metal encoders
        # can abort the process when they share a command buffer.
        self._lock = threading.Lock()
        self.net = QuoridorZeroNet(channels=channels, blocks=blocks).to(device).eval()
        with open(checkpoint, "rb") as handle:
            sha256 = hashlib.sha256()
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                sha256.update(chunk)
            self.sha256 = sha256.hexdigest()
            handle.seek(0)
            payload = torch.load(handle, map_location="cpu", weights_only=True)
        state = payload.get("model", payload) if isinstance(payload, dict) else payload
        self.net.load_state_dict(state)
        self.model_sha256 = state_dict_sha256(self.net.state_dict())

        # Prove the fold is a no-op on outputs before adopting it. A deviation beyond
        # float noise means the fold is wrong for this architecture, and the correct
        # response is to keep the slow-but-right graph.
        #
        # THE PROBE IS REAL FEATURE VECTORS, AND THE HEADS ARE SCORED SEPARATELY.
        #
        # Three versions of this gate have now been wrong, each in a different way, so the
        # history is worth keeping:
        #
        #  1. torch.zeros was BLIND. stem_conv has bias=False, so conv(0) == 0 for any
        #     weight: zeroing the entire input layer left the drift bit-identical.
        #  2. torch.randn plus ONE relative tolerance was ~50x LOOSER than the absolute
        #     gate it replaced, while being described as a tightening. Gaussian input
        #     saturates the tanh, and the scale came from the policy (|logit| ~ 530), so
        #     1e-4 relative meant ~0.05 absolute on a value confined to [-1, 1].
        #  3. A synthetic "feature-shaped" probe (bernoulli planes) STILL saturated it:
        #     three of four rows came back at float32-exact +/-1.0, so the whole value
        #     gate rode on one row and a 1-3% value-head error passed.
        #
        # The lesson is narrower than "synthetic is bad": bernoulli noise on ALL TEN
        # planes is off-distribution, and off-distribution input saturates tanh. Encoding
        # the planes the way the encoder does (PLANE_NAMES in model.py -- one-hot pawns,
        # binary walls at their real densities, graded distance/proximity planes, and
        # constant stock/side-to-move planes) does not saturate. Measured min|v| across the
        # three available checkpoints: 0.884, 0.153, 0.055, against 0.9996+ for randn. A 1%
        # value-head error then shows up at 9e-03..3e-02 versus a 1e-4 bound, where the
        # bernoulli probe let it pass entirely.
        #
        probe_rows = []
        candidate = os.environ.get("QZ_PROBE_SHARD")
        if candidate:
            with open(candidate, encoding="utf-8") as handle:
                for line in handle:
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    feats = record.get("features")
                    if isinstance(feats, list) and len(feats) == FEATURES:
                        probe_rows.append(feats)
                    if len(probe_rows) >= 8:
                        break
        if probe_rows:
            probe = torch.tensor(probe_rows, dtype=torch.float32).reshape(-1, 10, 9, 9)
            probe_source = f"{len(probe_rows)} recorded positions"
        else:
            # Fallback only. Structured per PLANE_NAMES rather than uniform noise: one-hot
            # pawns, binary walls, graded distances, constant side-to-move. Still
            # synthetic, so the saturation assertion below is what actually protects us.
            torch.manual_seed(20260813)
            probe = torch.zeros(4, 10, 9, 9)
            for i in range(4):
                probe[i, 0, i % 9, (i * 3) % 9] = 1.0          # mover pawn
                probe[i, 1, (i + 4) % 9, (i * 5) % 9] = 1.0    # opponent pawn
                probe[i, 2] = (torch.rand(9, 9) < 0.21).float()
                probe[i, 3] = (torch.rand(9, 9) < 0.13).float()
                probe[i, 4] = (8 - i) / 10.0                   # mover stock
                probe[i, 5] = (7 + i) / 10.0                   # opponent stock
                probe[i, 6] = torch.linspace(0, 1, 81).reshape(9, 9)
                probe[i, 7] = float(i % 2)                     # side to move
                probe[i, 8] = torch.rand(9, 9) * 0.5 + 0.2
                probe[i, 9] = torch.rand(9, 9) * 0.5 + 0.2
            probe_source = "structured planes per PLANE_NAMES (no 10-plane shard found)"
        probe = probe.to(device)
        with torch.no_grad():
            ref_p, ref_v = self.net(probe)
        # ORDER MATTERS: load the weights, THEN fold. Folding first replaces the
        # BatchNorms with Identity, so the state dict's BN keys have nowhere to land and
        # the convolutions keep the random statistics they absorbed -- which is exactly
        # the 1.1e+01 drift the gate caught on the first attempt.
        #
        # A fold that RAISES is a rejected fold, not a dead server. fuse_conv_bn_eval
        # throws on a channel-count mismatch, which a future head could introduce by
        # sitting next to an unrelated BatchNorm in registration order.
        drift = float("inf")
        policy_drift = value_drift = float("inf")
        folded = None
        try:
            folded = QuoridorZeroNet(channels=channels, blocks=blocks).to(device).eval()
            folded.load_state_dict(state)
            folded = fold_bn(folded)
            with torch.no_grad():
                got_p, got_v = folded(probe)
            policy_scale = max(float(ref_p.abs().max()), 1.0)
            policy_drift = float((ref_p - got_p).abs().max()) / policy_scale
            value_drift = float((ref_v - got_v).abs().max())
            drift = max(policy_drift, value_drift)
        except Exception as exc:                       # noqa: BLE001 - any failure = reject
            print(f"[play-infer] BN fold FAILED ({type(exc).__name__}: {exc}); "
                  f"serving the unfolded graph", flush=True)
        # A SATURATED PROBE MAKES THE VALUE GATE VACUOUS, so refuse to trust it.
        # tanh at |v| = 1.0 in float32 has zero gradient: an arbitrarily corrupted value
        # head produces an identical output there, so a probe whose every row saturates
        # cannot detect ANY value error. Not hypothetical: under the RANDN probe (version 2
        # of this gate) `value_conv *= 2.00` measured exactly 0.000e+00 on two of the three
        # checkpoints, with min|v| = 1.000000. Version 3's own bernoulli probe
        # was less extreme -- it caught *2.00 at ~2e-03 -- and its actual failure was
        # letting *1.01 through at 3e-05..8e-05 under a 1e-4 bound. An earlier version of
        # this comment credited the exactly-zero result to the bernoulli probe, which is
        # the wrong probe.
        self.probe_min_abs_value = float(ref_v.abs().min())
        probe_usable = self.probe_min_abs_value < 0.99
        if not probe_usable:
            print(f"[play-infer] BN fold REJECTED: every probe row saturates the value "
                  f"head (min |v| = {self.probe_min_abs_value:.6f}), so the value gate "
                  f"cannot detect a corrupted head; serving the unfolded graph "
                  f"(probe: {probe_source})", flush=True)
        self.fold_drift = drift
        self.folded = (probe_usable and policy_drift < 1e-4
                       and value_drift < 1e-4 and folded is not None)
        self.fold_policy_drift = policy_drift
        self.fold_value_drift = value_drift
        if self.folded:
            self.net = folded
        elif probe_usable and drift != float("inf"):
            # `probe_usable` guards this: on the saturation path neither drift exceeds the
            # bound (value drift is typically 0.0, that being the whole problem), so this
            # line used to print a second, false reason directly under the true one.
            print(f"[play-infer] BN fold REJECTED: policy drift {policy_drift:.2e} "
                  f"(relative) / value drift {value_drift:.2e} (absolute) exceeds 1e-4; "
                  f"serving the unfolded graph", flush=True)

        # channels_last applies to CPU serving ONLY, which means it is INERT on this
        # machine (pick_device returns mps) and on CUDA. It is
        # kept for CPU deployments and must not be quoted as a win here: the per-call
        # figures once attributed to it were measured with other jobs sharing the server,
        # and toggling a flag that never activates cannot have caused them.
        self.channels_last = device.type == "cpu" and os.environ.get("QZ_CHANNELS_LAST", "1") == "1"
        if self.channels_last:
            self.net = self.net.to(memory_format=torch.channels_last)
        self.version = Path(checkpoint).resolve().parent.name
        self.calls = 0
        self.positions = 0
        self.seconds = 0.0
        # Warm the graph so the first move a player makes is not the slow one.
        with torch.no_grad():
            self.net(torch.zeros(1, 10, 9, 9, device=device))
        self._sync()

    def _sync(self):
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()

    def infer(self, raw: bytes) -> bytes:
        n, rem = divmod(len(raw), 4 * FEATURES)
        if rem or n == 0:
            raise ValueError(f"body is {len(raw)} bytes, not a multiple of {FEATURES} float32")
        t0 = time.perf_counter()
        x = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(n, 10, 9, 9)
        if self.channels_last:
            x = x.to(memory_format=torch.channels_last)
        with self._lock:
            with torch.no_grad():
                logits, value = self.net(x.to(self.device))
            out = torch.cat((logits.reshape(n, POLICY), value.reshape(n, 1)), dim=1)
            data = out.to("cpu", dtype=torch.float32).contiguous().numpy().tobytes()
            self._sync()
        self.calls += 1
        self.positions += n
        self.seconds += time.perf_counter() - t0
        return data


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"      # keep-alive: 512 calls a move, so no reconnects
    # TCP_NODELAY. Without it a move at 512 simulations took 25.6 s on Linux while
    # the forward itself was 8.8 ms -- ~40 ms of dead time per simulation, which is
    # exactly the delayed-ACK timeout. The response leaves as two writes (headers,
    # then body) and Nagle holds the second until the first is acknowledged. macOS
    # did not exhibit it, which is why this only showed up once it was deployed.
    disable_nagle_algorithm = True
    engine: Engine = None              # set on the class before serve_forever

    def log_message(self, *args):      # quiet: one line per simulation is noise
        pass

    def send_response(self, code, message=None):
        super().send_response(code, message)
        self.send_header("X-Checkpoint-SHA256", self.engine.sha256)
        self.send_header("X-Model-SHA256", self.engine.model_sha256)

    def _send(self, code, body, ctype):
        # Headers and body in ONE write: send_header buffers, end_headers flushes,
        # and the body would otherwise be a second packet.
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self._headers_buffer.append(b"\r\n")
        self.wfile.write(b"".join(self._headers_buffer) + body)
        self._headers_buffer = []

    def do_GET(self):
        if self.path == "/healthz":
            e = self.engine
            avg = (e.seconds / e.calls * 1000.0) if e.calls else 0.0
            # The fold state is REPORTED, not just printed once at boot. An operator
            # inspecting a running server could not previously tell whether it was
            # serving the folded or the unfolded graph, nor which head was near its
            # bound -- the startup line showed max(policy_relative, value_absolute),
            # a max over two different units, and nothing exposed the split.
            body = json.dumps({"ok": True, "version": e.version, "sha256": e.sha256,
                               "modelSha256": e.model_sha256,
                               "device": str(e.device), "calls": e.calls,
                               "positions": e.positions,
                               "msPerCall": round(avg, 2),
                               "bnFolded": bool(e.folded),
                               # None, NOT inf. A rejected fold leaves these at infinity,
                               # and json.dumps writes a bare `Infinity` -- which Python
                               # accepts and JavaScript's JSON.parse REJECTS. The play
                               # server parses this body, so an unparseable one made it
                               # report "network unreachable" for a perfectly healthy
                               # network, only ever on the failure path.
                               "foldPolicyDriftRelative": jsonable(e.fold_policy_drift),
                               "foldValueDriftAbsolute": jsonable(e.fold_value_drift),
                               "probeMinAbsValue": jsonable(e.probe_min_abs_value),
                               "channelsLast": bool(e.channels_last)},
                              allow_nan=False).encode()
            return self._send(200, body, "application/json")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/infer":
            return self._send(404, b"not found", "text/plain")
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > 4096 * FEATURES * 4:
                raise ValueError("invalid inference batch size")
            raw = self.rfile.read(length)
            return self._send(200, self.engine.infer(raw), "application/octet-stream")
        except Exception as exc:                        # noqa: BLE001
            return self._send(400, json.dumps({"error": str(exc)}).encode(),
                              "application/json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "weights/quoridor-zero-v1/model.pt"))
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=15)
    ap.add_argument("--device", default="auto")
    # Thread count matters more than it looks on CPU. Measured at batch 1 with the
    # 15x128 tower on CPU: 14.3 ms at 1 thread, 8.3 ms at 4, 13.6 ms at
    # 16 -- past a handful of threads the per-op sync cost exceeds the work, because a
    # 9x9 board is a tiny tensor. Defaulting to all cores would be the slow choice.
    ap.add_argument("--threads", type=int, default=4,
                    help="torch CPU threads; 0 leaves the default (only used on CPU)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8099)
    args = ap.parse_args()

    device = pick_device(args.device)
    if args.threads and device.type == "cpu":
        torch.set_num_threads(args.threads)
    engine = Engine(args.checkpoint, args.channels, args.blocks, device)
    Handler.engine = engine
    print(f"[play-infer] {args.checkpoint} on {device} "
          f"({args.channels}ch/{args.blocks} blocks, threads={torch.get_num_threads()}, "
          f"bn_folded={engine.folded} drift={engine.fold_drift:.1e} "
          f"channels_last={engine.channels_last})", flush=True)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[play-infer] listening on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
