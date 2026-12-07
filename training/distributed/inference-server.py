"""GPU inference server for Quoridor Zero self-play.

Why this exists
---------------
Self-play is 98.5% inference-bound: measured at the production shape, one
simulation is 11.2 us of Rust PUCT tree work against 1.19 ms of ONNX on a
cluster core. An iteration is 1216 games x ~48 plies x 128 sims = 7,471,104
evaluations, so the tree costs 84 core-seconds and the network costs hours.
The new trunk (15 blocks x 128 channels, ~718 MFLOPs/position) makes the CPU
path hopeless. Move the network to one GPU; leave the tree on CPUs.

The whole design turns on ONE property: DYNAMIC BATCHING ACROSS WORKERS.

At batch 64 a datacenter GPU took 6–16 times longer per position than at
batch 1024. Workers submit the pending leaves of their concurrent games.
The server combines these requests until it reaches the batch limit or its
short collection window expires, then returns each worker's rows.

Protocol (deliberately dumb and binary -- no JSON on the hot path)
------------------------------------------------------------------
    POST /infer
        body:     N * 810 float32, little-endian, C-order (N, 10, 9, 9)
        response: N * 209 float32 policy logits (RAW, UNMASKED)
               || N * 1   float32 values (already through tanh)
        headers:  X-Model-Version: <id of the weights that served this>

    Logits are returned unmasked because the worker already owns the masked
    softmax (`maskedSoftmaxInto` in batched-selfplay.mjs), and that masking is
    bit-exact against the Rust/JS parity suite. Moving it server-side would
    fork the float path for no gain.

    GET  /healthz   -> 200 {"ok":true,...} only once a model is resident
    GET  /metrics   -> JSON counters (see MetricsAccumulator)
    POST /reload    -> load the pointer's current weights, return the version

Model reload between iterations
-------------------------------
Each iteration exports new weights and the next self-play job must not race
them. Restarting the worker is exactly the race we are avoiding, so the server
never restarts: it reloads in place.

  * QZ_MODEL_POINTER names a small JSON file the exporter writes ATOMICALLY
    (write .tmp, rename). It carries {"version": ..., "path": ..., "channels":
    ..., "blocks": ...}. Rename is atomic within a filesystem, so a poller never reads half
    a pointer.
  * A background task polls the pointer's mtime+contents every
    QZ_RELOAD_POLL_S. On change it builds the new module on the GPU in a
    worker thread -- the serving loop keeps running on the OLD weights the
    entire time -- then swaps a single Python reference between batches.
    Publication is one attribute store, so no request ever sees a torn model.
  * In-flight batches finish on the weights they started with, and every
    response carries X-Model-Version, so a worker can always prove which
    generation evaluated its positions.

  The orchestrator's race-free sequence is therefore:
        export weights -> write pointer atomically
     -> POST /reload   (returns the now-live version, synchronous)
     -> launch self-play with QZ_REQUIRE_MODEL_VERSION=<version>

  Workers send that as X-Require-Model-Version. If the server is serving
  anything else it fails the request with 409 rather than quietly evaluating
  the previous iteration's network. Stale-but-plausible data is the single
  most expensive failure mode in this pipeline: it trains.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import json
import os
import struct
import sys
import threading
import time
import traceback
from pathlib import Path

# Named so the tests can point them at fabricated files. cpu_quota() runs at import on
# every server start, and its failure mode is not "wrong number" but "the module raises
# and the server never comes up", so every malformed shape wants a case, not an argument
# about which ones the kernel can actually write.
CGROUP_V2_MAX = Path("/sys/fs/cgroup/cpu.max")
CGROUP_V1_QUOTA = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
CGROUP_V1_PERIOD = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")


def cpu_quota() -> float | None:
    """This container's CPU quota in cores, or None if unlimited/unreadable.

    cgroup v2 first ("max 100000" means unlimited), then v1.

    Every arithmetic path here is guarded against a zero period. ZeroDivisionError is an
    ArithmeticError, NOT a ValueError, so it would escape the except below, propagate out
    of the module body and take the server down at import -- on a GPU deployment, that is
    the arm's only GPU sitting idle behind a CrashLoopBackOff. The kernel does not write
    period 0; this costs one comparison and removes the question.
    """
    try:
        raw = CGROUP_V2_MAX.read_text().split()
        if raw[0] != "max":
            period = int(raw[1])
            if period > 0:
                return int(raw[0]) / period
    except (OSError, ValueError, IndexError):
        pass
    try:
        q = int(CGROUP_V1_QUOTA.read_text())
        pr = int(CGROUP_V1_PERIOD.read_text())
        if q > 0 and pr > 0:
            return q / pr
    except (OSError, ValueError):
        pass
    return None


def clamp_threads_to_quota() -> None:
    """Size the intra-op thread pool from the CPU QUOTA, not the visible core count.

    Measured forward latency with and without a thread limit (2026-08-22):

        batch     unconstrained     matched to available CPU
            1            6.3 ms                        9.0 ms
            2          291.7 ms                       13.4 ms
           24          304.6 ms                       25.6 ms
           96          322.1 ms                       72.9 ms

    At batch 2, oversubscription cost 21.7x. Runnable threads used the CPU
    allowance early in each scheduling period, then waited for it to renew.
    With sufficient CPU, batch 6 took 15–18 ms under either setting.
    Setting torch.set_num_threads() after import did not prevent the stall.
    Set the environment before OpenMP initializes.

    An explicit OMP_NUM_THREADS is always respected -- an operator who has tuned it knows
    something this heuristic does not.
    """
    if os.environ.get("OMP_NUM_THREADS"):
        return
    quota = cpu_quota()
    if quota is None:
        return
    visible = os.cpu_count() or 1
    # FLOOR, not ceil: a fractional quota (500m, 1500m) is throttled at the fraction, and
    # rounding up re-creates in miniature the over-subscription this exists to prevent.
    # max(1, ...) because zero threads is not a thing you can ask OpenMP for.
    threads = max(1, int(quota))
    if threads >= visible:
        return
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    print(f"[threads] CPU quota {quota:g} cores against {visible} visible; "
          f"OMP_NUM_THREADS={threads} (unset would cost ~20x on batched forwards)",
          flush=True)


clamp_threads_to_quota()

import torch

# ---------------------------------------------------------------------------
# Shape contract. Kept here rather than imported from model.py because the
# server must serve the NEW 10-plane trunk while model.py still describes the
# 8-plane one; the pointer file carries the trunk size, the planes are fixed by
# the protocol, and a mismatch is caught at load time instead of silently
# reinterpreting bytes.
# ---------------------------------------------------------------------------
INPUT_PLANES = int(os.environ.get("QZ_INPUT_PLANES", "10"))
BOARD_ROWS = 9
BOARD_COLS = 9
FEATURE_LEN = INPUT_PLANES * BOARD_ROWS * BOARD_COLS      # 810
# Wall anchors form an 8x8 grid inside the 9x9 board; the policy head's two
# wall planes are read as that top-left crop.
WALL_ROWS = BOARD_ROWS - 1
WALL_COLS = BOARD_COLS - 1
POLICY_SIZE = 209
REQUEST_STRIDE = FEATURE_LEN * 4                          # bytes per position
RESPONSE_STRIDE = (POLICY_SIZE + 1) * 4


# ---------------------------------------------------------------------------
# Network.
#
# Imported from the training model.py on the shared volume, NOT redefined here.
# A serving copy that must stay "parameter-for-parameter identical" to model.py
# is a standing drift hazard: this session already lost an export to exactly
# that failure, where export-onnx.py kept its own 6x64 defaults and could not
# load a 15x128 checkpoint. A state_dict mismatch here would take the whole
# self-play fleet down mid-run, or -- worse, if the shapes happened to line up
# -- serve a different network than the one being trained.
#
# model.py lives in the training directory above this server. If the import fails we want a loud crash at boot, not a silent
# divergence.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import QuoridorZeroNet as _TrainingNet  # noqa: E402
# Training runs IN THIS PROCESS, on the GPU this server already holds. See
# Server.handle_train for why. `train` only parses argv inside main(), so the
# import is free of side effects.
import train as _trainer  # noqa: E402


class ModelHandle:
    """One loaded generation of weights, plus the metadata a worker can check.

    `version` is the contract with the orchestrator: a self-play job is launched
    with QZ_REQUIRE_MODEL_VERSION and the server 409s a mismatch rather than
    quietly evaluating the previous generation's weights, which would poison an
    iteration's training data in a way nothing downstream would notice.
    """

    __slots__ = ("module", "version", "channels", "blocks", "source", "loaded_at")

    def __init__(self, module, version, channels, blocks, source):
        self.module = module
        self.version = version
        self.channels = channels
        self.blocks = blocks
        self.source = source
        self.loaded_at = time.time()


def build_module(state_dict, channels, blocks, device, dtype):
    # THE OPTIONAL ARCHITECTURE IS READ FROM THE STATE DICT, not passed in. This is the
    # ONE place every serving copy is built -- from a pointer, from a checkpoint on
    # disk, or from a just-trained net in this process -- and it was blind to the
    # pooling blocks and the categorical head.
    #
    # Blind, it raises `Unexpected key(s)` on the strict load below. On the publish path
    # that happens AFTER model.pt has been committed and weights.bin written, so an arm
    # would leave both artifacts on disk with nothing published and the /train reply an
    # error: a run that produced a checkpoint nothing can serve. On the serving path it
    # is the wp-aux crash-loop this function's own docstring describes.
    #
    # Derived rather than passed because the callers do not all know: line 304 builds
    # from a pointer written by some other process, and a signature that has to be kept
    # in step across three call sites is one that eventually is not.
    arch = _trainer.architecture_from_state(state_dict) if state_dict is not None else {}
    net = _TrainingNet(channels=channels, blocks=blocks, **arch)
    if state_dict is not None:
        # Auxiliary-head parameters are dropped HERE, at the one place every serving copy
        # is built -- from a pointer, from a checkpoint on disk, or from a just-trained
        # net in this process.
        #
        # An aux-trained checkpoint legitimately CONTAINS aux_* parameters: the arm needs
        # them to resume. But `forward` -- which is all /infer ever calls -- never reads
        # them, and a serving net is constructed without the heads, so handing it the full
        # dict is an "Unexpected key(s)" refusal. Measured 2026-08-30: pointing an eval
        # server at wp-aux iter-015 crash-looped it, which surfaced only as "never served
        # wp-aux-iter-015" after a 400-second wait -- so an aux checkpoint could not be
        # evaluated, round-robined, or promoted by ANY caller.
        #
        # Strict on everything else: a missing NON-aux parameter is still fatal, because
        # that is the architecture moving under us rather than a head we chose to ignore.
        net.load_state_dict({k: v for k, v in state_dict.items()
                             if not k.startswith("aux_")})
    net.eval().to(device=device, dtype=torch.float32)
    # channels_last is worth ~10-25% on conv trunks with tensor cores; the
    # board is tiny (9x9) so the layout conversion cost is negligible.
    net = net.to(memory_format=torch.channels_last)
    if dtype in (torch.float16, torch.bfloat16):
        net = net.to(dtype=dtype)
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def load_pointer(pointer_path: Path):
    """Read the atomically-written pointer file. Returns dict or None."""
    try:
        raw = pointer_path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # A torn read should be impossible (the exporter renames), but if the
        # exporter ever regresses to a plain write we must not crash the server.
        return None


def load_from_pointer(pointer, device, dtype, default_channels, default_blocks):
    """Materialise a ModelHandle from a pointer dict."""
    channels = int(pointer.get("channels", default_channels))
    blocks = int(pointer.get("blocks", default_blocks))
    version = str(pointer.get("version") or pointer.get("path") or "unknown")
    path = pointer.get("path")
    # A pointer that names a generation but no loadable checkpoint must NOT
    # quietly fall through to random weights. Self-play would run to completion,
    # every shard would look healthy, and the whole iteration's training data
    # would be generated by an untrained network. Synthetic weights are only
    # legitimate when there is no pointer at all (first boot, before iteration 0
    # has trained anything).
    if pointer and not path:
        raise ValueError(
            f"model pointer {pointer!r} has no 'path'; refusing to serve "
            "synthetic weights for a named generation"
        )
    state = None
    if path:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        state = payload.get("model", payload) if isinstance(payload, dict) else payload
        # A checkpoint's own metadata beats the pointer's if both are present:
        # the .pt is the artifact that actually has to load.
        if isinstance(payload, dict):
            channels = int(payload.get("channels", channels))
            blocks = int(payload.get("blocks", blocks))
    module = build_module(state, channels, blocks, device, dtype)
    return ModelHandle(module, version, channels, blocks, source=path or "synthetic")


# ---------------------------------------------------------------------------
# Metrics. The brief is explicit: if batching silently degrades to 1 we need to
# SEE it, not infer it. So mean batch size, queue wait and GPU ms are first
# class, and the histogram makes a bimodal collapse (half the batches at 1024,
# half at 4) visible in a way a mean would hide.
# ---------------------------------------------------------------------------
class MetricsAccumulator:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = 0
        self.positions = 0
        self.batches = 0
        self.batch_positions = 0
        self.gpu_ns = 0
        self.queue_wait_ns = 0
        self.queue_wait_samples = 0
        self.errors = 0
        self.rejected_version = 0
        self.reloads = 0
        self.started = time.time()
        self.latency_ns = []
        self.batch_hist = {}
        self.max_batch_seen = 0
        self.last_batch = 0

    def observe_batch(self, size, gpu_ns, queue_wait_ns_total, n_reqs):
        with self.lock:
            self.batches += 1
            self.batch_positions += size
            self.gpu_ns += gpu_ns
            self.queue_wait_ns += queue_wait_ns_total
            self.queue_wait_samples += n_reqs
            self.max_batch_seen = max(self.max_batch_seen, size)
            self.last_batch = size
            bucket = 1 << max(0, (size - 1).bit_length())
            self.batch_hist[bucket] = self.batch_hist.get(bucket, 0) + 1

    def observe_request(self, positions, latency_ns):
        with self.lock:
            self.requests += 1
            self.positions += positions
            # Reservoir-free: keep a bounded tail; we only need percentiles.
            if len(self.latency_ns) >= 20000:
                self.latency_ns.pop(0)
            self.latency_ns.append(latency_ns)

    def snapshot(self, model: ModelHandle | None, inflight: int, queued: int):
        with self.lock:
            uptime = max(1e-9, time.time() - self.started)
            lat = sorted(self.latency_ns)

            def pct(q):
                if not lat:
                    return 0.0
                return lat[min(len(lat) - 1, int(q * len(lat)))] / 1e6

            return {
                "uptime_s": round(uptime, 1),
                "requests": self.requests,
                "positions": self.positions,
                "batches": self.batches,
                # THE number to watch. If this trends toward 1, batching died.
                "mean_batch_size": round(self.batch_positions / self.batches, 1) if self.batches else 0.0,
                "max_batch_size": self.max_batch_seen,
                "last_batch_size": self.last_batch,
                "batch_size_histogram_pow2": dict(sorted(self.batch_hist.items())),
                "gpu_ms_total": round(self.gpu_ns / 1e6, 1),
                "gpu_ms_per_batch": round(self.gpu_ns / 1e6 / self.batches, 3) if self.batches else 0.0,
                "gpu_us_per_position": round(self.gpu_ns / 1e3 / self.batch_positions, 2) if self.batch_positions else 0.0,
                "gpu_utilisation_frac": round(self.gpu_ns / 1e9 / uptime, 3),
                "queue_wait_ms_mean": round(self.queue_wait_ns / 1e6 / self.queue_wait_samples, 3) if self.queue_wait_samples else 0.0,
                "latency_ms_p50": round(pct(0.50), 2),
                "latency_ms_p90": round(pct(0.90), 2),
                "latency_ms_p99": round(pct(0.99), 2),
                "positions_per_second": round(self.positions / uptime, 1),
                "inflight_requests": inflight,
                "queued_positions": queued,
                "errors": self.errors,
                "rejected_model_version": self.rejected_version,
                "reloads": self.reloads,
                "model_version": model.version if model else None,
                "model_channels": model.channels if model else None,
                "model_blocks": model.blocks if model else None,
                "model_loaded_at": model.loaded_at if model else None,
            }


# ---------------------------------------------------------------------------
# The batching engine.
# ---------------------------------------------------------------------------
class BatchEngine:
    """Coalesces concurrent requests into GPU-sized batches.

    The accumulation window is the entire trick. `max_wait_ms` is small (default
    2 ms) relative to a worker's per-request round trip, so a request never
    waits long. Under sustained load pending requests fill a batch before
    the deadline. The timeout limits latency when arrivals are sparse.
    """

    def __init__(self, device, dtype, max_batch, max_wait_ms, metrics):
        self.device = device
        self.dtype = dtype
        self.max_batch = max_batch
        self.max_wait = max_wait_ms / 1000.0
        self.metrics = metrics
        self.model: ModelHandle | None = None
        self.queue: asyncio.Queue = asyncio.Queue()
        self.queued_positions = 0
        self.inflight = 0
        self._stream = torch.cuda.Stream() if device.type == "cuda" else None
        # A pinned staging buffer at the max batch. Pinned memory makes the
        # H2D copy async and DMA-able; re-cutting it per batch avoids a fresh
        # allocation on every forward.
        self._staging = torch.empty(
            (max_batch, INPUT_PLANES, BOARD_ROWS, BOARD_COLS),
            dtype=torch.float32, pin_memory=(device.type == "cuda"),
        )

    def set_model(self, handle: ModelHandle):
        self.model = handle

    async def submit(self, features_bytes: bytes, n: int, require_version: str | None):
        """Enqueue one request; resolve when its slice of a batch comes back."""
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        item = {
            "buf": features_bytes,
            "n": n,
            "future": future,
            "enqueued": time.perf_counter_ns(),
            "require": require_version,
        }
        self.queued_positions += n
        self.inflight += 1
        await self.queue.put(item)
        try:
            return await future
        finally:
            self.inflight -= 1

    async def run_forever(self):
        """The batching loop: gather -> forward -> scatter, forever."""
        loop = asyncio.get_running_loop()
        while True:
            first = await self.queue.get()
            batch = [first]
            total = first["n"]
            deadline = time.perf_counter() + self.max_wait

            # Accumulation window. Drain whatever is already queued without
            # yielding (get_nowait), then wait out the remainder of the window
            # for stragglers. Stop the instant one more request could not fit.
            while total < self.max_batch:
                try:
                    item = self.queue.get_nowait()
                except asyncio.QueueEmpty:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    try:
                        item = await asyncio.wait_for(self.queue.get(), timeout=remaining)
                    except asyncio.TimeoutError:
                        break
                if total + item["n"] > self.max_batch:
                    # Would overflow: serve it in the next batch rather than
                    # splitting a single worker's request across two forwards.
                    self._requeue(item)
                    break
                batch.append(item)
                total += item["n"]

            self.queued_positions -= total
            # Measured: server-side pipelining made this WORSE, not better.
            # Dispatching batch N+1 while N is on the GPU raised p50 latency
            # 8.44ms -> 32.62ms and dropped throughput 5822 -> 4199 pos/s.
            #
            # The reason is that the clients are latency-bound. Each worker holds
            # exactly one outstanding request and blocks on it, so
            #   throughput = in-flight requests / latency
            # and in-flight is pinned to the worker count. Pipelining cannot add
            # in-flight requests; it only adds queueing delay, which divides
            # throughput. Awaiting here keeps latency minimal, which is the term
            # that actually matters. Raise concurrency on the CLIENT side (more
            # independent batches per worker) if the GPU needs more work.
            await self._run_batch(batch, total, loop)

    def _requeue(self, item):
        self.queue.put_nowait(item)

    async def _run_batch(self, batch, total, loop):
        model = self.model
        if model is None:
            for item in batch:
                if not item["future"].done():
                    item["future"].set_exception(RuntimeError("no model loaded"))
            return

        # Version gate BEFORE the forward: a worker that demanded a specific
        # generation must never receive another one. Reject those, keep the rest.
        kept = []
        for item in batch:
            req = item["require"]
            if req and req != model.version:
                self.metrics.rejected_version += 1
                if not item["future"].done():
                    item["future"].set_exception(
                        ModelVersionMismatch(req, model.version))
            else:
                kept.append(item)
        if not kept:
            return
        total = sum(item["n"] for item in kept)

        now = time.perf_counter_ns()
        queue_wait_total = sum(now - item["enqueued"] for item in kept)

        try:
            policy, value, gpu_ns = await loop.run_in_executor(
                FORWARD_POOL, self._forward, kept, total, model)
        except Exception as exc:                                # noqa: BLE001
            self.metrics.errors += 1
            traceback.print_exc()
            for item in kept:
                if not item["future"].done():
                    item["future"].set_exception(exc)
            return

        self.metrics.observe_batch(total, gpu_ns, queue_wait_total, len(kept))

        # Scatter: hand each request exactly its own rows back, plus the
        # version that produced them.
        #
        # `policy` and `value` are BYTES, so every index here is scaled by 4.
        # Slicing them with float indices silently returns a quarter of the
        # payload -- which the client rejects as a short response, but only
        # because the client checks the length. It is worth keeping both the
        # scaling and that check.
        offset = 0
        for item in kept:
            n = item["n"]
            head = policy[offset * POLICY_SIZE * 4:(offset + n) * POLICY_SIZE * 4]
            vals = value[offset * 4:(offset + n) * 4]
            offset += n
            if not item["future"].done():
                item["future"].set_result((head, vals, model.version))

    # Shape buckets. Small ones stay fine-grained so a lightly-loaded server
    # does not pay for 1024 rows to serve 8; above 256 the GPU is in its
    # efficient regime and the padding is a rounding error.
    BUCKETS = (8, 32, 64, 128, 256, 384, 512, 768, 1024)

    def _bucket(self, total):
        for size in self.BUCKETS:
            if total <= size <= self.max_batch:
                return size
        return min(self.max_batch, max(total, self.BUCKETS[0]))

    def _forward(self, batch, total, model: ModelHandle):
        """Runs on a dedicated thread so the event loop keeps accepting sockets."""
        staging = self._staging[:total]
        flat = staging.view(-1)
        offset = 0
        for item in batch:
            count = item["n"] * FEATURE_LEN
            # frombuffer avoids a copy on the way into the staging tensor; the
            # staging tensor itself is the one copy we do need (pinned, so the
            # H2D transfer can DMA).
            src = torch.frombuffer(item["buf"], dtype=torch.float32,
                                   count=count)
            flat[offset:offset + count] = src
            offset += count

        # Pad up to a fixed bucket. cudnn.benchmark autotunes per input SHAPE,
        # and a dynamically-batched server produces a different `total` almost
        # every forward -- so without bucketing, nearly every batch pays a
        # fresh autotune (measured: 60 ms for a batch of 1024, ~7x the steady
        # state). Rounding to a handful of sizes means the tuner runs a handful
        # of times and every subsequent forward hits the cache. The padded rows
        # are garbage from the previous batch; they are computed and discarded,
        # which costs at most one bucket-width of waste and never corrupts a
        # real row because the scatter only reads `total` rows back.
        padded = self._bucket(total)
        run_in = self._staging[:padded]

        started = time.perf_counter_ns()
        with torch.inference_mode():
            x = run_in.to(self.device, non_blocking=True)
            x = x.to(memory_format=torch.channels_last)
            if self.dtype in (torch.float16, torch.bfloat16):
                x = x.to(self.dtype)
            policy, value = model.module(x)
            policy = policy[:total].float().contiguous()
            value = value[:total].float().contiguous().view(-1)
            # Serialise on the host only once, after both outputs are ready:
            # one sync point per batch instead of two.
            policy_cpu = policy.cpu()
            value_cpu = value.cpu()
        gpu_ns = time.perf_counter_ns() - started
        return policy_cpu.numpy().tobytes(), value_cpu.numpy().tobytes(), gpu_ns


class ModelVersionMismatch(Exception):
    def __init__(self, wanted, have):
        super().__init__(f"model version mismatch: worker requires {wanted!r}, server has {have!r}")
        self.wanted = wanted
        self.have = have


FORWARD_POOL = None   # set in main(): a single-thread executor (one GPU stream)
# Separate from FORWARD_POOL on purpose: a training run holds its thread for
# minutes, and parking it in the forward pool would stall the inference path
# for that whole time. They never actually contend -- the loop is sequential --
# but sharing one worker would make a future overlap a deadlock rather than a
# slowdown.
TRAIN_POOL = None     # set in main(): a single-thread executor for /train


# ---------------------------------------------------------------------------
# HTTP/1.1 on raw asyncio.
#
# No framework on purpose. The hot path is a fixed-length binary POST and a
# fixed-length binary response; a stdlib-only protocol removes any question of
# what is installed in the training image, and removes a per-request object
# graph from the path that runs ~7.5M positions per iteration.
# ---------------------------------------------------------------------------
class HttpProtocol(asyncio.Protocol):
    def __init__(self, server):
        self.server = server
        self.transport = None
        self.buf = bytearray()

    def connection_made(self, transport):
        # Nagle would batch our small responses into 40ms delays. Off.
        try:
            transport.get_extra_info("socket").setsockopt(
                __import__("socket").IPPROTO_TCP, __import__("socket").TCP_NODELAY, 1)
        except Exception:                                        # noqa: BLE001
            pass
        self.transport = transport

    def data_received(self, data):
        self.buf.extend(data)
        self._drain()

    def _drain(self):
        while True:
            end = self.buf.find(b"\r\n\r\n")
            if end < 0:
                return
            header_blob = bytes(self.buf[:end])
            lines = header_blob.split(b"\r\n")
            try:
                method, target, _ = lines[0].split(b" ", 2)
            except ValueError:
                self._close()
                return
            headers = {}
            for line in lines[1:]:
                if b":" in line:
                    k, v = line.split(b":", 1)
                    headers[k.strip().lower()] = v.strip()
            length = int(headers.get(b"content-length", b"0"))
            if len(self.buf) < end + 4 + length:
                return                      # body still arriving
            body = bytes(self.buf[end + 4:end + 4 + length])
            del self.buf[:end + 4 + length]
            asyncio.get_running_loop().create_task(
                self._handle(method.decode(), target.decode(), headers, body))

    async def _handle(self, method, target, headers, body):
        try:
            await self.server.dispatch(self, method, target, headers, body)
        except Exception:                                        # noqa: BLE001
            traceback.print_exc()
            self.send(500, b"internal error", b"text/plain")

    def send(self, status, body: bytes, content_type: bytes, extra: bytes = b""):
        if self.transport is None or self.transport.is_closing():
            return
        reason = {200: b"OK", 400: b"Bad Request", 404: b"Not Found",
                  409: b"Conflict", 500: b"Internal Server Error",
                  503: b"Service Unavailable"}.get(status, b"OK")
        head = (b"HTTP/1.1 " + str(status).encode() + b" " + reason + b"\r\n"
                b"Content-Type: " + content_type + b"\r\n"
                b"Content-Length: " + str(len(body)).encode() + b"\r\n"
                + extra +
                b"Connection: keep-alive\r\n\r\n")
        self.transport.write(head + body)

    def _close(self):
        if self.transport:
            self.transport.close()

    def connection_lost(self, exc):
        self.transport = None


class Server:
    def __init__(self, engine, metrics, pointer_path, device, dtype,
                 default_channels, default_blocks):
        self.engine = engine
        self.metrics = metrics
        self.pointer_path = pointer_path
        self.device = device
        self.dtype = dtype
        self.default_channels = default_channels
        self.default_blocks = default_blocks
        self.last_pointer = None
        self.reload_lock = asyncio.Lock()
        # Training and reloading both republish the served model, and training
        # additionally wants the GPU to itself. train_lock serialises both
        # (reload() acquires it too); reload_lock additionally serialises
        # reload-vs-reload so the poller and a forced /reload cannot interleave.
        self.train_lock = asyncio.Lock()

    async def dispatch(self, conn, method, target, headers, body):
        path = target.split("?", 1)[0]
        if path == "/infer" and method == "POST":
            return await self.handle_infer(conn, headers, body)
        if path == "/healthz":
            ready = self.engine.model is not None
            payload = json.dumps({
                "ok": ready,
                "model_version": self.engine.model.version if ready else None,
            }).encode()
            return conn.send(200 if ready else 503, payload, b"application/json")
        if path == "/metrics":
            snap = self.metrics.snapshot(
                self.engine.model, self.engine.inflight, self.engine.queued_positions)
            return conn.send(200, json.dumps(snap, indent=1).encode(), b"application/json")
        if path == "/reload" and method == "POST":
            version, err = await self.reload(force=True)
            if err:
                return conn.send(500, json.dumps({"error": err}).encode(), b"application/json")
            return conn.send(200, json.dumps({"model_version": version}).encode(),
                             b"application/json")
        if path == "/train" and method == "POST":
            return await self.handle_train(conn, body)
        return conn.send(404, b"not found", b"text/plain")

    async def handle_train(self, conn, body):
        """Train on the GPU this server is already holding, then serve the result.

        Self-play finishes before training begins, so the same device can run
        both phases. Activating the new weights here prevents stale generations.
        Failed checkpoint publication previously left three iterations using the
        previous network and invalidated two subsequent strength milestones.

        The response includes policy and value losses and KL for the run record.
        """
        try:
            spec = json.loads(body or b"{}")
        except json.JSONDecodeError as exc:
            return conn.send(400, json.dumps({"error": f"bad JSON: {exc}"}).encode(),
                             b"application/json")
        if self.train_lock.locked():
            # Never queue a second training run behind the first: the caller is
            # a loop driver that would rather see a fast, explicit refusal than
            # block for minutes on a request it did not know was serialised.
            return conn.send(409, json.dumps({"error": "training already in progress"}).encode(),
                             b"application/json")
        async with self.train_lock:
            loop = asyncio.get_running_loop()
            try:
                result = await loop.run_in_executor(TRAIN_POOL, self._train_blocking, spec)
            except Exception as exc:                             # noqa: BLE001
                traceback.print_exc()
                # The previously served model is untouched -- _train_blocking
                # only republishes on success -- so a failed training run
                # degrades to "this iteration produced nothing", not an outage.
                return conn.send(500, json.dumps(
                    {"error": f"{type(exc).__name__}: {exc}"}).encode(), b"application/json")
        return conn.send(200, json.dumps(result).encode(), b"application/json")

    def _train_blocking(self, spec):
        """The training step itself. Runs on TRAIN_POOL, never the event loop."""
        started = time.perf_counter()
        if "shardList" not in spec:
            raise ValueError("spec is missing 'shardList'")
        shard_list = Path(spec["shardList"])
        paths = [Path(line) for line in
                 shard_list.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not paths:
            raise ValueError(f"{shard_list} lists no shards")
        steps = int(spec.get("steps", 800))
        lr = float(spec.get("lr", 2e-3))
        batch_size = int(spec.get("batchSize", 256))
        weight_decay = float(spec.get("weightDecay", 1e-4))
        seed = int(spec.get("seed", 0))
        channels = int(spec.get("channels", self.default_channels))
        blocks = int(spec.get("blocks", self.default_blocks))
        init = spec.get("init")
        checkpoint = spec.get("checkpoint")
        version = str(spec.get("version") or (Path(checkpoint).parent.name
                                              if checkpoint else "in-process"))

        torch.manual_seed(seed)
        # Resolved BEFORE the net is built, because the net's shape depends on it.
        # Reading it after this line is an UnboundLocalError that only fires on a real
        # training request -- which is exactly where it fired: iteration 1 of both
        # wall-phase arms, 500 from /train, after nine minutes of self-play each.
        aux_weights = _trainer.parse_aux_targets(spec.get("auxTargets"))
        # ARCHITECTURE LEVERS, resolved per request like softValue and augment: a
        # process-wide read would latch one arm's choice onto the control served by the
        # same process. Absent => the classic network, byte for byte.
        gpool_blocks = _trainer.parse_gpool_blocks(spec.get("gpoolBlocks"))
        value_bins = int(spec.get("valueBins") or 0)
        net = _TrainingNet(channels=channels, blocks=blocks,
                           aux=aux_weights is not None,
                           gpool_blocks=gpool_blocks,
                           value_bins=value_bins).to(self.device)
        net.train()
        for p in net.parameters():
            p.requires_grad_(True)
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)

        # Warm start. `--require-init` in the Job path existed because a silent
        # fall back to random weights is invisible in a loss curve; the same
        # applies here, so a named init that will not load is fatal, not a
        # shrug.
        init_note = ""
        if init:
            payload = torch.load(init, map_location="cpu", weights_only=False)
            state = payload.get("model", payload) if isinstance(payload, dict) else payload
            # Aux-aware: an aux arm seeds from a CHAMPION checkpoint, which has no aux
            # parameters, so a strict load refuses it at iteration 1 and the arm can never
            # start. Everything else keeps the old strictness -- a missing trunk parameter
            # and an unexpected key are both still fatal. Same helper the CLI path uses.
            _loaded = _trainer.load_state_dict_with_aux(net, state)
            fresh_aux = _loaded["fresh_aux"]
            # Report the other two families too. "the value head started fresh" is a
            # fact about what this arm is, and it was the one thing not being logged.
            for _label, _keys in (("value head", _loaded.get("fresh_value")),
                                  ("pooling blocks", _loaded.get("fresh_gpool"))):
                if _keys:
                    print(f"[train] {_label} start fresh: {len(_keys)} tensor(s)", flush=True)
            if fresh_aux:
                print("[train] auxiliary heads start fresh (zero-init): "
                      + ", ".join(sorted({k.split(".")[0] for k in fresh_aux})), flush=True)
            if isinstance(payload, dict) and payload.get("optimizer") is not None:
                # Aux-aware for the same reason the model load is: the champion's Adam
                # state covers six fewer tensors than an aux net has, and the mismatch
                # surfaces AFTER the model has loaded cleanly.
                # BY NAME, not by position. The positional helper is safe only when
                # the new parameters sit at the tail, which is true of the aux heads
                # and of nothing else: a pooling block's parameters are interleaved
                # into the trunk, so every index after it shifts and each restored
                # moment lands on a different weight than the one it was measured for.
                # That is what took nl-gpool and nl-cat down at their first training
                # with "The size of tensor a (3) must match the size of tensor b (128)".
                fresh_moments = _trainer.load_optimizer_by_name(
                    optimizer, net, payload["optimizer"], state)
                if fresh_moments:
                    # NOT "the new auxiliary heads" any more. Three things can now start
                    # without moments -- aux heads, a pooling block, a resized value head
                    # -- and nl-gpool's first training logged "12 parameter(s) start
                    # without Adam moments (the new auxiliary heads)" while running no
                    # aux heads at all. A log line that names the wrong cause is worse
                    # than one that names none: it is the first thing read when something
                    # goes wrong, and it sends the reader somewhere else.
                    print(f"[train] {fresh_moments} parameter(s) start without Adam "
                          "moments (parameters this checkpoint does not carry)",
                          flush=True)
                # load_state_dict restores the SAVED lr, so an --lr change would
                # be silently ignored. The caller's value must win.
                for group in optimizer.param_groups:
                    group["lr"] = lr
                init_note = "weights + optimizer state"
            elif spec.get("requireInitOptimizer", True):
                # The old Job path hard-failed here (--require-init-optimizer),
                # and for the same measured reason: fresh Adam moments on a
                # converged net take full-sized first steps after bias
                # correction regardless of the rate -- a documented collapse
                # cause in this project. A silent downgrade to weights-only is
                # exactly the failure the flag exists to prevent, so the
                # in-process path refuses too. requireInitOptimizer=false is
                # the deliberate exception for pre-optimizer-era checkpoints.
                raise ValueError(
                    f"init checkpoint {init} carries no optimizer state and "
                    "requireInitOptimizer is set; refusing a silent "
                    "zero-moments warm start")
            else:
                init_note = "weights only (no optimizer state; explicitly allowed)"
            print(f"[train] warm start from {init}: {init_note}, lr {lr}", flush=True)

        # RE-INITIALISE THE READOUTS, ONCE, AT ONE NAMED ITERATION.
        #
        # OUTSIDE the `if init:` block above, deliberately. Nested inside it, a request
        # carrying resetHeads with no init was accepted and silently dropped -- no error,
        # no log line, nothing in the reply -- and that is reachable: at iteration 0 the
        # loop has no BEST_WEIGHTS, so INIT_CHECKPOINT is empty while the body still says
        # resetHeads. The arm would run thirty iterations labelled "reset", read as a
        # clean null for the primacy-bias hypothesis, and leave no trace that the lever
        # never fired. apply_head_reset raises instead.
        #
        # The caller sends resetHeads only on the iteration it means, because every
        # iteration warm-starts from the last: a boolean meaning "always" would reset the
        # heads on all thirty and measure something nobody designed. Naming the iteration
        # also makes a resume safe -- a loop restarted at 12 cannot re-reset.
        reset_names = _trainer.apply_head_reset(
            net, optimizer,
            requested=bool(spec.get("resetHeads")),
            warm_started=bool(init),
        )
        if reset_names:
            init_note += (f"; heads RE-INITIALISED ({len(reset_names)} tensors, their "
                          f"Adam moments dropped)")

        # THIS RUN's value-target contract, not the process's. It was an
        # import-time env read in train.py, which on this path is read once when
        # the server boots and then applies to every training request it ever
        # serves -- one run's relaxation silently becoming every later run's, in
        # a process that also serves /infer concurrently. Validated in train.py
        # rather than here, the way `allowEpochs` is, so both entry points refuse
        # the same shapes.
        soft_value = _trainer.parse_soft_value(spec.get("softValue"))
        # aux_weights was resolved above, before the net was built.
        data = _trainer.load_shards(paths, soft_value=soft_value,
                                    aux=aux_weights is not None).to(self.device)

        # CORPUS-SCALE GATE. `steps` and `batchSize` say how much gradient work to do;
        # only the corpus says how many times that walks over the same examples. The
        # ratio is what decides whether a run adapts a net or overwrites it, and it is
        # the one quantity no caller was stating.
        #
        # Cost of not having this, 2026-08-16: 3000 steps x batch 256 over a
        # 7,210-position corpus = 106.5 epochs on a 4.46M-parameter net (~619 params
        # per position). The result lost to its own parent checkpoint 0-0-200. Then
        # 860 games of screening were spent measuring the difference between two
        # nets that had both been destroyed, which produced a tight-CI, highly
        # significant, entirely false result.
        #
        # 4 is deliberately loose: production runs ~0.3-1 epoch, so the default sits
        # several times above the calibrated recipe and only catches order-of-magnitude
        # mistakes. `allowEpochs` is required to be an explicit float rather than a
        # bool, so an override has to name the number it is asking for.
        # Shared with train.py's CLI on purpose: /train is only ONE of the paths that
        # can produce the 106.5-epoch shape (train.py --data-list and orchestrate.mjs,
        # whose own default is steps=3000, are the others). A check that lives only in
        # the HTTP handler is a speed bump, not a guard.
        positions = len(data)
        epochs = _trainer.check_corpus_scale(
            positions, steps, batch_size,
            warm_start=bool(init), allow_epochs=spec.get("allowEpochs"),
        )
        max_epochs = spec.get("allowEpochs")
        print(f"QZTRAIN_SCALE positions={positions} steps={steps} batch={batch_size} "
              f"epochs={epochs:.3f} warm={bool(init)} allowEpochs={max_epochs!r}", flush=True)
        # The dose gate runs AFTER the corpus-scale gate and BEFORE ANY GRADIENT STEP,
        # for the same reason the epoch gate does: a refusal that arrives after a step
        # has already moved the weights is not a refusal. (An earlier version of this
        # comment said "before the optimizer is built". It is not -- the optimizer and
        # the warm-start load happen ~75 lines above. Nothing has trained yet, which is
        # the property that matters, and `net` is a fresh _TrainingNet rather than the
        # served model, so a refusal here leaves the served weights untouched.)
        dose_reason = spec.get("doseOverrideReason")
        dose = _trainer.check_training_dose(
            steps, lr, warm_start=bool(init), allow_dose=spec.get("allowDose"),
            override_reason=dose_reason,
        )
        print(f"QZTRAIN_DOSE steps={steps} lr={lr:.3g} dose={dose:.4g} warm={bool(init)} "
              f"allowDose={spec.get('allowDose')!r}", flush=True)

        generator = torch.Generator(device=self.device.type).manual_seed(seed)
        # Per-sample symmetry augmentation, resolved per request like softValue: a
        # process-wide setting would latch one run's choice onto every later run.
        augment = spec.get("augment")
        symmetry = _trainer.Symmetry(augment, self.device) if augment else None
        if symmetry is not None:
            print(f"QZTRAIN_AUGMENT mode={symmetry.mode} elements={len(symmetry.elements)}", flush=True)
        history = []
        log_every = max(1, steps // 20)

        # Train-to-KL-threshold ("absorption"): stop once the net has absorbed
        # the target to within `klTarget` instead of always spending a fixed step
        # budget. `steps` remains the HARD CAP -- a threshold can only end a run
        # early, never extend it, so a target that is below the irreducible noise
        # floor degrades to today's fixed-step behaviour rather than looping.
        #
        # Why a windowed mean and not a single reading: KL here is
        # (policy_loss - target_entropy) over ONE sampled batch, so it is a
        # difference of two noisy per-batch means. Single batches dip well under
        # the running level; that is sampling noise, not convergence.
        #
        # klTarget absent => this whole block is inert and the loop is
        # bit-identical to before, including the generator draw sequence.
        kl_target = spec.get("klTarget")
        kl_target = float(kl_target) if kl_target is not None else None
        kl_check_every = max(1, int(spec.get("klCheckEvery", 25)))
        kl_window = max(1, int(spec.get("klWindow", 4)))
        min_steps = max(0, int(spec.get("minSteps", 0)))
        kl_recent: list[float] = []
        kl_stop_step = None
        steps_taken = 0

        for step in range(steps):
            batch = data.sample(batch_size, generator, symmetry)
            stepped = _trainer.train_step(net, optimizer, batch, weight_decay,
                                          aux_weights=aux_weights)
            p, v, d = stepped[:3]
            aux_parts = stepped[3] if len(stepped) > 3 else None
            steps_taken = step + 1
            if step % log_every == 0 or step == steps - 1:
                h = _trainer.target_entropy(batch[1])
                pf, vf, hf = torch.stack((p, v, h)).tolist()
                entry = {"step": step, "policy": pf, "value": vf,
                         "hTarget": hf, "kl": pf - hf}
                if aux_parts is not None:
                    # Watched apart from the main losses: an aux head that is not moving
                    # is the difference between "the lever did nothing" and "the lever
                    # never ran", and the runlog is where that has to be answerable.
                    entry["aux"] = {k: float(v) for k, v in aux_parts.items()}
                history.append(entry)
            # Deliberately NOT folded into the history log above: log_every is
            # derived from `steps`, so sharing it would make the stop criterion
            # depend on the cap -- a 12000-step cap would test 6x less often than
            # a 2000-step one and stop at a different place on identical data.
            # .item() forces a device sync, which train_step's docstring warns
            # stalls the pipeline if done every step -- hence every
            # klCheckEvery-th step (25 by default), not every one.
            if kl_target is not None and steps_taken % kl_check_every == 0:
                h = _trainer.target_entropy(batch[1])
                kl_recent.append((p - h).item())
                del kl_recent[:-kl_window]
                if _trainer.kl_stop(kl_recent, kl_window, steps_taken,
                                    min_steps, kl_target):
                    kl_stop_step = steps_taken
                    break

        if kl_stop_step is not None:
            # history is sampled every log_every steps, so an early stop would
            # otherwise report klEnd/policyEnd from wherever the last sample
            # happened to land rather than from where training actually stopped.
            h = _trainer.target_entropy(batch[1])
            pf, vf, hf = torch.stack((p, v, h)).tolist()
            history.append({"step": kl_stop_step - 1, "policy": pf, "value": vf,
                            "hTarget": hf, "kl": pf - hf})

        # A diverged run must not publish. Without this, a non-finite final
        # loss sailed through set_model and then crashed the summary print --
        # so the DIVERGED net was serving while the caller was told the run
        # failed, breaching the "failure leaves the served model untouched"
        # contract on exactly the path where it matters most. (The version
        # before that was worse still: it published the diverged net and
        # reported success.) Checked before the checkpoint save so disk stays
        # clean too. Review finding, second round.
        if history:
            final = history[-1]
            bad = [k for k in ("policy", "value") if not (
                isinstance(final.get(k), (int, float)) and math.isfinite(final[k]))]
            if bad:
                raise ValueError(
                    f"training diverged: non-finite {'/'.join(bad)} loss at "
                    f"step {final.get('step')}; refusing to publish or checkpoint")

        if checkpoint:
            out = Path(checkpoint)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(out.suffix + ".tmp")
            torch.save({"model": net.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "channels": channels, "blocks": blocks}, tmp)
            tmp.replace(out)          # atomic: no reader sees a partial checkpoint
            # weights.bin + manifest, exported HERE because the train worker that
            # used to run export_weights.py is now a torch-less node image.
            # These are not vestigial: the historical milestone runner refuses to score an
            # iteration without weights.bin, and milestone-eval.mjs reads the
            # manifest for the sha256 and the plane check -- dropping them
            # silently disarms the milestone breaker for every future run,
            # which is the exact silent-guard-off shape this project keeps
            # paying for. Review finding on the first cut of this change.
            import export_weights as _exporter  # training directory already on sys.path
            # SAME ARCHITECTURE as the net that trained. A classic export net here
            # raises on this strict load -- for the pooling parameters, or for the
            # value head's shape -- and it raises AFTER the checkpoint has already been
            # committed by the replace() above, leaving the run with weights and no
            # weights.bin, which the historical milestone runner then refuses to score.
            export_net = _TrainingNet(channels=channels, blocks=blocks,
                                      gpool_blocks=gpool_blocks,
                                      value_bins=value_bins)
            # Aux parameters are deliberately dropped here. weights.bin is the engine's
            # artifact and its shape is a contract; the heads exist only to shape the
            # trunk during training, and `forward` never reads them. Strict load on the
            # filtered dict, so a NON-aux parameter going missing is still fatal.
            export_net.load_state_dict(
                {k: v for k, v in net.state_dict().items() if not k.startswith("aux_")})
            export_net.eval()
            _exporter.export(export_net.cpu(),
                             out.parent / "weights.bin",
                             out.parent / "weights.manifest.json")
            del export_net

        # Publish. build_module makes a SEPARATE eval/serving copy at the serving
        # dtype, so the training graph is not what answers /infer.
        handle = ModelHandle(
            # Aux keys are dropped: the serving copy is built without the heads, and
            # `forward` -- which is all /infer calls -- never reads them. Handing it the
            # full training state dict is an "unexpected key" refusal, which is how this
            # was found: training succeeded, then publishing failed.
            build_module({k: v for k, v in net.state_dict().items()
                          if not k.startswith("aux_")},
                         channels, blocks, self.device, self.dtype),
            version=version, channels=channels, blocks=blocks,
            source=checkpoint or "in-process")
        self.engine.set_model(handle)
        self.metrics.reloads += 1
        # Read anything still needed off `data` BEFORE dropping it: the whole
        # replay window is resident on the GPU here and holding it across the
        # next self-play phase would waste memory for no reason.
        positions = len(data)
        del net, optimizer, data
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        elapsed = time.perf_counter() - started
        # A diverged run reports its divergence rather than breaking the
        # caller's parser: json.dumps emits bare NaN, which is not JSON, and
        # the driver would lose ALL five health metrics for exactly the
        # iteration that went wrong. Non-finite becomes null.
        def _finite(v):
            # Recurses into the aux-loss sub-dict. Without that branch the whole dict
            # fails the isinstance test and is flattened to null -- the losses would be
            # computed, applied to the gradient, and then silently erased from the only
            # record anyone reads, which is indistinguishable from a lever that never ran.
            if isinstance(v, dict):
                return {k: _finite(x) for k, x in v.items()}
            return v if isinstance(v, (int, float)) and math.isfinite(v) else None
        history = [{k: (_finite(v) if k != "step" else v) for k, v in h.items()}
                   for h in history]
        first, last = (history[0], history[-1]) if history else ({}, {})
        def _fmt(v):
            return f"{v:.4f}" if isinstance(v, (int, float)) else "nan"
        # Report the steps actually SPENT, and say which limit ended the run. A
        # threshold stop and a cap stop are different experimental conditions, so
        # "4000 steps" printed for a run that stopped at 900 would misreport the
        # very thing the absorption bet is measuring.
        stop_reason = ("klTarget" if kl_stop_step is not None
                       else ("cap" if kl_target is not None else "fixed"))
        budget_note = (f"{steps_taken}/{steps} steps (stop: {stop_reason})"
                       if kl_target is not None else f"{steps_taken} steps")
        print(f"[train] {budget_note} on {len(paths)} shards in {elapsed:.1f}s; "
              f"policy {_fmt(first.get('policy'))} -> {_fmt(last.get('policy'))}, "
              f"kl {_fmt(last.get('kl'))}; now serving {version}",
              flush=True)
        return {
            "model_version": version, "steps": steps, "shards": len(paths),
            "stepsTaken": steps_taken, "stopReason": stop_reason,
            "klTarget": kl_target,
            "positions": positions,
            # Reported so the caller records the ratio that decides adapt-vs-overwrite,
            # rather than only the two numbers it set. `stepsTaken` can differ from
            # `steps` when the KL breaker fires, so this is the REQUESTED ratio the gate
            # checked; epochsTaken is what actually ran.
            "epochs": round(epochs, 3),
            # On the reply so the orchestrator's runlog carries it. The epoch override
            # only ever reached stdout, which is why a bypass was only as durable as the
            # worker log (handoff 2026-08-18); the dose record does not repeat that.
            "dose": round(dose, 6),
            "doseOverrideReason": dose_reason or None,
            "epochsTaken": round(steps_taken * batch_size / positions, 3),
            # None, not inf: json.dumps writes a bare `Infinity` for a float inf, which
            # JavaScript's JSON.parse rejects, and the orchestrator swallows the parse
            # error and drops every training health metric for that iteration.
            "allowEpochs": _finite(max_epochs) if max_epochs is not None else None,
            # Echoed under its own wire name: which value contract a run trained
            # under is not recoverable from anything else in this reply.
            "softValue": soft_value,
            "augment": augment or None,
            "auxTargets": aux_weights,
            "seconds": round(elapsed, 1),
            "policyStart": first.get("policy"), "policyEnd": last.get("policy"),
            "valueStart": first.get("value"), "valueEnd": last.get("value"),
            "klEnd": last.get("kl"), "hTargetEnd": last.get("hTarget"),
            "history": history,
        }

    async def handle_infer(self, conn, headers, body):
        started = time.perf_counter_ns()
        if len(body) == 0 or len(body) % REQUEST_STRIDE != 0:
            self.metrics.errors += 1
            return conn.send(400, (
                f"body must be a non-empty multiple of {REQUEST_STRIDE} bytes "
                f"({FEATURE_LEN} float32 per position); got {len(body)}"
            ).encode(), b"text/plain")
        n = len(body) // REQUEST_STRIDE
        require = headers.get(b"x-require-model-version")
        require = require.decode() if require else None
        try:
            policy, values, version = await self.engine.submit(body, n, require)
        except ModelVersionMismatch as exc:
            return conn.send(409, str(exc).encode(), b"text/plain")
        except Exception as exc:                                 # noqa: BLE001
            self.metrics.errors += 1
            return conn.send(503, f"inference failed: {exc}".encode(), b"text/plain")
        self.metrics.observe_request(n, time.perf_counter_ns() - started)
        conn.send(200, policy + values, b"application/octet-stream",
                  extra=b"X-Model-Version: " + version.encode() + b"\r\n")

    async def reload(self, force=False):
        """Load the pointer's model. Returns (version, error)."""
        # train_lock FIRST, and be precise about what that buys: publications
        # are SERIALISED, not prioritised. A forced /reload issued during a
        # training run waits the training out and then still wins -- last
        # writer wins, and a forced reload is an operator saying "serve the
        # pointer". What the lock prevents is interleaving, torn state, and
        # the poller racing a train; the poller itself then early-returns on
        # the unchanged pointer. Ordering (train_lock, then reload_lock;
        # nothing takes them reversed) makes deadlock impossible.
        async with self.train_lock:
          async with self.reload_lock:
              pointer = load_pointer(self.pointer_path) if self.pointer_path else None
              if pointer is None:
                  if self.engine.model is not None and not force:
                      return self.engine.model.version, None
                  return None, f"pointer unreadable: {self.pointer_path}"
              if not force and pointer == self.last_pointer:
                  return self.engine.model.version if self.engine.model else None, None
              loop = asyncio.get_running_loop()
              try:
                  # Build on a worker thread: a 4.5M-param load must not block
                  # the event loop, and the OLD model keeps serving throughout.
                  handle = await loop.run_in_executor(
                      None, load_from_pointer, pointer, self.device, self.dtype,
                      self.default_channels, self.default_blocks)
              except Exception as exc:                             # noqa: BLE001
                  traceback.print_exc()
                  # Deliberately keep serving the old weights. A failed reload is
                  # not a reason to start returning errors for a model we still
                  # have; the version header tells the worker what it got.
                  return (self.engine.model.version if self.engine.model else None,
                          f"{type(exc).__name__}: {exc}")
              self.engine.set_model(handle)     # single-store publication
              self.last_pointer = pointer
              self.metrics.reloads += 1
              print(f"[model] loaded version={handle.version} "
                    f"channels={handle.channels} blocks={handle.blocks} "
                    f"source={handle.source}", flush=True)
              return handle.version, None

    async def poll_pointer(self, interval):
        while True:
            await asyncio.sleep(interval)
            try:
                await self.reload(force=False)
            except Exception:                                    # noqa: BLE001
                traceback.print_exc()


# ---------------------------------------------------------------------------
def main():
    global FORWARD_POOL, TRAIN_POOL
    from concurrent.futures import ThreadPoolExecutor

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("QZ_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("QZ_PORT", "8080")))
    ap.add_argument("--max-batch", type=int,
                    default=int(os.environ.get("QZ_MAX_BATCH", "1024")))
    ap.add_argument("--max-wait-ms", type=float,
                    default=float(os.environ.get("QZ_MAX_WAIT_MS", "2.0")))
    ap.add_argument("--pointer", default=os.environ.get("QZ_MODEL_POINTER", ""))
    ap.add_argument("--checkpoint", default=os.environ.get("QZ_CHECKPOINT", ""))
    ap.add_argument("--channels", type=int, default=int(os.environ.get("QZ_CHANNELS", "128")))
    ap.add_argument("--blocks", type=int, default=int(os.environ.get("QZ_BLOCKS", "15")))
    ap.add_argument("--dtype", default=os.environ.get("QZ_DTYPE", "bf16"),
                    choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--reload-poll-s", type=float,
                    default=float(os.environ.get("QZ_RELOAD_POLL_S", "10")))
    ap.add_argument("--synthetic", action="store_true",
                    default=os.environ.get("QZ_SYNTHETIC", "") == "1",
                    help="serve a randomly-initialised trunk (benchmarking only)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"[gpu] {torch.cuda.get_device_name(0)} torch={torch.__version__}", flush=True)
    else:
        print("[gpu] WARNING: no CUDA device, running on CPU", flush=True)

    FORWARD_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fwd")
    TRAIN_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="train")

    metrics = MetricsAccumulator()
    engine = BatchEngine(device, dtype, args.max_batch, args.max_wait_ms, metrics)
    pointer_path = Path(args.pointer) if args.pointer else None
    server = Server(engine, metrics, pointer_path, device, dtype,
                    args.channels, args.blocks)

    async def run():
        # Initial model. Precedence: pointer, then explicit checkpoint, then
        # (only if asked) a random trunk for benchmarking.
        if pointer_path:
            version, err = await server.reload(force=True)
            if err:
                print(f"[model] initial pointer load failed: {err}", flush=True)
        if engine.model is None and args.checkpoint:
            handle = load_from_pointer(
                {"path": args.checkpoint, "version": Path(args.checkpoint).name},
                device, dtype, args.channels, args.blocks)
            engine.set_model(handle)
            print(f"[model] loaded checkpoint {args.checkpoint}", flush=True)
        if engine.model is None and args.synthetic:
            handle = ModelHandle(
                build_module(None, args.channels, args.blocks, device, dtype),
                version=f"synthetic-c{args.channels}-b{args.blocks}",
                channels=args.channels, blocks=args.blocks, source="synthetic")
            engine.set_model(handle)
            params = sum(p.numel() for p in handle.module.parameters())
            print(f"[model] SYNTHETIC trunk {args.channels}x{args.blocks} "
                  f"params={params/1e6:.2f}M", flush=True)
        if engine.model is None:
            print("[model] none resident; /healthz will 503 until a pointer appears",
                  flush=True)

        # Warm up: cuDNN autotune and allocator growth on the first forward
        # would otherwise land on a real request and look like a latency spike.
        # Warm EVERY bucket, not a sample: an unwarmed bucket pays its autotune
        # on a live request, which is exactly the latency spike this avoids.
        if engine.model is not None and device.type == "cuda":
            for size in [s for s in BatchEngine.BUCKETS if s <= args.max_batch]:
                dummy = torch.zeros(size, INPUT_PLANES, BOARD_ROWS, BOARD_COLS,
                                    device=device).to(memory_format=torch.channels_last)
                if dtype != torch.float32:
                    dummy = dummy.to(dtype)
                with torch.inference_mode():
                    engine.model.module(dummy)
            torch.cuda.synchronize()
            print("[gpu] warmed", flush=True)

        asyncio.get_running_loop().create_task(engine.run_forever())
        if pointer_path and args.reload_poll_s > 0:
            asyncio.get_running_loop().create_task(server.poll_pointer(args.reload_poll_s))

        loop = asyncio.get_running_loop()
        srv = await loop.create_server(lambda: HttpProtocol(server), args.host, args.port,
                                       backlog=2048, reuse_address=True)
        print(f"[serve] listening on {args.host}:{args.port} "
              f"max_batch={args.max_batch} max_wait_ms={args.max_wait_ms} "
              f"dtype={args.dtype} features={FEATURE_LEN}", flush=True)
        async with srv:
            await srv.serve_forever()

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
