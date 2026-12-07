"""Export Quoridor Zero Stage 4 weights for the JS/WASM runtime.

Output is one deterministic binary blob plus a JSON manifest of tensor names,
shapes, dtypes and byte offsets. Everything is float32, little-endian and
C-contiguous, so the runtime can mmap/`Float32Array`-view the blob directly,
and the blob can be content-addressed into the hermetic candidate manifest.

BatchNorm is folded into the preceding convolution here, so inference never
runs a BN. Every BN in the model directly follows a bias-free conv, which is
exactly the foldable case:

    y = gamma * (conv(x) - mu) / sqrt(var + eps) + beta
      = conv_{W', b'}(x)      with  s = gamma / sqrt(var + eps)
                                    W' = W * s[:, None, None, None]
                                    b' = beta - mu * s

Determinism: tensor order is fixed by EXPORT_ORDER below, values come straight
from the checkpoint, and the manifest is serialised with sorted keys. The same
checkpoint always produces the same bytes and the same SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import (
    DEFAULT_BLOCKS,
    DEFAULT_CHANNELS,
    BOARD_COLS,
    BOARD_ROWS,
    INPUT_PLANES,
    PLANE_NAMES,
    POLICY_SIZE,
    POLICY_SLICES,
    WALL_COLS,
    WALL_ROWS,
    QuoridorZeroNet,
    architecture_from_state,
)

FORMAT_VERSION = 1
# Bumped for a net the CLASSIC readers cannot evaluate: a trunk carrying GlobalPoolBias,
# or a categorical value head. Both are representable in this container -- it is a named
# list of shaped float32 tensors -- but a reader that does not know the new names would
# skip the pooling bias and a reader assuming one value output would misread a wider
# head, in both cases computing a DIFFERENT network from a well-formed file.
#
# The engine refuses on the version: js/normal-duel-nn-runtime.mjs fails
# 'unsupported_format_version' when the manifest does not match the one it was built
# for. So the bump is what turns a silent misread into a loud refusal, and it is the
# only reason the extra tensors are safe to write at all.
FORMAT_VERSION_EXTENDED = 2


def fold_conv_bn(conv: torch.nn.Conv2d, bn: torch.nn.BatchNorm2d):
    """Return (weight, bias) of a single conv equivalent to conv -> bn in eval
    mode. `conv` must be bias-free (it is, throughout this model)."""
    if conv.bias is not None:
        raise ValueError("expected a bias-free conv before BatchNorm")
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    weight = conv.weight * scale.reshape(-1, 1, 1, 1)
    bias = bn.bias - bn.running_mean * scale
    return weight.detach(), bias.detach()


def folded_tensors(model: QuoridorZeroNet) -> "dict[str, torch.Tensor]":
    """Ordered dict of the inference-time tensors, BN already folded away."""
    model = model.eval()

    # The extended architectures ARE exported, and the manifest's formatVersion is
    # bumped so a reader built for the classic net refuses instead of misreading. See
    # FORMAT_VERSION_EXTENDED. Omitting them silently was the alternative, and it is the
    # one that produces a well-formed file describing a different network.
    out: dict[str, torch.Tensor] = {}

    w, b = fold_conv_bn(model.stem_conv, model.stem_bn)
    out["stem.conv.weight"], out["stem.conv.bias"] = w, b

    for i, block in enumerate(model.blocks):
        w1, b1 = fold_conv_bn(block.conv1, block.bn1)
        w2, b2 = fold_conv_bn(block.conv2, block.bn2)
        out[f"block{i}.conv1.weight"], out[f"block{i}.conv1.bias"] = w1, b1
        out[f"block{i}.conv2.weight"], out[f"block{i}.conv2.bias"] = w2, b2
        if block.gpool is not None:
            # The pooling BatchNorm has no convolution to fold into -- it acts on the
            # first convolution's OUTPUT -- so its scale and shift travel as their own
            # tensors and the consumer applies them directly.
            g = block.gpool
            scale = g.bn.weight / torch.sqrt(g.bn.running_var + g.bn.eps)
            out[f"block{i}.gpool.bn.scale"] = scale.detach()
            out[f"block{i}.gpool.bn.bias"] = (g.bn.bias - g.bn.running_mean * scale).detach()
            out[f"block{i}.gpool.fc.weight"] = g.fc.weight.detach()
            out[f"block{i}.gpool.fc.bias"] = g.fc.bias.detach()

    # The policy head is a single biased 1x1 conv to 3 planes and there is no
    # BatchNorm to fold, so it exports as-is. The consumer flattens the planes
    # into the 209 action codes itself; see `POLICY_SLICES` in model.py.
    out["policy.conv.weight"] = model.policy_conv.weight.detach()
    out["policy.conv.bias"] = model.policy_conv.bias.detach()

    vw, vb = fold_conv_bn(model.value_conv, model.value_bn)
    out["value.conv.weight"], out["value.conv.bias"] = vw, vb
    out["value.fc1.weight"] = model.value_fc1.weight.detach()
    out["value.fc1.bias"] = model.value_fc1.bias.detach()
    out["value.fc2.weight"] = model.value_fc2.weight.detach()
    out["value.fc2.bias"] = model.value_fc2.bias.detach()
    if getattr(model, "value_bins", 0):
        # THE SUPPORT TRAVELS WITH THE HEAD. The manifest advertises valueBins, but the
        # bin POSITIONS are what turn logits into a value, and they are not 51 points on
        # [-1, 1] -- the support runs slightly wider so the targets stay unbiased at the
        # ends. A consumer left to re-derive `1 / (1 - 4 * sigma / (bins - 1))` from a
        # constant it cannot see is a cross-language contract with no wire
        # representation, and the first thing to drift.
        out["value.support"] = model.value_support.detach()
    return out


def build_blob(tensors: "dict[str, torch.Tensor]"):
    """Concatenate tensors in insertion order; return (bytes, manifest entries)."""
    chunks: list[bytes] = []
    entries = []
    offset = 0
    for name, tensor in tensors.items():
        array = np.ascontiguousarray(
            tensor.detach().to("cpu", torch.float32).numpy(), dtype="<f4")
        raw = array.tobytes(order="C")
        entries.append({
            "name": name,
            "shape": list(array.shape),
            "dtype": "float32",
            "byteOffset": offset,
            "byteLength": len(raw),
            "count": int(array.size),
        })
        chunks.append(raw)
        offset += len(raw)
    return b"".join(chunks), entries


def export(model: QuoridorZeroNet, blob_path: Path, manifest_path: Path,
           note: str | None = None):
    tensors = folded_tensors(model)
    blob, entries = build_blob(tensors)
    digest = hashlib.sha256(blob).hexdigest()
    params = sum(e["count"] for e in entries)

    # Anything a classic reader cannot evaluate moves the version, and the reason is
    # named in the manifest so a refusal says WHY rather than only that it refused.
    gpool_blocks = [i for i, b in enumerate(model.blocks) if b.gpool is not None]
    value_bins = int(getattr(model, "value_bins", 0))
    extended = bool(gpool_blocks) or bool(value_bins)

    manifest = {
        "formatVersion": FORMAT_VERSION_EXTENDED if extended else FORMAT_VERSION,
        "architecture": {
            "blocks": model.blocks_n,
            "channels": model.channels,
            # Present on every manifest, so a reader can branch on the value rather
            # than on the key's absence: [] and 0 are the classic network.
            "gpoolBlocks": gpool_blocks,
            "valueBins": value_bins,
            "valueHead": "categorical" if value_bins else "scalar tanh",
            "policyHead": "conv1x1 -> 3 planes, flattened [pawn 9x9 | wall H 8x8 | wall V 8x8]",
            "valueHeadChannels": model.value_head_channels,
            "valueHidden": model.value_hidden,
            "valuePooling": "mean/max/std over cells, concatenated",
        },
        "policySlices": [
            {"name": name, "codeOffset": offset, "rows": rows, "columns": columns}
            for name, offset, rows, columns in POLICY_SLICES
        ],
        "input": {
            "planes": INPUT_PLANES,
            "rows": BOARD_ROWS,
            "columns": BOARD_COLS,
            "planeOrder": list(PLANE_NAMES),
            "layout": "plane-major then row-major, absolute engine (r, c)",
        },
        "policySize": POLICY_SIZE,
        "valueRange": [-1, 1],
        "byteOrder": "little",
        "layout": "C-contiguous",
        "flattenOrder": "CHW",
        "batchNorm": "folded into the preceding convolution",
        "activation": "relu",
        "blobFile": blob_path.name,
        "blobBytes": len(blob),
        "blobSha256": digest,
        "parameterCount": params,
        "tensors": entries,
    }
    if note:
        manifest["note"] = note

    blob_path.write_bytes(blob)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def reference_forward(tensors: "dict[str, torch.Tensor]", x: torch.Tensor,
                      blocks: int):
    """BN-free forward using only exported tensors — the exact compute graph
    the JS/WASM runtime must implement, and the parity check for the fold."""
    h = F.relu(F.conv2d(x, tensors["stem.conv.weight"], tensors["stem.conv.bias"], padding=1))
    for i in range(blocks):
        y = F.relu(F.conv2d(h, tensors[f"block{i}.conv1.weight"],
                            tensors[f"block{i}.conv1.bias"], padding=1))
        y = F.conv2d(y, tensors[f"block{i}.conv2.weight"],
                     tensors[f"block{i}.conv2.bias"], padding=1)
        h = F.relu(h + y)

    # Policy: 3 planes straight out of a 1x1 conv, no activation, flattened
    # into the 209 codes as [pawn 9x9 | wall H 8x8 | wall V 8x8] — the wall
    # planes cropped to their top-left 8x8, which is where the anchors live.
    planes = F.conv2d(h, tensors["policy.conv.weight"], tensors["policy.conv.bias"])
    logits = torch.cat((
        planes[:, 0].flatten(1),
        planes[:, 1, :WALL_ROWS, :WALL_COLS].flatten(1),
        planes[:, 2, :WALL_ROWS, :WALL_COLS].flatten(1),
    ), dim=1)

    # Value: global mean/max/std over the cells, then the two small layers.
    v = F.relu(F.conv2d(h, tensors["value.conv.weight"], tensors["value.conv.bias"]))
    flat = v.flatten(2)
    pooled = torch.cat(
        (flat.mean(dim=2), flat.amax(dim=2), flat.std(dim=2, unbiased=False)), dim=1)
    v = F.relu(F.linear(pooled, tensors["value.fc1.weight"], tensors["value.fc1.bias"]))
    value = torch.tanh(F.linear(v, tensors["value.fc2.weight"],
                                tensors["value.fc2.bias"])).squeeze(-1)
    return logits, value


def load_model(checkpoint: Path | None, channels: int, blocks: int) -> tuple[QuoridorZeroNet, str | None]:
    if checkpoint is None:
        torch.manual_seed(0)
        return QuoridorZeroNet(channels=channels, blocks=blocks), \
            "UNTRAINED randomly-initialised weights (seed 0)"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = payload.get("model", payload)
    model = QuoridorZeroNet(channels=payload.get("channels", channels),
                        blocks=payload.get("blocks", blocks),
                        aux=any(key.startswith("aux_") for key in state),
                        **architecture_from_state(state))
    model.load_state_dict(state)
    note = "SYNTHETIC-TRAINED weights: no playing strength" if payload.get("synthetic") else None
    return model, note


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Quoridor Zero weights for JS/WASM")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="torch checkpoint; omitted means untrained init")
    parser.add_argument("--out", type=Path, default=Path("weights.bin"))
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--channels", type=int, default=DEFAULT_CHANNELS)
    parser.add_argument("--blocks", type=int, default=DEFAULT_BLOCKS)
    args = parser.parse_args()
    manifest_path = args.manifest or args.out.with_suffix(".manifest.json")

    model, note = load_model(args.checkpoint, args.channels, args.blocks)
    manifest = export(model, args.out, manifest_path, note=note)

    print(f"blob:       {args.out}")
    print(f"manifest:   {manifest_path}")
    print(f"tensors:    {len(manifest['tensors'])}")
    print(f"parameters: {manifest['parameterCount']:,}")
    print(f"bytes:      {manifest['blobBytes']:,}")
    print(f"sha256:     {manifest['blobSha256']}")
    if note:
        print(f"note:       {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
