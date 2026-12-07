"""Export a Quoridor Zero training checkpoint to ONNX for the cluster self-play kernel.

Writes `model.onnx` next to the `weights.bin` produced by `export_weights.py`,
so every iteration's network is usable by `distributed/onnx-evaluator.mjs` without
a second source of truth for which checkpoint is live.

Contract consumed by the evaluator, and by `bench.mjs` before it:

    opset 17, input `planes` float32 (N, 10, 9, 9) with a dynamic batch axis,
    outputs `policy` float32 (N, 209) raw UNMASKED logits and `value`
    float32 (N,) already through tanh.

The graph exported is `QuoridorZeroNet.forward` in eval mode, so BatchNorm is
folded by ONNX's own constant folding rather than by hand -- unlike
`export_weights.py`, which folds explicitly because the JS runtime has no BN
kernel. Both paths therefore describe the same function, which is what the
parity test in `distributed/onnx-evaluator.test.mjs` checks.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from export_weights import load_model as load_checkpoint

from model import DEFAULT_BLOCKS, DEFAULT_CHANNELS, BOARD_COLS, BOARD_ROWS, INPUT_PLANES, QuoridorZeroNet  # noqa: E402

OPSET = 17
INPUT_NAME = "planes"
OUTPUT_NAMES = ["policy", "value"]


def load_model(checkpoint: Path | None, channels: int, blocks: int) -> QuoridorZeroNet:
    model, _ = load_checkpoint(checkpoint, channels, blocks)
    return model.eval()


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export(model: QuoridorZeroNet, out: Path) -> None:
    example = torch.zeros(1, INPUT_PLANES, BOARD_ROWS, BOARD_COLS, dtype=torch.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (example,),
            str(out),
            input_names=[INPUT_NAME],
            output_names=OUTPUT_NAMES,
            # Batch is the only dynamic axis; the board is fixed at 9x9 and the
            # policy at 209, and pinning them keeps shape inference exact.
            dynamic_axes={
                INPUT_NAME: {0: "batch"},
                "policy": {0: "batch"},
                "value": {0: "batch"},
            },
            opset_version=OPSET,
            do_constant_folding=True,
            dynamo=False,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Export a Quoridor Zero checkpoint to ONNX")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="training checkpoint (.pt); omit for a random net")
    parser.add_argument("--out", type=Path, default=Path("model.onnx"),
                        help="output path, conventionally beside weights.bin")
    parser.add_argument("--channels", type=int, default=DEFAULT_CHANNELS)
    parser.add_argument("--blocks", type=int, default=DEFAULT_BLOCKS)
    args = parser.parse_args()

    model = load_model(args.checkpoint, args.channels, args.blocks)
    export(model, args.out)

    resolved = args.out.resolve()
    print(f"onnx:       {resolved}")
    print(f"sha256:     {sha256_of(resolved)}")
    print(f"opset:      {OPSET}")
    print(f"input:      {INPUT_NAME} float32 (batch, {INPUT_PLANES}, {BOARD_ROWS}, {BOARD_COLS})")
    print(f"outputs:    {', '.join(OUTPUT_NAMES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
