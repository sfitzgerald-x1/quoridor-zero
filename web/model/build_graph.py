"""Write web/model/quoridor-zero-v1.onnx: the network as an ONNX graph for the play page.

    python web/model/build_graph.py --manifest weights.manifest.json [--weights weights.bin]

The graph holds no weights. Its tensors are external data in a file named "weights.bin", at the byte offsets
of the published BatchNorm-folded export (weights.manifest.json on Hugging Face); the play page supplies that
file's bytes when it starts the network. Input "planes" float32 (N, 10, 9, 9); output "out" float32 (N, 210):
209 raw policy logits, then the tanh value, the layout play/infer_server.py answers with.

With --weights, the graph is also checked with that file's tensors in place (onnx.checker), after the file's
sha256 is checked against the manifest. Needs: pip install onnx numpy.

web/model/selftest.json is not written here. It holds the float32 network's value and two logits for the
opening position, which the page checks itself against on load; for a new network, evaluate the opening
position with it (for instance through play/infer_server.py) and replace the numbers.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

OPSET = 17

def build(manifest, blob: bytes | None, external: bool):
    arch = manifest["architecture"]
    blocks, ch = arch["blocks"], arch["channels"]
    assert not arch["gpoolBlocks"] and not arch["valueBins"]
    inits, nodes = [], []
    entries = {e["name"]: e for e in manifest["tensors"]}

    def w(name):
        e = entries[name]
        if external:
            t = TensorProto(name=name, data_type=TensorProto.FLOAT, dims=e["shape"])
            t.data_location = TensorProto.EXTERNAL
            for k, v in (("location", manifest["blobFile"]), ("offset", str(e["byteOffset"])), ("length", str(e["byteLength"]))):
                t.external_data.add(key=k, value=v)
        else:
            a = np.frombuffer(blob, dtype="<f4", count=e["count"], offset=e["byteOffset"]).reshape(e["shape"])
            t = numpy_helper.from_array(a.copy(), name)
        inits.append(t)
        return name

    def const(name, arr):
        inits.append(numpy_helper.from_array(np.asarray(arr, dtype=np.int64), name)); return name

    def conv(x, prefix, out, pad):
        nodes.append(helper.make_node("Conv", [x, w(f"{prefix}.weight"), w(f"{prefix}.bias")], [out],
                                      kernel_shape=[3, 3] if pad else [1, 1], pads=[pad] * 4, name=out))
        return out

    def op(kind, ins, out, **kw):
        nodes.append(helper.make_node(kind, ins, [out], name=out, **kw)); return out

    h = op("Relu", [conv("planes", "stem.conv", "stem_c", 1)], "stem")
    for i in range(blocks):
        y = op("Relu", [conv(h, f"block{i}.conv1", f"b{i}_c1", 1)], f"b{i}_r1")
        y = conv(y, f"block{i}.conv2", f"b{i}_c2", 1)
        h = op("Relu", [op("Add", [h, y], f"b{i}_add")], f"b{i}")

    # policy: [pawn 9x9 | wall H 8x8 (top-left crop) | wall V 8x8]
    p = conv(h, "policy.conv", "policy_planes", 0)
    flat2 = const("shape_flat", [0, -1])
    parts = []
    for k, (hi) in enumerate((9, 8, 8)):
        s = op("Slice", [p, const(f"ps{k}_s", [k, 0, 0]), const(f"ps{k}_e", [k + 1, hi, hi]), const(f"ps{k}_a", [1, 2, 3])], f"policy_s{k}")
        parts.append(op("Reshape", [s, flat2], f"policy_f{k}"))
    # value: mean / max / population std over the 81 cells of 32 channels
    v = op("Relu", [conv(h, "value.conv", "value_c", 0)], "value_r")
    v = op("Reshape", [v, const("shape_v", [0, arch["valueHeadChannels"], 81])], "value_flat")
    mean_k = op("ReduceMean", [v], "v_mean_k", axes=[2], keepdims=1)
    mean = op("ReduceMean", [v], "v_mean", axes=[2], keepdims=0)
    mx = op("ReduceMax", [v], "v_max", axes=[2], keepdims=0)
    d = op("Sub", [v, mean_k], "v_d")
    std = op("Sqrt", [op("ReduceMean", [op("Mul", [d, d], "v_d2")], "v_var", axes=[2], keepdims=0)], "v_std")
    pooled = op("Concat", [mean, mx, std], "v_pooled", axis=1)
    f1 = op("Relu", [op("Gemm", [pooled, w("value.fc1.weight"), w("value.fc1.bias")], "v_fc1", transB=1)], "v_fc1r")
    val = op("Tanh", [op("Gemm", [f1, w("value.fc2.weight"), w("value.fc2.bias")], "v_fc2", transB=1)], "v_tanh")
    op("Concat", parts + [val], "out", axis=1)

    graph = helper.make_graph(nodes, "quoridor-zero-v1", [helper.make_tensor_value_info("planes", TensorProto.FLOAT, ["batch", 10, 9, 9])],
                              [helper.make_tensor_value_info("out", TensorProto.FLOAT, ["batch", 210])], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], producer_name="quoridor-zero-site")
    model.ir_version = 8
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--weights", type=Path)
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    manifest = json.loads(a.manifest.read_text())
    graph = build(manifest, None, external=True).SerializeToString()
    (here / "quoridor-zero-v1.onnx").write_bytes(graph)
    print("quoridor-zero-v1.onnx", len(graph), hashlib.sha256(graph).hexdigest())
    if a.weights:
        blob = a.weights.read_bytes()
        assert hashlib.sha256(blob).hexdigest() == manifest["blobSha256"], "weights.bin does not match its manifest"
        onnx.checker.check_model(build(manifest, blob, external=False))
        print("checked against", a.weights)

if __name__ == "__main__":
    main()
