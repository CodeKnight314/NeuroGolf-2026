"""task347 derive: OR of two 3x3 halves -> 6s (opset 14).

Rule (verified 269/269): 3x6 input; left half marks in 4, right half in 3;
output[r,c] = 6 if either half is marked at (r,c), else 0.

Net: Slice ch4-left and ch3-right (one-hot planes are already binary),
Max = OR, then Equal against palette [0,...,1@ch6,...] — the Equal tensor
covers exactly the 3x3 grid, so value 0 -> ch0 needs no +1 shift. 4 ops +
Pad, 33 params, 198 B.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

F32 = TensorProto.FLOAT
I64 = TensorProto.INT64
BOOL = TensorProto.BOOL


def build():
    nodes, inits, vinfo = [], [], []
    k = [0]

    def ini(arr, dtype):
        arr = np.asarray(arr, dtype)
        name = f"i{k[0]}"
        k[0] += 1
        tp = F32 if arr.dtype == np.float32 else I64
        inits.append(helper.make_tensor(name, tp, arr.shape,
                                        arr.flatten().tolist()))
        return name

    def n(op, ins, shape, tp=F32, **attrs):
        out = f"t{k[0]}"
        k[0] += 1
        nodes.append(helper.make_node(op, ins, [out], **attrs))
        vinfo.append(helper.make_tensor_value_info(out, tp, shape))
        return out

    ax = ini([1, 2, 3], np.int64)
    xl = n("Slice", ["input", ini([4, 0, 0], np.int64),
                     ini([5, 3, 3], np.int64), ax], [1, 1, 3, 3])
    xr = n("Slice", ["input", ini([3, 0, 3], np.int64),
                     ini([4, 3, 6], np.int64), ax], [1, 1, 3, 3])
    m = n("Max", [xl, xr], [1, 1, 3, 3])

    palx = ini(np.array([0, 99, 99, 99, 99, 99, 1, 99, 99, 99],
                        dtype=np.float32).reshape(1, 10, 1, 1), np.float32)
    eq = n("Equal", [m, palx], [1, 10, 3, 3], BOOL)
    nodes.append(helper.make_node(
        "Pad", [eq, ini([0, 0, 0, 0, 0, 0, 27, 27], np.int64)], ["output"]))

    graph = helper.make_graph(
        nodes, "task347_or",
        [helper.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])],
        initializer=inits, value_info=vinfo)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 7
    return model


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    g = np.asarray(g)
    for r in range(g.shape[0]):
        for c in range(g.shape[1]):
            x[0, g[r, c], r, c] = 1.0
    return x


def main():
    m = build()
    onnx.checker.check_model(m)
    import onnxruntime as ort
    sess = ort.InferenceSession(m.SerializeToString(),
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task347.json"))
    exs = t["train"] + t["test"] + t["arc-gen"]
    bad = [k for k, ex in enumerate(exs) if not np.array_equal(
        sess.run(None, {"input": onehot(ex["input"])})[0] > 0,
        onehot(ex["output"]) > 0)]
    print(f"exact: {len(exs)-len(bad)}/{len(exs)}", bad[:5] if bad else "")
    if bad:
        sys.exit(1)
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print({q: r[q] for q in ("cost", "points", "ready", "params", "memory")
           if q in r})
    onnx.save(m, "/tmp/ng/task347_or.onnx")


if __name__ == "__main__":
    main()
