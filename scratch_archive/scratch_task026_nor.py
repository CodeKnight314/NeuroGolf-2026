"""task026 derive: NOR of two halves -> 8s (opset 14).

Rule (verified 268/268): 5x7 input, halves at cols 0-2 / 4-6 (divider col 3
of 1s), cells in {0,9}; output[r,c] = 8 iff BOTH halves are 0 at (r,c).

Net: the one-hot ch0 planes ARE the zero-masks — Slice ch0-left and
ch0-right, Mul = AND, Equal against palette [0,...,1@ch8,...] (grid-exact
palette-0), Pad. 4 ops + Pad, 33 params, 330 B. Cost 363 (peer floor 510).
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
    l0 = n("Slice", ["input", ini([0, 0, 0], np.int64),
                     ini([1, 5, 3], np.int64), ax], [1, 1, 5, 3])
    r0 = n("Slice", ["input", ini([0, 0, 4], np.int64),
                     ini([1, 5, 7], np.int64), ax], [1, 1, 5, 3])
    m = n("Mul", [l0, r0], [1, 1, 5, 3])
    palx = ini(np.array([0, 99, 99, 99, 99, 99, 99, 99, 1, 99],
                        dtype=np.float32).reshape(1, 10, 1, 1), np.float32)
    eq = n("Equal", [m, palx], [1, 10, 5, 3], BOOL)
    nodes.append(helper.make_node(
        "Pad", [eq, ini([0, 0, 0, 0, 0, 0, 25, 27], np.int64)], ["output"]))

    graph = helper.make_graph(
        nodes, "task026_nor",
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
    t = json.load(open("neurogolf-2026/task026.json"))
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
    onnx.save(m, "/tmp/ng/task026_nor.onnx")


if __name__ == "__main__":
    main()
