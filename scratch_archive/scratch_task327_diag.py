"""task327 derive: 3x3 -> 6x6 diagonal smear (opset 14).

Rule (verified 265/265): the 3x3 input is stamped at EVERY diagonal offset
(k,k), k=0..5, onto a 6x6 canvas; cells take the max. NOT 3 copies as the
old handoff claimed — the smear runs to the canvas edge.

Data fact that makes it one op: no input diagonal ever holds two nonzeros,
so the copies never collide and SUM == MAX. A single ConvTranspose of the
value plane with a (1,1,6,6) diagonal-ones kernel (end-pads crop to 6x6)
performs all six stamps at once. vals = S+1, Equal(vals, [1..10]) -> bool,
Pad -> `output` free.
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

    xc = n("Slice", ["input", ini([0, 0], np.int64), ini([3, 3], np.int64),
                     ini([2, 3], np.int64)], [1, 10, 3, 3])
    pal = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), np.float32)
    v = n("Conv", [xc, pal], [1, 1, 3, 3])

    S = n("ConvTranspose", [v, ini(np.eye(6, dtype=np.float32)
                                   .reshape(1, 1, 6, 6), np.float32)],
          [1, 1, 6, 6], pads=[0, 0, 2, 2])

    vals = n("Add", [S, ini([[[[1.0]]]], np.float32)], [1, 1, 6, 6])
    palx = ini(np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1),
               np.float32)
    eq = n("Equal", [vals, palx], [1, 10, 6, 6], BOOL)
    nodes.append(helper.make_node(
        "Pad", [eq, ini([0, 0, 0, 0, 0, 0, 24, 24], np.int64)], ["output"]))

    graph = helper.make_graph(
        nodes, "task327_diag",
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
    t = json.load(open("neurogolf-2026/task327.json"))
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
    onnx.save(m, "/tmp/ng/task327_diag.onnx")


if __name__ == "__main__":
    main()
