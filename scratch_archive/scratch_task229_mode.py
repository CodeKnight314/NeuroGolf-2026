"""task229 derive: keep the mode color, recolor the rest to 5 (opset 14).

Rule (verified 267/267): 3x3 grids, palette 1-9 (never 0/5), unique mode.
Counts come from ReduceSum over the FREE `input` tensor (outside-grid is
all-zero so full-canvas counts == grid counts); the mode becomes a scalar
value via Equal(counts,max)·palette; per-cell match in value space; output
is the bool Equal(vals, palette) -> Pad tail (task131 trick).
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

    palp1 = ini(np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1),
                np.float32)
    six = ini([[[[6.0]]]], np.float32)

    counts = n("ReduceSum", ["input", ini([2, 3], np.int64)], [1, 10, 1, 1],
               keepdims=1)
    mx = n("ReduceMax", [counts], [1, 1, 1, 1], axes=[1], keepdims=1)
    iseq = n("Equal", [counts, mx], [1, 10, 1, 1], BOOL)
    isf = n("Cast", [iseq], [1, 10, 1, 1], to=F32)
    mv = n("Mul", [isf, palp1], [1, 10, 1, 1])
    m = n("ReduceSum", [mv, ini([1], np.int64)], [1, 1, 1, 1], keepdims=1)

    xc = n("Slice", ["input", ini([0, 0], np.int64), ini([3, 3], np.int64),
                     ini([2, 3], np.int64)], [1, 10, 3, 3])
    v = n("Conv", [xc, palp1], [1, 1, 3, 3])          # cell values + 1
    d = n("Equal", [v, m], [1, 1, 3, 3], BOOL)
    df = n("Cast", [d], [1, 1, 3, 3], to=F32)
    t1 = n("Sub", [m, six], [1, 1, 1, 1])
    t2 = n("Mul", [df, t1], [1, 1, 3, 3])
    vals = n("Add", [t2, six], [1, 1, 3, 3])           # mode cells m, rest 6
    eq = n("Equal", [vals, palp1], [1, 10, 3, 3], BOOL)
    nodes.append(helper.make_node(
        "Pad", [eq, ini([0, 0, 0, 0, 0, 0, 27, 27], np.int64)], ["output"]))

    graph = helper.make_graph(
        nodes, "task229_mode",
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
    t = json.load(open("neurogolf-2026/task229.json"))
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
    onnx.save(m, "/tmp/ng/task229_mode.onnx")


if __name__ == "__main__":
    main()
