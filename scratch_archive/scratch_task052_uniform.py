"""task052 derive: uniform rows -> 5s, others -> 0s (opset 14).

Rule (verified 267/267): 3x3 grids; a row whose 3 cells share one color maps
to [5,5,5], every other row to [0,0,0].

Net: row uniformity via the Cauchy-Schwarz equality 3*sum(v^2) == (sum v)^2,
true iff all three values are equal. Both row sums come from Convs reading the
FREE `input` tensor with (1,10,1,3) palette-weighted kernels and stride 28 in W
(only column 0 fits, so the output is already (1,1,30,1)). Crop to 3 rows,
Equal marks uniform rows, vals = iseq+1 in {1,2}, and the bool
Equal(vals, palette[1,...,2@5,...]) -> Pad tail writes `output` for free.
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

    pal = np.arange(10, dtype=np.float32)
    w1 = ini(np.tile(pal.reshape(1, 10, 1, 1), (1, 1, 1, 3)), np.float32)
    w2 = ini(np.tile((3.0 * pal * pal).reshape(1, 10, 1, 1), (1, 1, 1, 3)),
             np.float32)

    # per-row sum(v) and 3*sum(v^2) over the first 3 columns, straight off input
    s1 = n("Conv", ["input", w1], [1, 1, 30, 1], strides=[1, 28])
    s2 = n("Conv", ["input", w2], [1, 1, 30, 1], strides=[1, 28])

    st, en, ax = ini([0], np.int64), ini([3], np.int64), ini([2], np.int64)
    s1c = n("Slice", [s1, st, en, ax], [1, 1, 3, 1])
    s2c = n("Slice", [s2, st, en, ax], [1, 1, 3, 1])

    sq = n("Mul", [s1c, s1c], [1, 1, 3, 1])
    iseq = n("Equal", [s2c, sq], [1, 1, 3, 1], BOOL)
    isf = n("Cast", [iseq], [1, 1, 3, 1], to=F32)

    # vals: uniform row -> 2, other row -> 1, broadcast across 3 columns
    row1 = ini(np.ones((1, 1, 1, 3)), np.float32)
    vals = n("Add", [isf, row1], [1, 1, 3, 3])

    palx = ini(np.array([1, 99, 99, 99, 99, 2, 99, 99, 99, 99],
                        dtype=np.float32).reshape(1, 10, 1, 1), np.float32)
    eq = n("Equal", [vals, palx], [1, 10, 3, 3], BOOL)
    nodes.append(helper.make_node(
        "Pad", [eq, ini([0, 0, 0, 0, 0, 0, 27, 27], np.int64)], ["output"]))

    graph = helper.make_graph(
        nodes, "task052_uniform",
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
    t = json.load(open("neurogolf-2026/task052.json"))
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
    onnx.save(m, "/tmp/ng/task052_uniform.onnx")


if __name__ == "__main__":
    main()
