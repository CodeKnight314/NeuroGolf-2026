"""task235 derive: classify three 4x4 panels -> color rows (opset 14).

Rule (verified): 4x14 grid = three 4x4 panels of 5s at cols 0/5/10; each of
the 4 possible patterns maps bijectively to a color {2,8,3,4}; output row i =
panel i's color repeated 3x.

Net: the 4 patterns are separable in a 3x2 window (rows 0-2, cols 0-1), and
integer weights [[9,0],[-1,-4],[0,-2]] on ch5 make the window sum EQUAL the
color. One Conv on the FREE `input` with strides [28,5] reads all three
panels at once -> (1,1,1,6); Slice 3, Reshape to a column, broadcast-Add to
3x3, Equal(palette) -> bool -> Pad. 88 params, 174 B.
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

    # ch5 window weights: sum over lit cells == panel color (integer solve)
    wk = np.zeros((1, 10, 3, 2), np.float32)
    wk[0, 5] = [[9.0, 0.0], [-1.0, -4.0], [0.0, -2.0]]
    s = n("Conv", ["input", ini(wk, np.float32)], [1, 1, 1, 6],
          strides=[28, 5])

    sc = n("Slice", [s, ini([0], np.int64), ini([3], np.int64),
                     ini([3], np.int64)], [1, 1, 1, 3])
    vals = n("Reshape", [sc, ini([1, 1, 3, 1], np.int64)], [1, 1, 3, 1])
    v3 = n("Add", [vals, ini(np.zeros((1, 1, 1, 3)), np.float32)],
           [1, 1, 3, 3])

    palx = ini(np.array([99, 99, 2, 3, 4, 99, 99, 99, 8, 99],
                        dtype=np.float32).reshape(1, 10, 1, 1), np.float32)
    eq = n("Equal", [v3, palx], [1, 10, 3, 3], BOOL)
    nodes.append(helper.make_node(
        "Pad", [eq, ini([0, 0, 0, 0, 0, 0, 27, 27], np.int64)], ["output"]))

    graph = helper.make_graph(
        nodes, "task235_panels",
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
    t = json.load(open("neurogolf-2026/task235.json"))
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
    onnx.save(m, "/tmp/ng/task235_panels.onnx")


if __name__ == "__main__":
    main()
