"""task194 derive: 3x3 -> 6x6 rotation pinwheel (opset 14).

Rule (verified): output = [[G, rot270], [rot90, rot180]]. The bottom half is
rot180 of the top half, so after top = Concat(G, rot270) one both-axes
reverse Slice makes the bottom. rot270 = transpose + col-reverse.

Net: value plane, Transpose, reverse Slices, two Concats, grid-exact
Equal([0..9]), Pad. ~42 params, ~1116 B.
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

    vT = n("Transpose", [v], [1, 1, 3, 3], perm=[0, 1, 3, 2])
    st2, enm4, stm1 = (ini([2], np.int64), ini([-4], np.int64),
                       ini([-1], np.int64))
    r270 = n("Slice", [vT, st2, enm4, ini([3], np.int64), stm1], [1, 1, 3, 3])
    top = n("Concat", [v, r270], [1, 1, 3, 6], axis=3)
    bot = n("Slice", [top, ini([2, 5], np.int64), ini([-4, -7], np.int64),
                      ini([2, 3], np.int64), ini([-1, -1], np.int64)],
            [1, 1, 3, 6])
    full = n("Concat", [top, bot], [1, 1, 6, 6], axis=2)

    palx = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), np.float32)
    eq = n("Equal", [full, palx], [1, 10, 6, 6], BOOL)
    nodes.append(helper.make_node(
        "Pad", [eq, ini([0, 0, 0, 0, 0, 0, 24, 24], np.int64)], ["output"]))

    graph = helper.make_graph(
        nodes, "task194_pinwheel",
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
    t = json.load(open("neurogolf-2026/task194.json"))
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
    onnx.save(m, "/tmp/ng/task194_pinwheel.onnx")


if __name__ == "__main__":
    main()
