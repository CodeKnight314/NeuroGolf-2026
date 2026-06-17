"""task247 derive: max-count colors as ordered columns (opset 14).

Rule (verified 269/269): colors whose cell count equals the max M win;
output = the winners as columns ordered left-to-right by position, M rows.
Winners share the same count, so centroid order == column-index-sum order
(no Div). No position ties in data; M <= 9, W <= 3.

Net: prof = ReduceSum(`input`, rows) -> (1,10,1,30); counts and positions
(MatMul with iota) come off it; winners = Equal(counts, max); rank_c =
sum_d win_d * [pos_d < pos_c] via a broadcast Less in (channel x width)
dims — (1,9,1,1) vs (1,1,1,9) -> (1,9,1,9), no transpose machinery.
Column one-hot Equal(rank, iota3), row mask Less(iota9, M), all And'ed
(bool, 1 B/elt) into (1,9,9,3); one Pad adds ch0 and the canvas.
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

    prof = n("ReduceSum", ["input", ini([2], np.int64)], [1, 10, 1, 30],
             keepdims=1)
    counts = n("ReduceSum", [prof, ini([3], np.int64)], [1, 10, 1, 1],
               keepdims=1)
    pos = n("MatMul", [prof, ini(np.arange(30, dtype=np.float32)
                                 .reshape(30, 1), np.float32)], [1, 10, 1, 1])

    st, en, ax = (ini([1], np.int64), ini([10], np.int64), ini([1], np.int64))
    c9 = n("Slice", [counts, st, en, ax], [1, 9, 1, 1])
    p9 = n("Slice", [pos, st, en, ax], [1, 9, 1, 1])

    M = n("ReduceMax", [c9], [1, 1, 1, 1], axes=[1], keepdims=1)
    win = n("Equal", [c9, M], [1, 9, 1, 1], BOOL)
    winrow = n("Reshape", [win, ini([1, 1, 1, 9], np.int64)], [1, 1, 1, 9],
               BOOL)
    posB = n("Reshape", [p9, ini([1, 1, 1, 9], np.int64)], [1, 1, 1, 9])

    Lm = n("Less", [posB, p9], [1, 9, 1, 9], BOOL)
    Lw = n("And", [Lm, winrow], [1, 9, 1, 9], BOOL)
    Lf = n("Cast", [Lw], [1, 9, 1, 9], to=F32)
    rank = n("ReduceSum", [Lf, ini([3], np.int64)], [1, 9, 1, 1], keepdims=1)

    coleq = n("Equal", [rank, ini(np.arange(3, dtype=np.float32)
                                  .reshape(1, 1, 1, 3), np.float32)],
              [1, 9, 1, 3], BOOL)
    colwin = n("And", [coleq, win], [1, 9, 1, 3], BOOL)
    rowless = n("Less", [ini(np.arange(9, dtype=np.float32)
                             .reshape(1, 1, 9, 1), np.float32), M],
                [1, 1, 9, 1], BOOL)
    fin = n("And", [colwin, rowless], [1, 9, 9, 3], BOOL)
    nodes.append(helper.make_node(
        "Pad", [fin, ini([0, 1, 0, 0, 0, 0, 21, 27], np.int64)], ["output"]))

    graph = helper.make_graph(
        nodes, "task247_rank",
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
    t = json.load(open("neurogolf-2026/task247.json"))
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
    onnx.save(m, "/tmp/ng/task247_rank.onnx")


if __name__ == "__main__":
    main()
