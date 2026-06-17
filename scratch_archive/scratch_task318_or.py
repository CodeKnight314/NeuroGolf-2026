"""task318 derive: OR of top/bottom halves -> 3s (opset 14).

Rule (verified 267/267): 9x4 input, top 4 rows marks in 1, bottom 4 rows
(below the 4s divider) marks in 2; output = 3 where EITHER half is marked.
(The old dossier said AND — the data says OR.)

Net: Slice ch1 rows 0:4 and ch2 rows 5:9 (one-hot planes already binary),
Max = OR, Equal vs [0,...,1@ch3,...] (grid-exact palette-0), Pad.
33 params, 352 B, cost 385 (peer floor 430).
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
    xt = n("Slice", ["input", ini([1, 0, 0], np.int64),
                     ini([2, 4, 4], np.int64), ax], [1, 1, 4, 4])
    xb = n("Slice", ["input", ini([2, 5, 0], np.int64),
                     ini([3, 9, 4], np.int64), ax], [1, 1, 4, 4])
    m = n("Max", [xt, xb], [1, 1, 4, 4])
    palx = ini(np.array([0, 99, 99, 1, 99, 99, 99, 99, 99, 99],
                        dtype=np.float32).reshape(1, 10, 1, 1), np.float32)
    eq = n("Equal", [m, palx], [1, 10, 4, 4], BOOL)
    nodes.append(helper.make_node(
        "Pad", [eq, ini([0, 0, 0, 0, 0, 0, 26, 26], np.int64)], ["output"]))

    graph = helper.make_graph(
        nodes, "task318_or",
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
    t = json.load(open("neurogolf-2026/task318.json"))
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
    onnx.save(m, "/tmp/ng/task318_or.onnx")


if __name__ == "__main__":
    main()
