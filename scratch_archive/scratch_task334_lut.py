"""task334 derive: mark color -> fixed 3x3 pattern (opset 14).

Rule (verified): 5x5 grid of marks in a single color c in {1,2,3}; output is
a fixed full-row+full-col pattern of 5s per color (1->plus@(1,1), 2->T@(0,1),
3->L@(2,2)). Pure LUT on the color.

Net: presence = ReduceMax over the FREE `input` (axes 2,3) -> (1,10,1,1);
Slice ch1:4; ConvTranspose with the three 3x3 patterns as kernels — the
presence one-hot SELECTS its pattern straight into (1,1,3,3). Equal against
[0,...,1@ch5,...] (grid-exact palette-0) -> bool -> Pad. 4 ops + Pad,
48 params, 178 B.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

F32 = TensorProto.FLOAT
I64 = TensorProto.INT64
BOOL = TensorProto.BOOL

PATTERNS = {
    1: [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
    2: [[1, 1, 1], [0, 1, 0], [0, 1, 0]],
    3: [[0, 0, 1], [0, 0, 1], [1, 1, 1]],
}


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

    pres = n("ReduceMax", ["input"], [1, 10, 1, 1], axes=[2, 3], keepdims=1)
    p3 = n("Slice", [pres, ini([1], np.int64), ini([4], np.int64),
                     ini([1], np.int64)], [1, 3, 1, 1])

    wk = np.stack([np.asarray(PATTERNS[c], np.float32) for c in (1, 2, 3)])
    pat = n("ConvTranspose", [p3, ini(wk.reshape(3, 1, 3, 3), np.float32)],
            [1, 1, 3, 3])

    palx = ini(np.array([0, 99, 99, 99, 99, 1, 99, 99, 99, 99],
                        dtype=np.float32).reshape(1, 10, 1, 1), np.float32)
    eq = n("Equal", [pat, palx], [1, 10, 3, 3], BOOL)
    nodes.append(helper.make_node(
        "Pad", [eq, ini([0, 0, 0, 0, 0, 0, 27, 27], np.int64)], ["output"]))

    graph = helper.make_graph(
        nodes, "task334_lut",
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
    t = json.load(open("neurogolf-2026/task334.json"))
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
    onnx.save(m, "/tmp/ng/task334_lut.onnx")


if __name__ == "__main__":
    main()
