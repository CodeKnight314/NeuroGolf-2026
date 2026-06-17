"""task069 derive: template-stamp via dynamic-weight correlation (opset 14).

Rule (verified 264/264 in numpy BEFORE building): grid 10x10 holds one template
(connected non-0 non-8 shape) and K copies of its FOOTPRINT drawn in 8s. Output:
stamp the template onto every 8-copy (footprint-aligned), erase the original.

Net: F = footprint (1x1 Conv over channels); C = Conv(M8, W=F, pads=9) is the
cross-correlation of the 8-mask with the footprint (the template IS the kernel —
dynamic Conv weight); peaks = Equal(C, sum(F)) marks exact-fit offsets;
S = ConvTranspose(peaks, W=template, pads=9) stamps every copy in one op at
exactly 10x10; a 1x1 Conv + bias rebuilds channel 0; Pad -> `output` is free.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

I64 = TensorProto.INT64
F32 = TensorProto.FLOAT


def _ini(name, arr, dtype=None):
    arr = np.asarray(arr)
    if dtype is not None:
        arr = arr.astype(dtype)
    return helper.make_tensor(name, F32 if arr.dtype == np.float32 else I64,
                              arr.shape, arr.flatten().tolist())


def build():
    nodes, inits, vinfo = [], [], []

    def vi(name, shape, tp=F32):
        vinfo.append(helper.make_tensor_value_info(name, tp, shape))

    # 1) crop the live 10x10 region
    inits += [_ini("st", [0, 0], np.int64), _ini("en", [10, 10], np.int64),
              _ini("axhw", [2, 3], np.int64)]
    nodes.append(helper.make_node("Slice", ["input", "st", "en", "axhw"], ["xc"]))
    vi("xc", [1, 10, 10, 10])

    # 2) footprint F = sum of non-0 non-8 channels (one 1x1 conv)
    wf = np.zeros((1, 10, 1, 1), np.float32)
    wf[0, 1:8] = 1.0
    wf[0, 9] = 1.0
    inits.append(_ini("wf", wf))
    nodes.append(helper.make_node("Conv", ["xc", "wf"], ["F"]))
    vi("F", [1, 1, 10, 10])

    # 3) 8-marker mask
    inits += [_ini("c8", [8], np.int64), _ini("c9", [9], np.int64),
              _ini("ax1", [1], np.int64)]
    nodes.append(helper.make_node("Slice", ["xc", "c8", "c9", "ax1"], ["M"]))
    vi("M", [1, 1, 10, 10])

    # 4) footprint size (scalar, keeps 4 dims for broadcast into Equal)
    nodes.append(helper.make_node("ReduceSum", ["F"], ["N"], keepdims=1))
    vi("N", [1, 1, 1, 1])

    # 5) cross-correlation: the footprint is the conv kernel (dynamic weight)
    nodes.append(helper.make_node("Conv", ["M", "F"], ["C"], pads=[9, 9, 9, 9]))
    vi("C", [1, 1, 19, 19])

    # 6) exact-fit offsets (float Equal is exact: small-integer floats)
    nodes.append(helper.make_node("Equal", ["C", "N"], ["pk"]))
    vi("pk", [1, 1, 19, 19], TensorProto.BOOL)
    nodes.append(helper.make_node("Cast", ["pk"], ["pkf"], to=F32))
    vi("pkf", [1, 1, 19, 19])

    # 7) template one-hot values; stamp all copies in one ConvTranspose
    nodes.append(helper.make_node("Mul", ["xc", "F"], ["T"]))
    vi("T", [1, 10, 10, 10])
    nodes.append(helper.make_node("ConvTranspose", ["pkf", "T"], ["S"],
                                  pads=[9, 9, 9, 9]))
    vi("S", [1, 10, 10, 10])

    # 8) background channel: out0 = 1 - sum_{v>=1} S_v (template never holds 0s)
    wo = np.zeros((10, 10, 1, 1), np.float32)
    for v in range(1, 10):
        wo[v, v] = 1.0
        wo[0, v] = -1.0
    bo = np.zeros(10, np.float32)
    bo[0] = 1.0
    inits += [_ini("wo", wo), _ini("bo", bo)]
    nodes.append(helper.make_node("Conv", ["S", "wo", "bo"], ["full"]))
    vi("full", [1, 10, 10, 10])

    # 9) pad back to 30x30 straight into `output` (memory-free final node)
    inits.append(_ini("pads", [0, 0, 0, 0, 0, 0, 20, 20], np.int64))
    nodes.append(helper.make_node("Pad", ["full", "pads"], ["output"]))

    graph = helper.make_graph(
        nodes, "task069_corr",
        [helper.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", F32, [1, 10, 30, 30])],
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
    onnx.save(m, "/tmp/ng/task069_corr.onnx")

    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task069_corr.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task069.json"))
    exs = t["train"] + t["test"] + t["arc-gen"]
    bad = 0
    for k, ex in enumerate(exs):
        y = sess.run(None, {"input": onehot(ex["input"])})[0]
        if not np.array_equal(y > 0, onehot(ex["output"]) > 0):
            bad += 1
            if bad <= 3:
                print("MISMATCH ex", k)
    print(f"onnxruntime exact: {len(exs) - bad}/{len(exs)}")
    if bad:
        sys.exit(1)

    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory")
           if k in r})


if __name__ == "__main__":
    main()
