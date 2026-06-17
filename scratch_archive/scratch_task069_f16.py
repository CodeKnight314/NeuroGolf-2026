"""task069 f16 dtype golf (was 20190): the dynamic-conv template-stamp net carries
ONLY small-integer values everywhere — footprint counts <=~50 (f16 exact to 2048),
stamp/template one-hots in {0,1}, recolor outputs {0,1}. So the entire pipeline is
f16-safe (Equal stays exact). golfsearch's auto-fp16 couldn't reach this because the
Conv/ConvTranspose WEIGHTS are dynamic runtime tensors (F, T), not initializers.

The only forced f32 plane is the input crop (Slice of the f32 `input`); cast it to
f16 immediately so the three big [1,10,10,10] planes (T, S, full) + the 19x19
correlation (C, pkf) all halve. 20190 -> ~14.3K.

Rule unchanged from scratch_task069_corr.py: stamp template onto each 8-footprint,
erase original. Verified 264/264.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

I64 = TensorProto.INT64
F32 = TensorProto.FLOAT
F16 = TensorProto.FLOAT16
BOOL = TensorProto.BOOL


def _ini(name, arr, dtype=None):
    arr = np.asarray(arr)
    if dtype is not None:
        arr = arr.astype(dtype)
    if arr.dtype == np.float16:
        tp = F16
    elif arr.dtype == np.float32:
        tp = F32
    else:
        tp = I64
    return helper.make_tensor(name, tp, arr.shape, arr.flatten().tolist())


def build():
    nodes, inits, vinfo = [], [], []

    def vi(name, shape, tp=F16):
        vinfo.append(helper.make_tensor_value_info(name, tp, shape))

    # 1) crop the live 10x10 region (f32 from the f32 input), cast to f16 at once
    inits += [_ini("st", [0, 0], np.int64), _ini("en", [10, 10], np.int64),
              _ini("axhw", [2, 3], np.int64)]
    nodes.append(helper.make_node("Slice", ["input", "st", "en", "axhw"], ["xc32"]))
    vi("xc32", [1, 10, 10, 10], F32)
    nodes.append(helper.make_node("Cast", ["xc32"], ["xc"], to=F16))
    vi("xc", [1, 10, 10, 10])

    # 2) footprint F = sum of non-0 non-8 channels (one 1x1 conv), f16
    wf = np.zeros((1, 10, 1, 1), np.float16)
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

    # 4) footprint size scalar
    nodes.append(helper.make_node("ReduceSum", ["F"], ["N"], keepdims=1))
    vi("N", [1, 1, 1, 1])

    # 5) cross-correlation: footprint is the dynamic conv kernel
    nodes.append(helper.make_node("Conv", ["M", "F"], ["C"], pads=[9, 9, 9, 9]))
    vi("C", [1, 1, 19, 19])

    # 6) exact-fit offsets (f16 Equal exact: counts are small integers)
    nodes.append(helper.make_node("Equal", ["C", "N"], ["pk"]))
    vi("pk", [1, 1, 19, 19], BOOL)
    nodes.append(helper.make_node("Cast", ["pk"], ["pkf"], to=F16))
    vi("pkf", [1, 1, 19, 19])

    # 7) template one-hot values; stamp all copies in one ConvTranspose
    nodes.append(helper.make_node("Mul", ["xc", "F"], ["T"]))
    vi("T", [1, 10, 10, 10])
    nodes.append(helper.make_node("ConvTranspose", ["pkf", "T"], ["S"],
                                  pads=[9, 9, 9, 9]))
    vi("S", [1, 10, 10, 10])

    # 8) background channel: out0 = 1 - sum_{v>=1} S_v
    wo = np.zeros((10, 10, 1, 1), np.float16)
    for v in range(1, 10):
        wo[v, v] = 1.0
        wo[0, v] = -1.0
    bo = np.zeros(10, np.float16)
    bo[0] = 1.0
    inits += [_ini("wo", wo), _ini("bo", bo)]
    nodes.append(helper.make_node("Conv", ["S", "wo", "bo"], ["full"]))
    vi("full", [1, 10, 10, 10])

    # 9) pad back to 30x30 straight into `output` (free final node)
    inits.append(_ini("pads", [0, 0, 0, 0, 0, 0, 20, 20], np.int64))
    nodes.append(helper.make_node("Pad", ["full", "pads"], ["output"]))

    graph = helper.make_graph(
        nodes, "task069_f16",
        [helper.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", F16, [1, 10, 30, 30])],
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
    onnx.save(m, "/tmp/ng/task069_f16.onnx")

    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task069_f16.onnx",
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
