# task330 CC flood-fill + size-histogram: demote the MaxPool label-propagation chain
# f16 -> UINT8 via the same monotonic positive reframe as scratch_task277_u8.py.
# FIXED 10x10. Chain: mask -> Where(mask, NEG_IDX10(0..-99), NEG_BIG(-100)) -> 4x MaxPool
# (3x3, implicit pad) -> Neg -> labels(min-index per component) -> Cast i64 -> ScatterND
# histogram (HIST_INIT f32) -> Gather count -> Equal(count,6) -> recolor -> Pad -> Equal palette.
#
# REFRAME: pos_idx = 100 + NEG_IDX10 (0..-99 -> 100..1, uint8). MaxPool propagates MAX pos =
# 100 - (component min index) = a UNIQUE label per component (strict-monotonic bijection of the
# original min-index labels). NEG_BIG -> 0 (loses every MaxPool; u8 MaxPool pads borders with 0
# too -> identical). DROP Neg (nlabels_4 IS the positive label) -> rewire 'labels' -> 'nlabels_4'.
# KEY: the histogram count = ScatterND-sum at hist[label] = COMPONENT SIZE, which is INVARIANT
# to the label VALUE (only needs unique valid indices in [0,100] = HIST_INIT[101]). pos-labels
# are 1..100 (mask) / 0 (non-mask, mask10=0 there so it adds 0 to hist[0]) -> all valid, counts
# byte-identical. So the recolor/output is unchanged. Function byte-identical -> hidden-safe (WALL?).
# Saves nlabels x5 + pooled x4 + labels f16->u8 (~2000B). The f32 histogram tail is untouched.
import os, sys, json
import numpy as np
import onnx
from onnx import TensorProto as T, numpy_helper

SRC = "work/best/task330.onnx"
OUT = "/tmp/ng/task330_u8.onnx"


def build():
    m = onnx.load(SRC)
    g = m.graph
    for i, init in enumerate(g.initializer):
        if init.name == "NEG_IDX10":
            a = (100 + numpy_helper.to_array(init)).astype(np.uint8)  # -99..0 -> 1..100
            g.initializer[i].CopyFrom(numpy_helper.from_array(a, init.name))
            print(f"  NEG_IDX10 -> uint8 pos (min {a.min()} max {a.max()})")
        elif init.name == "NEG_BIG":
            a = np.array(0, np.uint8).reshape(numpy_helper.to_array(init).shape)
            g.initializer[i].CopyFrom(numpy_helper.from_array(a, init.name))
            print("  NEG_BIG -> uint8 0")
    # drop Neg(->labels); rewire 'labels' consumers -> the Neg input ('nlabels_4')
    neg_in = None
    keep = []
    for nd in g.node:
        if nd.op_type == "Neg" and nd.output and nd.output[0] == "labels":
            neg_in = nd.input[0]
            continue
        keep.append(nd)
    assert neg_in is not None, "Neg(->labels) not found"
    g.ClearField("node"); g.node.extend(keep)
    rer = 0
    for nd in g.node:
        for j, inp in enumerate(nd.input):
            if inp == "labels":
                nd.input[j] = neg_in; rer += 1
    print(f"  dropped Neg; rewired {rer} 'labels' consumers -> '{neg_in}'")
    g.ClearField("value_info")
    m = onnx.shape_inference.infer_shapes(m)
    onnx.checker.check_model(m)
    return m


def onehot(grid):
    a = np.asarray(grid); H, W = a.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(min(H, 30)):
        for c in range(min(W, 30)):
            x[0, a[r, c], r, c] = 1.0
    return x


def main():
    m = build()
    os.makedirs("/tmp/ng", exist_ok=True)
    onnx.save(m, OUT)
    import onnxruntime as ort
    sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task330.json"))
    exs = t["train"] + t["test"] + t.get("arc-gen", [])
    bad = ev = 0
    for k, ex in enumerate(exs):
        gi = np.asarray(ex["input"]); go = np.asarray(ex["output"])
        if max(gi.shape) > 30 or max(go.shape) > 30:
            continue
        ev += 1
        y = sess.run(None, {"input": onehot(gi)})[0]
        if not np.array_equal(y > 0, onehot(go) > 0):
            bad += 1
            if bad <= 3:
                print("MISMATCH ex", k, gi.shape, "->", go.shape)
    print(f"onnxruntime exact: {ev - bad}/{ev} ({len(exs)} total)")
    if bad:
        sys.exit(1)
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory") if k in r})


if __name__ == "__main__":
    main()
