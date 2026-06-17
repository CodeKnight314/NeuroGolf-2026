# task277 CC flood-fill: demote the MaxPool label-propagation chain f16 -> UINT8.
# This ORT has NO int8 Where kernel (only uint8), and uint8 can't hold the original
# NEGATIVE indices. So reframe to POSITIVE with a MONOTONIC encoding that preserves the
# EXACT component selection+order (hidden-safe on WALL):
#   pos_idx = 100 - linear_idx  (idx 0..99 -> 100..1, all uint8). MaxPool propagates MAX,
#   so each component's representative = max pos = 100 - (its SMALLEST index) -- identical
#   to the original (neg_idx + MaxPool + Neg gave smallest-index reps). max-pos <-> min-idx
#   is strictly monotonic, so ReduceMin->ReduceMAX picks the SAME components in the SAME
#   order for ANY number of components. Sentinels (non-mask / pad / suppression) -> 0
#   (loses every MaxPool/ReduceMax). The Neg node is dropped (nlabels_5 IS the positive
#   label). All ops uint8-supported: Where/Pad/MaxPool/ReduceMax/Equal/Cast. Function
#   byte-identical; saves ~2200B (nlabels/pad/pooled/sup f16->u8 + the dropped Neg plane).
import os, sys, json
import numpy as np
import onnx
from onnx import TensorProto as T, numpy_helper

SRC = "work/best/task277.onnx"
OUT = "/tmp/ng/task277_u8.onnx"


def build():
    m = onnx.load(SRC)
    g = m.graph
    # 1) inits: neg_idx(0..-99 f16) -> pos_idx(1..100 u8) = 100 + neg_idx ; NEG_BIG/BIG -> 0 u8
    for i, init in enumerate(g.initializer):
        if init.name == "neg_idx":
            a = (100 + numpy_helper.to_array(init)).astype(np.uint8)  # -99..0 -> 1..100
            g.initializer[i].CopyFrom(numpy_helper.from_array(a, init.name))
            print(f"  neg_idx -> uint8 pos (min {a.min()} max {a.max()})")
        elif init.name in ("NEG_BIG", "BIG"):
            a = np.array(0, np.uint8).reshape(numpy_helper.to_array(init).shape)
            g.initializer[i].CopyFrom(numpy_helper.from_array(a, init.name))
            print(f"  {init.name} -> uint8 0 (loses every MaxPool/ReduceMax)")
    # 2) drop the Neg (labels = Neg(nlabels_5)); rewire 'labels' consumers -> 'nlabels_5'
    neg_in = None
    keep = []
    for nd in g.node:
        if nd.op_type == "Neg" and nd.output and nd.output[0] == "labels":
            neg_in = nd.input[0]  # 'nlabels_5'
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
    # 3) ReduceMin -> ReduceMax (min-index <-> max-pos; same selection on monotonic remap)
    rm = 0
    for nd in g.node:
        if nd.op_type == "ReduceMin":
            nd.op_type = "ReduceMax"; rm += 1
    print(f"  ReduceMin -> ReduceMax x{rm}")
    # 4) drop stale value_info; re-infer so uint8 propagates from the inits through the chain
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
    t = json.load(open("neurogolf-2026/task277.json"))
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
