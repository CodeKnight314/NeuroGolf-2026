# task277 CC flood-fill: demote the MaxPool label-propagation chain f16 -> INT8.
# FIXED 10x10 -> linear indices 0..99, neg_idx 0..-99. The net used giant sentinels
# NEG_BIG=-999 / BIG=+999 (need f16). On a fixed 10x10 the real propagation values are
# -99..0 and post-Neg labels 0..100, so NEG_BIG=-100 / BIG=+101 are BYTE-EQUIVALENT
# sentinels (still strictly beyond every real value -> identical MaxPool/ReduceMin outcome)
# AND keep the whole chain inside int8 [-128,127]. neg_idx/NEG_BIG/BIG -> int8, clear
# value_info, re-infer: int8 propagates through Where/Pad/MaxPool/Neg/ReduceMin/Equal.
# Saves nlabels(6)+pad(5)+pooled(5)+labels+sup1/2 f16->int8 (~2100B). Function byte-identical.
import os, sys, json
import numpy as np
import onnx
from onnx import TensorProto as T, numpy_helper

SRC = "work/best/task277.onnx"
OUT = "/tmp/ng/task277_int8.onnx"
# int8 sentinels: strictly beyond the real value ranges on a fixed 10x10 grid.
NEW_VALS = {"neg_idx": None,           # keep values, just retype to int8
            "NEG_BIG": np.int8(-100),  # < -99 (all propagation values) -> loses every MaxPool
            "BIG":     np.int8(101)}   # > 100 (post-Neg labels) -> loses every ReduceMin


def build():
    m = onnx.load(SRC)
    g = m.graph
    for i, init in enumerate(g.initializer):
        if init.name in NEW_VALS:
            if init.name == "neg_idx":
                a = numpy_helper.to_array(init).astype(np.int8)  # 0..-99 exact
            else:
                a = np.array(NEW_VALS[init.name], np.int8).reshape(
                    numpy_helper.to_array(init).shape)
            g.initializer[i].CopyFrom(numpy_helper.from_array(a, init.name))
            print(f"  retyped {init.name} -> int8 (sample {a.flatten()[:3].tolist()})")
    # int8 must propagate; drop stale value_info and re-infer dtypes from the int8 inits.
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
