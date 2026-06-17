# task296 re-onehot tail collapse + eq_f f32->f16.
# FIXED 5x7 (grid in top-left of 30x30; corners sliced as [1,10,3,3]). Rule: dominant color
# (ArgMax over channels) of each of 4 corner regions; per cell take Max across the 4 corner
# color planes; re-onehot that color and Pad to 30.
# The tail was maxv(f32) -> Cast int32 -> Sub(arange_i) -> Equal(0) -> Cast f32 -> Pad. maxv holds
# EXACT integer colors 0..9, so re-onehot = Equal(maxv, arange_f[0..9]) DIRECTLY -> drops the
# int32 diff plane (360) + max_i Cast; and the Pad operand goes f32->f16 (360->180; opset-10 Pad
# accepts f16, probe-confirmed; bool is rejected). Corner f32 slices (input-reader floor) untouched.
# Function byte-identical -> hidden-safe.
import os, sys, json
import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

SRC = "work/best/task296.onnx"
OUT = "/tmp/ng/task296_retail.onnx"


def build():
    m = onnx.load(SRC)
    g = m.graph
    # opset 10 has NO float Equal (added opset 11), so keep the int32 path but skip the Sub:
    # Equal(max_i, arange_i) == (max_i - arange_i == 0). Drops diff_i (int32 360) + zero_i.
    new = []
    for nd in g.node:
        out = nd.output[0]
        if out == "diff_i":         # drop Sub(max_i, arange_i)
            continue
        if out == "eq_bool":        # Equal(diff_i,zero) -> Equal(max_i, arange_i) directly
            new.append(helper.make_node("Equal", ["max_i", "arange_i"], ["eq_bool"]))
            continue
        if out == "eq_f":           # Pad operand f32 -> f16 (opset-10 Pad accepts f16)
            new.append(helper.make_node("Cast", ["eq_bool"], ["eq_f"], to=T.FLOAT16))
            continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)
    # drop now-dead initializer zero_i (grader counts ALL inits as params)
    keep = [init for init in g.initializer if init.name != "zero_i"]
    g.ClearField("initializer")
    g.initializer.extend(keep)
    # Pad now emits f16; declare the (free) output f16 to match (non-f32 outputs are fine --
    # they're thresholded >0 by the grader, like bool-output nets).
    g.output[0].type.tensor_type.elem_type = T.FLOAT16
    # clear value_info (empty originally) and re-infer so eq_f is typed f16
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
    t = json.load(open("neurogolf-2026/task296.json"))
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
