"""task271 golf (was 28991). 9x9 -> 3x3: select the 3x3 window that is a COMPLETE block
(all 9 cells non-background, v4=8.5 filter) with the MAX count of color-1 cells; output that block.

LEVER (crop-rightsize / dead-data elimination, BYTE-IDENTICAL on all inputs). The net computes its
whole scoring Conv chain over the full 30x30 frame -- v9,v10 [1,1,30,30] (3600 ea), v11,v12,v15,v16,v17
[1,1,28,28] (3136 ea), v13 [1,1,28,28] -- then crops to 7x7 via Gather(v5=[0..6]). But the grid is
ALWAYS 9x9; rows/cols 9..29 are background, so every 3x3 window touching them has non-bg count 0 and
can NEVER be the argmax (v13 requires count==9). So the 30x30 computation is dead data on every input.

FIX: Slice(input -> [1,10,9,9]) once at the front; route BOTH the scoring Convs (v9,v10) AND the
block-extraction Gather (v29) through it. Downstream becomes 9x9 -> 7x7 automatically; v5=[0..6] is now
an identity gather (still valid). v29 shrinks [1,10,3,30]->[1,10,3,9]. Everything else byte-identical.
Indices v6/v8 index the 7x7 grid AFTER the (now-identity) v5 gather, so they are unchanged.
~28991 -> ~7000. Not an overfit: the crop is independent of input content (grid is fixed 9x9).
"""
import json, os, sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SRC = "work/best/task271.onnx"


def build():
    m = onnx.load(SRC)
    g = m.graph
    # --- Slice initializers (opset 10 Slice = input-based) ---
    g.initializer.append(numpy_helper.from_array(np.array([0, 0], np.int64), "crop_starts"))
    g.initializer.append(numpy_helper.from_array(np.array([9, 9], np.int64), "crop_ends"))
    g.initializer.append(numpy_helper.from_array(np.array([2, 3], np.int64), "crop_axes"))
    slice_node = helper.make_node("Slice",
                                  ["input", "crop_starts", "crop_ends", "crop_axes"],
                                  ["input_crop"])
    g.node.insert(0, slice_node)
    # --- route the scoring Convs and the extraction Gather through the crop ---
    for nd in g.node:
        if nd.output and nd.output[0] in ("v9", "v10"):   # Conv(input, v0/v1)
            nd.input[0] = "input_crop"
        if nd.output and nd.output[0] == "v29":           # Gather(input, v27, axis=2)
            nd.input[0] = "input_crop"
    # --- recompute all intermediate shapes (clear stale value_info, re-infer) ---
    del g.value_info[:]
    m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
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
    onnx.checker.check_model(m, full_check=True)
    os.makedirs("/tmp/ng", exist_ok=True)
    out = "/tmp/ng/task271_crop.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task271.json"))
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
