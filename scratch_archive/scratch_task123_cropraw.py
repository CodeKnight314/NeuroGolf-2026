"""task123 golf (was 3083). Fixed 5x5 -> 10x10. Per-channel column-0 palette lookup:
choose color-set P5 vs P4 by a row/col-sum Max flag, Gather the chosen palette rows from the
one-hot column, then a level_map Gather expands directly to output (free).

LEVER (crop-rightsize / dead-data elimination, BYTE-IDENTICAL on all inputs). The current net
Slices column 0 as input_col0 = [1,10,30,1] f32 (1200B) -- all 30 rows. But the only consumers
are Gather(idx_p5) and Gather(idx_p4) whose indices are FIXED constants idx_p5=[0..4],
idx_p4=[0..3] -- they NEVER reference a row >= 5 regardless of input. So rows 5..29 of the slice
are dead data on EVERY possible input. Crop the Slice to rows 0..4 -> [1,10,5,1] (200B). This is
not an overfit: the gather indices are constants, so the cropped net computes the identical
function as the original on all inputs (incl. hidden). Saves ~1250B (input_col0 1200->200,
input_col0_u8 300->50). Everything else byte-identical.
"""
import json, os, sys
import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

SRC = "work/best/task123.onnx"


def build():
    m = onnx.load(SRC)
    g = m.graph
    # --- retarget the column-0 Slice to also crop rows 0..4 (axis 2) ---
    new = {
        "starts_col0": np.array([0, 0], np.int64),   # axis2 start 0, axis3 start 0
        "ends_col0":   np.array([5, 1], np.int64),   # axis2 end 5 (rows 0..4), axis3 end 1 (col 0)
        "axes_col0":   np.array([2, 3], np.int64),
    }
    keep = [it for it in g.initializer if it.name not in new]
    g.ClearField("initializer")
    g.initializer.extend(keep)
    for nm, arr in new.items():
        g.initializer.append(numpy_helper.from_array(arr, nm))
    # --- fix the two value_info shapes that shrank (30 -> 5 rows) ---
    for vi in g.value_info:
        if vi.name in ("input_col0", "input_col0_u8"):
            dims = vi.type.tensor_type.shape.dim
            dims[2].dim_value = 5     # rows: 30 -> 5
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
    onnx.checker.check_model(m)
    os.makedirs("/tmp/ng", exist_ok=True)
    out = "/tmp/ng/task123_cropraw.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task123.json"))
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
