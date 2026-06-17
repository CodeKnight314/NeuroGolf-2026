"""task034 golf (was 39442). FIXED 9x9 grid; the net was cropped to 12x12 and uses a [1,4,59,59]
Conv kernel k6 (13924 params -- almost all of the cost) at pad 29.

LEVER (crop-rightsize + kernel-rightsize, BYTE-IDENTICAL on all inputs). Two observations:
1. The first Conv (k2, 3x3 pad1) on the 9x9 one-hot bleeds data at most to row/col 9 (t4[9] reads
   grid row 8; t4[10] reads only background). So t5=Relu(Conv) has support ONLY in rows/cols 0..9.
   Cropping the input to 10x10 (not 9x9!) preserves t5's FULL 0..9 support -> the final output is
   unchanged. (9x9 would drop the bleed row 9 and alter t7 -- hidden-unsafe on a WALL task.)
2. k6 is 59x59 (=2*30-1, a full-frame correlation kernel) but the input support is rows 0..9, and
   the real output lives in cells 0..8 (cell 9 is masked to 0 by the in-grid mask t8). So for output
   cells 0..8, only k6 rows/cols 21..38 ever multiply nonzero t5 (di = trow-i+29, trow in 0..9,
   i in 0..8 => di in 21..38). The other ~40 rows are dead. Slice k6 -> k6[:,:,20:39,20:39] (19x19,
   keeps all contributing rows 21..38) and Conv pad 9 on a 10x10 input -> 10x10 output, byte-exact.

crop_ends 12->10, k6 [1,4,59,59]->[1,4,19,19], Conv pads 29->9, final Pad 18->20 (10+20=30).
39442 -> ~19000. Not an overfit: t5 support is structurally bounded to 0..9, cells 9..29 of the
output are masked to 0, and the dropped k6 entries provably never multiply nonzero input.
"""
import json, os, sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SRC = "work/best/task034.onnx"


def build():
    m = onnx.load(SRC)
    g = m.graph
    # 1) rightsize the front crop 12 -> 10
    for it in g.initializer:
        if it.name == "crop_ends":
            it.CopyFrom(numpy_helper.from_array(np.array([10, 10], np.int64), "crop_ends"))
    # 2) rightsize k6 59x59 -> 19x19 (rows/cols 20..38, covering contributing 21..38)
    for i, it in enumerate(g.initializer):
        if it.name == "k6":
            k6 = numpy_helper.to_array(it)                    # [1,4,59,59]
            k6s = k6[:, :, 20:39, 20:39].copy()               # [1,4,19,19]
            g.initializer[i].CopyFrom(numpy_helper.from_array(k6s, "k6"))
    # 3) fix the k6 Conv attrs (pads 29->9, kernel_shape 59->19) and the final Pad (18->20)
    for nd in g.node:
        if nd.op_type == "Conv" and "k6" in nd.input:
            for a in nd.attribute:
                if a.name == "pads":
                    del a.ints[:]; a.ints.extend([9, 9, 9, 9])
                if a.name == "kernel_shape":
                    del a.ints[:]; a.ints.extend([19, 19])
        if nd.op_type == "Pad" and nd.output[0] == "output":
            for a in nd.attribute:
                if a.name == "pads":
                    del a.ints[:]; a.ints.extend([0, 0, 0, 0, 0, 0, 20, 20])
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
    out = "/tmp/ng/task034_crop.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task034.json"))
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
