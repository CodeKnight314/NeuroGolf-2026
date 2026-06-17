"""task360 EINSUM-VALUE-PLANE swap (was 4287). NON-wall. Rule: 10x9 grid, vertical line at
col 4; output 10x4 = left half (cols 0-3) overlaid (max-union) with the MIRRORED right half
(cols 5-8 reversed). 266/266.

The banked net materializes TWO fat f32 input slices t9,t10 [1,10,10,4] (1600B each = 3200B,
75% of cost) then Conv(slice, arange) -> value plane, Cast f16, Gather-flip the right, Max,
Equal(palette), Pad. The Conv(slice, arange[0..9]) IS a value-plane projection (sum_c c*onehot
= color). So the Einsum-value-plane swap (task114/106 lever, here on a Conv not ArgMax) applies:

  vp = Einsum('nchw,c,Hh,Ww->nHW', input, arange(10), eyeH[10,30], eyeW[4,30]) -> [1,10,4] f32
directly, NEVER materializing the [1,10,10,4] slice. eyeH (rows 0-9) is SHARED by both halves.
BONUS: fold the mirror INTO eyeW_right -> eyeW_rightmir[j, 8-j]=1 (output col j <- input col 8-j),
eliminating the Gather entirely. eyeW_left[j,j]=1 (cols 0-3).

Values are colors 0-9 -> keep f32 (exact), Max in f32, Equal(f32 palette). Same fixed geometry
as banked (rows 0-9, cols 0-3 / 5-8) => hidden-safe. Est ~4287 -> ~1600 (+~1.0).
"""
import json, os, sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F32 = TensorProto.FLOAT
SRC = "work/best/task360.onnx"


def build():
    src = onnx.load(SRC)
    ini_src = {it.name: numpy_helper.to_array(it) for it in src.graph.initializer}
    pad_i7 = ini_src["i7"]                      # [0,0,0,0,0,0,20,26]

    arange = np.arange(10, dtype=np.float32)
    eyeH = np.zeros((10, 30), np.float32)
    for i in range(10):
        eyeH[i, i] = 1.0                        # output row i <- input row i (rows 0-9)
    eyeWl = np.zeros((4, 30), np.float32)
    for j in range(4):
        eyeWl[j, j] = 1.0                       # left: output col j <- input col j (0-3)
    eyeWr = np.zeros((4, 30), np.float32)
    for j in range(4):
        eyeWr[j, 8 - j] = 1.0                   # right MIRRORED: output col j <- input col (8-j)
    palette = arange.reshape(1, 10, 1, 1)       # f32 [0..9]
    shape4d = np.array([1, 1, 10, 4], np.int64)

    inits = {
        "ng_arange": arange, "ng_eyeH": eyeH, "ng_eyeWl": eyeWl, "ng_eyeWr": eyeWr,
        "ng_pal": palette, "ng_shape4d": shape4d, "ng_pad": pad_i7,
    }
    nodes = [
        helper.make_node("Einsum", ["input", "ng_arange", "ng_eyeH", "ng_eyeWl"], ["ng_vpl"],
                         equation="nchw,c,Hh,Ww->nHW"),
        helper.make_node("Einsum", ["input", "ng_arange", "ng_eyeH", "ng_eyeWr"], ["ng_vpr"],
                         equation="nchw,c,Hh,Ww->nHW"),
        helper.make_node("Max", ["ng_vpl", "ng_vpr"], ["ng_vmax"]),
        helper.make_node("Reshape", ["ng_vmax", "ng_shape4d"], ["ng_vmax4d"], allowzero=0),
        helper.make_node("Equal", ["ng_vmax4d", "ng_pal"], ["ng_oh"]),
        helper.make_node("Pad", ["ng_oh", "ng_pad"], ["output"]),
    ]
    vis = [
        helper.make_tensor_value_info("ng_vpl", F32, [1, 10, 4]),
        helper.make_tensor_value_info("ng_vpr", F32, [1, 10, 4]),
        helper.make_tensor_value_info("ng_vmax", F32, [1, 10, 4]),
        helper.make_tensor_value_info("ng_vmax4d", F32, [1, 1, 10, 4]),
        helper.make_tensor_value_info("ng_oh", TensorProto.BOOL, [1, 10, 10, 4]),
    ]
    g = helper.make_graph(
        nodes, "task360_einsum",
        [helper.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        [numpy_helper.from_array(v, k) for k, v in inits.items()],
        value_info=vis,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)], ir_version=7)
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
    out = "/tmp/ng/task360_einsum.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task360.json"))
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
