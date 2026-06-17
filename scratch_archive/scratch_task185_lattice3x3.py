"""task185: lattice -> 3x3 corner-uniformity downsample.

Input 27x27 (period-4 lattice) or 29x29 (period-3); gridline color G = most-frequent
NONZERO color. Special colored markers (color not in {0,G}) sit at lattice intersections,
spanning EXACTLY a 4x4 grid of marker points (verified 267/267). Output 3x3:
  out[I][J] = common color of cell (I,J)'s four CORNER markers if all four agree (!=0), else 0
i.e. a 2x2-corner-uniformity reduction of the 4x4 marker grid.

BUILD (target < 13684): no per-color planes, selection-matrix extraction of the 4x4.
 - G via ArgMax of nonzero channel counts (off the FREE input).
 - V = Conv(input, arange) value plane; special marker mask keep = (V>0)&(V!=G).
 - rowHas/colHas = which rows/cols hold a special; CumSum -> selection matrices SR,SC (4,30)
   that pick the 4 marker rows/cols (r114/r123 stream-compaction primitive).
 - M = SR @ V @ SC^T (4,4) value at each marker intersection; G at empty intersections
   zeroed in the tiny 4x4 (no full Vspec plane needed).
 - 2x2 reduction: mx=MaxPool(M), mn=-MaxPool(-M); out3 = mn where mn==mx else 0.
 - Pad out3 (3x3) -> 30x30 uint8, Equal(arange0..9) -> free one-hot output.
"""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64, U8 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64, TP.UINT8
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64, U8: np.uint8}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs

# ---- 1. grid color G = argmax of NONZERO channel counts (off the free input) ----
ini([2, 3], I64, "ax23")
n("ReduceSum", ["input", "ax23"], "counts", [1, 10, 1, 1], F32, keepdims=1)
ini(np.array([0] + [1] * 9).reshape(1, 10, 1, 1), F32, "ch0m")
n("Mul", ["counts", "ch0m"], "counts2", [1, 10, 1, 1], F32)
n("ArgMax", ["counts2"], "Gi", [1, 1, 1, 1], I64, axis=1, keepdims=1)
n("Cast", ["Gi"], "Gf", [1, 1, 1, 1], F32, to=F32)

# ---- 2. value plane V = Conv(input, [0..9]) ----
ini(np.arange(10).reshape(1, 10, 1, 1), F32, "War")
n("Conv", ["input", "War"], "V", [1, 1, 30, 30], F32)

# ---- 3. special-marker mask keep = (V>0.5) & (V != G), in uint8 ----
ini(np.float32(0.5), F32, "half")
n("Greater", ["V", "half"], "nz", [1, 1, 30, 30], BOOL)
n("Equal", ["V", "Gf"], "eqG", [1, 1, 30, 30], BOOL)
n("Not", ["eqG"], "notEq", [1, 1, 30, 30], BOOL)
n("And", ["nz", "notEq"], "keep", [1, 1, 30, 30], BOOL)
n("Cast", ["keep"], "keepu", [1, 1, 30, 30], U8, to=U8)               # uint8 (900B not 1800)

# ---- 4. row/col "has a special" profiles -> selection matrices SR,SC (4,30) f32 ----
n("ReduceMax", ["keepu"], "rowHasU", [1, 1, 30, 1], U8, axes=[3], keepdims=1)
n("ReduceMax", ["keepu"], "colHasU", [1, 1, 1, 30], U8, axes=[2], keepdims=1)
ini([1, 30], I64, "sh130")
ini(2, I64, "axr"); ini(3, I64, "axc")
ini(np.float32(1.0), F32, "one32")
ini(np.arange(4, dtype=np.float32).reshape(4, 1), F32, "iota4")
def selmat(hasU, axt, hshape, nm):
    # hasU uint8 0/1 (row/col holds a special). cumsum over its axis -> rank within specials.
    hasf = n("Cast", [hasU], nm + "hf", hshape, F32, to=F32)
    cum = n("CumSum", [hasf, axt], nm + "cum", hshape, F32)
    cm1 = n("Sub", [cum, "one32"], nm + "cm1", hshape, F32)
    cm1r = n("Reshape", [cm1, "sh130"], nm + "cm1r", [1, 30], F32)     # (1,30)
    hbu = n("Reshape", [hasU, "sh130"], nm + "hbu", [1, 30], U8)       # (1,30) uint8
    hb = n("Cast", [hbu], nm + "hb", [1, 30], BOOL, to=BOOL)           # (1,30) bool
    eq = n("Equal", [cm1r, "iota4"], nm + "eq", [4, 30], BOOL)         # (4,30): r is the i-th special
    sb = n("And", [eq, hb], nm + "sb", [4, 30], BOOL)                  # (4,30) bool selection
    return n("Cast", [sb], nm + "S", [4, 30], F32, to=F32)            # (4,30) f32 for the einsum
SR = selmat("rowHasU", "axr", [1, 1, 30, 1], "R")
SC = selmat("colHasU", "axc", [1, 1, 1, 30], "C")

# ---- 5. M = SR @ V @ SC^T (4,4) value at each marker intersection ----
n("Einsum", ["V", SR], "M1", [1, 1, 4, 30], F32, equation="abrc,ir->abic")
n("Einsum", ["M1", SC], "Mall", [1, 1, 4, 4], F32, equation="abic,jc->abij")
# zero out G-valued (empty) intersections in the tiny 4x4
n("Equal", ["Mall", "Gf"], "GeqM", [1, 1, 4, 4], BOOL)
n("Cast", ["GeqM"], "GeqMf", [1, 1, 4, 4], F32, to=F32)
n("Sub", ["one32", "GeqMf"], "notGM", [1, 1, 4, 4], F32)
n("Mul", ["Mall", "notGM"], "M", [1, 1, 4, 4], F32)

# ---- 6. 2x2-corner uniformity reduction -> 3x3 ----
n("MaxPool", ["M"], "mx", [1, 1, 3, 3], F32, kernel_shape=[2, 2], strides=[1, 1])
n("Neg", ["M"], "nM", [1, 1, 4, 4], F32)
n("MaxPool", ["nM"], "mnn", [1, 1, 3, 3], F32, kernel_shape=[2, 2], strides=[1, 1])
n("Neg", ["mnn"], "mn", [1, 1, 3, 3], F32)
n("Equal", ["mn", "mx"], "eqmm", [1, 1, 3, 3], BOOL)
n("Cast", ["eqmm"], "eqmmf", [1, 1, 3, 3], F32, to=F32)
n("Mul", ["mn", "eqmmf"], "out3", [1, 1, 3, 3], F32)

# ---- 7. emit: re-one-hot the tiny 3x3, then Pad directly into "output" (free) ----
ini(np.arange(10).reshape(1, 10, 1, 1), F32, "pal")
n("Equal", ["out3", "pal"], "oh3", [1, 10, 3, 3], BOOL)               # (1,10,3,3) one-hot of the 3x3
n("Cast", ["oh3"], "oh3u", [1, 10, 3, 3], U8, to=U8)                  # tiny (90B)
ini([0, 0, 0, 0, 0, 0, 27, 27], I64, "pads")
ini(np.uint8(0), U8, "zc")  # pad with 0: out-of-3x3 region all-zero across channels
n("Pad", ["oh3u", "pads", "zc"], "output", [1, 10, 30, 30], U8)       # writes "output" = FREE

g = H.make_graph(nodes, "t185", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", U8, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True)
path = "/tmp/ng/task185_lattice3x3.onnx"; onnx.save(m, path)

import onnxruntime as ort
task = json.load(open("neurogolf-2026/task185.json"))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
ok = 0; bad = []
for i, e in enumerate(exs):
    bm = scorer.convert_to_numpy(e)
    if bm is None: continue
    out = sess.run(["output"], {"input": bm["input"]})[0]
    if np.array_equal((out > 0.0).astype(np.float32), bm["output"]): ok += 1
    elif len(bad) < 6: bad.append(i)
print(f"ORT exact: {ok}/{len(exs)}  first-bad {bad}")
r = scorer.evaluate(m, task, run_examples=True)
print("cost", r.get("cost"), "params", r.get("params"), "memory", r.get("memory"),
      "points", round(r.get("points", 0), 3), "ready", r.get("ready"))
