"""task125: FIXED 15x15, input palette {6,8} (6=shapes on 8=bg). Output:
- each color-6 shape gets an 8-connected RING of color 3 (1-cell dilation, bg only),
- hollow rectangular 6-boxes get their INTERIOR filled with color 4 (enclosed bg),
- 6 stays 6, other bg stays 8.   Rule VERIFIED 265/265 (numpy).

CHEAP build (golfed): input is ALREADY one-hot, grid fixed 15x15 top-left.
- six (1,1,15,15) = Slice channel 6, cast f16.  bg = 1 - six (in-grid every cell is 6 or 8).
- enclosed = (6 left & right in row) & (6 up & down in col): hasL=CumSum(six,W)>0,
  hasR=CumSum<total_row (reverse via ReduceSum, no second cumsum plane); same for U/D.
- hole = enclosed & bg -> 4 ; ring = dilate8(six) & bg & ~hole -> 3 ; 6 stays 6, rest bg -> 8.
- value plane (f16): outval = 8 - 2*six - 4*hole - 5*ring (disjoint masks). cast uint8, Pad 99,
  Equal(arange(0,10)) -> free output (off-grid 99 matches no channel; color 0 never in palette)."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64, U8 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64, TP.UINT8
N = 15
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64, U8: np.uint8}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs
Q = [1, 1, N, N]; RW = [1, 1, N, 1]; CW = [1, 1, 1, N]

# ---- constants ----
ini(np.array(2, dtype=np.int64), I64, "ax2")    # CumSum axis H (0-D)
ini(np.array(3, dtype=np.int64), I64, "ax3")    # CumSum axis W (0-D)
ini([2], I64, "rax2"); ini([3], I64, "rax3")    # ReduceSum axes (input, 1-D)
ini([0, 6, 0, 0], I64, "s6"); ini([1, 7, N, N], I64, "e6"); ini([0, 1, 2, 3], I64, "axS")
for nm, v in [("one", 1.0), ("half", 0.5), ("neg2", -2.0), ("neg4", -4.0), ("neg5", -5.0), ("c8", 8.0)]:
    ini(np.float16(v), F16, nm)
ini(np.uint8(99), U8, "p99")
ini(np.arange(10).reshape(1, 10, 1, 1).astype(np.uint8), U8, "pal10")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "padTo30")

# ---- six / bg ----
n("Slice", ["input", "s6", "e6", "axS"], "six32", Q, F32)
n("Cast", ["six32"], "six", Q, F16, to=F16)
n("Sub", ["one", "six"], "bg", Q, F16)

# ---- enclosure (6 in all 4 directions) ----
n("CumSum", ["six", "ax3"], "cumW", Q, F16, exclusive=0)        # left-incl count along row
n("ReduceSum", ["six", "rax3"], "totW", RW, F16, keepdims=1)    # 6-count per row
n("Greater", ["cumW", "half"], "hasL", Q, BOOL)
n("Less", ["cumW", "totW"], "hasR", Q, BOOL)                    # still 6s to the right
n("CumSum", ["six", "ax2"], "cumH", Q, F16, exclusive=0)
n("ReduceSum", ["six", "rax2"], "totH", CW, F16, keepdims=1)
n("Greater", ["cumH", "half"], "hasU", Q, BOOL)
n("Less", ["cumH", "totH"], "hasD", Q, BOOL)
n("And", ["hasL", "hasR"], "rowIn", Q, BOOL); n("And", ["hasU", "hasD"], "colIn", Q, BOOL)
n("And", ["rowIn", "colIn"], "encl", Q, BOOL); n("Cast", ["encl"], "enclF", Q, F16, to=F16)
n("Mul", ["enclF", "bg"], "hole", Q, F16)

# ---- ring = dilate8(six) & bg & ~hole ----
n("MaxPool", ["six"], "dil", Q, F16, kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1])
n("Sub", ["one", "hole"], "nothole", Q, F16)
n("Mul", ["dil", "bg"], "dilbg", Q, F16); n("Mul", ["dilbg", "nothole"], "ring", Q, F16)

# ---- value = 8 - 2*six - 4*hole - 5*ring ----
n("Mul", ["six", "neg2"], "m2", Q, F16); n("Mul", ["hole", "neg4"], "m4", Q, F16)
n("Mul", ["ring", "neg5"], "m5", Q, F16)
n("Sum", ["c8", "m2", "m4", "m5"], "outval", Q, F16)
n("Cast", ["outval"], "outU", Q, U8, to=U8)

# ---- re-onehot: Pad(99) to 30x30, Equal(arange(0,10)) -> free output ----
n("Pad", ["outU", "padTo30", "p99"], "padded", [1, 1, 30, 30], U8, mode="constant")
n("Equal", ["padded", "pal10"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t125", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True)
path = "/tmp/ng/task125_ringhole.onnx"; onnx.save(m, path)

import onnxruntime as ort
task = json.load(open("neurogolf-2026/task125.json"))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
ok = 0; bad = []
for i, e in enumerate(exs):
    bm = scorer.convert_to_numpy(e)
    if bm is None: continue
    out = sess.run(["output"], {"input": bm["input"]})[0]
    if np.array_equal((out > 0.0).astype(np.float32), bm["output"]): ok += 1
    elif len(bad) < 5: bad.append(i)
print(f"ORT exact: {ok}/{len(exs)}  first-bad {bad}")
r = scorer.evaluate(m, task, run_examples=True)
print("cost", r.get("cost"), "params", r.get("params"), "memory", r.get("memory"),
      "points", round(r.get("points", 0), 3), "ready", r.get("ready"))
