"""task250: FIXED 10x10, colors {0,2,5}. MISSING from canon (3 dry passes = OpenRouter-402 false dry).
A single 2x2 block of color 2; scattered color-5 markers. Each marker SNAPS to the block's adjacent
ring: snap_row = clip(r, br-1, br+2), snap_col = clip(c, bc-1, bc+2), where (br,bc) = block top-left.
Block kept. RULE verified 265/265 (block always 2x2, zero marker collisions).

BUILD (selection-matrix snap, the task351 vein): snapped = Rsel @ five @ Csel where
  Rsel[r',r] = (r' == clip(r, br-1, br+2)),  Csel[c,c'] = (clip(c, bc-1, bc+2) == c').
clip done via Relu (f16-safe; local ORT lacks the elementwise Min/Max kernel that Clip would use):
  clip(x,lo,hi) = lo + Relu(x-lo) - Relu(x-hi).
br = min row carrying a 2 (ReduceMin of rowidx + BIG*(1-rowHas2)); bc likewise.
outval = 2*two + 5*snapped ; uint8 Pad-99 re-onehot."""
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
P = [1, 1, 10, 10]; RH = [1, 1, 10, 1]; RW = [1, 1, 1, 10]; SC = [1, 1, 1, 1]

# ---- read channel 2 (block) and channel 5 (markers), 10x10 ----
ini([2, 0, 0], I64, "s2"); ini([3, 10, 10], I64, "e2"); ini([1, 2, 3], I64, "ax123")
n("Slice", ["input", "s2", "e2", "ax123"], "two32", P, F32); n("Cast", ["two32"], "two", P, F16, to=F16)
ini([5, 0, 0], I64, "s5"); ini([6, 10, 10], I64, "e5")
n("Slice", ["input", "s5", "e5", "ax123"], "five32", P, F32); n("Cast", ["five32"], "five", P, F16, to=F16)

# ---- consts ----
ini(np.arange(10).reshape(1, 1, 10, 1).astype(np.float16), F16, "iotaH")
ini(np.arange(10).reshape(1, 1, 1, 10).astype(np.float16), F16, "iotaW")
for nm, v in [("one", 1.0), ("two_", 2.0), ("BIG", 1000.0)]:
    ini(np.float16(v), F16, nm)

# ---- block top-left (br,bc) ----
n("ReduceMax", ["two"], "rowHas2", RH, F16, axes=[3], keepdims=1)
n("ReduceMax", ["two"], "colHas2", RW, F16, axes=[2], keepdims=1)
n("Sub", ["one", "rowHas2"], "rNo", RH, F16); n("Mul", ["rNo", "BIG"], "rPen", RH, F16)
n("Add", ["iotaH", "rPen"], "brTmp", RH, F16); n("ReduceMin", ["brTmp"], "br", SC, F16, axes=[2], keepdims=1)
n("Sub", ["one", "colHas2"], "cNo", RW, F16); n("Mul", ["cNo", "BIG"], "cPen", RW, F16)
n("Add", ["iotaW", "cPen"], "bcTmp", RW, F16); n("ReduceMin", ["bcTmp"], "bc", SC, F16, axes=[3], keepdims=1)

# ---- clip bounds ----
n("Sub", ["br", "one"], "brLo", SC, F16); n("Add", ["br", "two_"], "brHi", SC, F16)
n("Sub", ["bc", "one"], "bcLo", SC, F16); n("Add", ["bc", "two_"], "bcHi", SC, F16)

# ---- clipped source coords via Relu:  clip(x,lo,hi) = lo + Relu(x-lo) - Relu(x-hi) ----
# clipped_r indexed by source r along W (1,1,1,10):
n("Sub", ["iotaW", "brLo"], "rA", RW, F16); n("Relu", ["rA"], "rAr", RW, F16)
n("Sub", ["iotaW", "brHi"], "rB", RW, F16); n("Relu", ["rB"], "rBr", RW, F16)
n("Add", ["brLo", "rAr"], "rC", RW, F16); n("Sub", ["rC", "rBr"], "cr", RW, F16)   # clipped_r (1,1,1,10)
# clipped_c indexed by source c along H (1,1,10,1):
n("Sub", ["iotaH", "bcLo"], "cAa", RH, F16); n("Relu", ["cAa"], "cAr", RH, F16)
n("Sub", ["iotaH", "bcHi"], "cBb", RH, F16); n("Relu", ["cBb"], "cBr", RH, F16)
n("Add", ["bcLo", "cAr"], "cCc", RH, F16); n("Sub", ["cCc", "cBr"], "cc", RH, F16)   # clipped_c (1,1,10,1)

# ---- selection matrices ----
n("Equal", ["iotaH", "cr"], "Rselb", P, BOOL); n("Cast", ["Rselb"], "Rsel", P, F16, to=F16)  # [r',r]
n("Equal", ["cc", "iotaW"], "Cselb", P, BOOL); n("Cast", ["Cselb"], "Csel", P, F16, to=F16)  # [c,c']

# ---- snap: Rsel @ five @ Csel ----
n("MatMul", ["Rsel", "five"], "tmp", P, F16)
n("MatMul", ["tmp", "Csel"], "snapped", P, F16)
ini(np.float16(0.5), F16, "half")
n("Greater", ["snapped", "half"], "snb", P, BOOL); n("Cast", ["snb"], "snf", P, F16, to=F16)

# ---- value plane: 2 block + 5 snapped markers ----
ini(np.float16(5.0), F16, "fivev")
n("Mul", ["two", "two_"], "v2", P, F16); n("Mul", ["snf", "fivev"], "v5", P, F16)
n("Add", ["v2", "v5"], "outval", P, F16); n("Cast", ["outval"], "outU", P, U8, to=U8)

# ---- uint8 Pad-99 re-onehot ----
ini(np.uint8(99), U8, "p99")
ini(np.arange(0, 10).reshape(1, 10, 1, 1).astype(np.uint8), U8, "pal10")
ini([0, 0, 0, 0, 0, 0, 20, 20], I64, "padTo30")
n("Pad", ["outU", "padTo30", "p99"], "padded", [1, 1, 30, 30], U8, mode="constant")
n("Equal", ["padded", "pal10"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t250", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True)
path = "/tmp/ng/task250_snap.onnx"; onnx.save(m, path)

import onnxruntime as ort
task = json.load(open("neurogolf-2026/task250.json"))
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
