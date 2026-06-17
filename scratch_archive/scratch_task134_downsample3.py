"""task134: two nonzero colors. BLOCK = dense compact glyph (solid sub-blocks tiling a 3x3 within its
bbox); DOT = scattered noise. Output = the block's 3x3 occupancy rendered in the DOT color. Variable
input, FIXED 3x3 output. 266/266 (numpy).

CHEAP construction (output 3x3 = nearly free vs the @22029 fat net):
- discriminate via density2 = count/(distinctRows*distinctCols): block is dense, dot scattered. Needs
  only rowHas/colHas SUMS (no per-channel bbox). (verified 266/266; plain variance fails on big glyphs.)
- block bbox from the SINGLE selected B-plane (tiny 30-elt profiles); bbox divisible by 3 -> integer
  thirds -> band membership matrices RB(3,30),CB(30,3); on = RB @ B @ CB.
- re-onehot in ONE free Equal: outval = Pad(on*dotcolor, value=-1) (outside 3x3 -> -1 sentinel ->
  matches no channel; inside off-cell -> 0 -> channel0; inside on -> dotcolor)."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs
C10 = [1, 10, 1, 1]; ROW = [1, 10, 30, 1]; COL = [1, 10, 1, 30]; SC11 = [1, 1]

# ---- constants ----
ini(np.arange(30).reshape(1, 10, 1, 1)[:1].astype(np.float32) * 0, F32, "_unused") if False else None
ini(np.arange(30).reshape(30, 1).astype(np.float32), F32, "iCol")   # (30,1) col-of-row index
ini(np.arange(30).reshape(1, 30).astype(np.float32), F32, "iRow")   # (1,30)
ini((30 - np.arange(30)).reshape(30, 1).astype(np.float32), F32, "iColR")
ini((30 - np.arange(30)).reshape(1, 30).astype(np.float32), F32, "iRowR")
for nm, v in [("one", 1.0), ("two", 2.0), ("three", 3.0), ("c30", 30.0), ("half", 0.5)]:
    ini(np.float32(v), F32, nm)
ini((np.arange(10) != 0).reshape(1, 10, 1, 1).astype(np.float32), F32, "chNot0")
i3 = np.zeros((1, 1, 30, 30), np.float32); i3[0, 0, :3, :3] = 1.0
ini(np.arange(10).reshape(1, 10, 1, 1).astype(np.float32), F32, "pal")      # 0..9
ini(np.float16(-1.0), F16, "neg1")
ini(np.arange(10).reshape(1, 10, 1, 1).astype(np.float16), F16, "pal16")
ini([2, 3], I64, "axHW"); ini([1], I64, "ax1"); ini([10], I64, "sh10")
ini([1, 1, 3, 3], I64, "sh1133"); ini([1, 1], I64, "sh11")
ini([0, 0, 0, 0, 0, 0, 27, 27], I64, "padTL")

# ---- discrimination: density2 = count / (distinctRows * distinctCols) ----
n("ReduceSum", ["input", "axHW"], "count", C10, F32, keepdims=1)
n("Greater", ["count", "half"], "presB", C10, BOOL); n("Cast", ["presB"], "pres", C10, F32, to=F32)
n("ReduceMax", ["input"], "rowHas", ROW, F32, axes=[3], keepdims=1)
n("ReduceMax", ["input"], "colHas", COL, F32, axes=[2], keepdims=1)
n("ReduceSum", ["rowHas", "ax1"], "nrowT", [1, 1, 1, 1], F32, keepdims=1) if False else None
n("ReduceSum", ["rowHas", "axHW"], "nrow", C10, F32, keepdims=1)   # distinct rows per channel
n("ReduceSum", ["colHas", "axHW"], "ncol", C10, F32, keepdims=1)
n("Mul", ["nrow", "ncol"], "denom", C10, F32)
n("Div", ["count", "denom"], "densR", C10, F32)
n("Mul", ["densR", "chNot0"], "densA", C10, F32); n("Mul", ["densA", "pres"], "dens", C10, F32)
n("ReduceMax", ["dens"], "maxd", [1, 1, 1, 1], F32, axes=[1], keepdims=1)
n("Equal", ["dens", "maxd"], "bmB", C10, BOOL); n("Cast", ["bmB"], "bm0", C10, F32, to=F32)
n("Mul", ["bm0", "pres"], "bm1", C10, F32); n("Mul", ["bm1", "chNot0"], "blockMask", C10, F32)
n("Sub", ["one", "blockMask"], "nblk", C10, F32)
n("Mul", ["pres", "nblk"], "dm1", C10, F32); n("Mul", ["dm1", "chNot0"], "dotMask", C10, F32)

# ---- block plane B (30,30) and its bbox ----
n("Reshape", ["blockMask", "sh10"], "bmFlat", [10], F32)
n("Einsum", ["input", "bmFlat"], "B", [30, 30], F32, equation="nchw,c->hw")
n("ReduceMax", ["B"], "BrowHas", [30, 1], F32, axes=[1], keepdims=1)   # any block in row r
n("ReduceMax", ["B"], "BcolHas", [1, 30], F32, axes=[0], keepdims=1)
n("Mul", ["BrowHas", "iCol"], "rr1", [30, 1], F32); n("ReduceMax", ["rr1"], "r1b", SC11, F32, axes=[0], keepdims=1)
n("Mul", ["BrowHas", "iColR"], "rr0", [30, 1], F32); n("ReduceMax", ["rr0"], "r0t", SC11, F32, axes=[0], keepdims=1)
n("Sub", ["c30", "r0t"], "r0b", SC11, F32)
n("Mul", ["BcolHas", "iRow"], "cc1", [1, 30], F32); n("ReduceMax", ["cc1"], "c1b", SC11, F32, axes=[1], keepdims=1)
n("Mul", ["BcolHas", "iRowR"], "cc0", [1, 30], F32); n("ReduceMax", ["cc0"], "c0t", SC11, F32, axes=[1], keepdims=1)
n("Sub", ["c30", "c0t"], "c0b", SC11, F32)
# band boundaries (integer thirds: bbox divisible by 3)
n("Sub", ["r1b", "r0b"], "hb0", SC11, F32); n("Add", ["hb0", "one"], "hb", SC11, F32); n("Div", ["hb", "three"], "tR", SC11, F32)
n("Add", ["r0b", "tR"], "bR1", SC11, F32); n("Mul", ["two", "tR"], "tR2", SC11, F32); n("Add", ["r0b", "tR2"], "bR2", SC11, F32)
n("Sub", ["c1b", "c0b"], "wb0", SC11, F32); n("Add", ["wb0", "one"], "wb", SC11, F32); n("Div", ["wb", "three"], "tC", SC11, F32)
n("Add", ["c0b", "tC"], "bC1", SC11, F32); n("Mul", ["two", "tC"], "tC2", SC11, F32); n("Add", ["c0b", "tC2"], "bC2", SC11, F32)

def band(lo, hi, incl_hi, iota, shape, pfx):
    n("GreaterOrEqual", [iota, lo], pfx + "ge", shape, BOOL)
    n("LessOrEqual" if incl_hi else "Less", [iota, hi], pfx + "lt", shape, BOOL)
    n("And", [pfx + "ge", pfx + "lt"], pfx + "ab", shape, BOOL)
    return n("Cast", [pfx + "ab"], pfx, shape, F32, to=F32)
band("r0b", "bR1", False, "iRow", [1, 30], "rb0"); band("bR1", "bR2", False, "iRow", [1, 30], "rb1")
band("bR2", "r1b", True, "iRow", [1, 30], "rb2")
n("Concat", ["rb0", "rb1", "rb2"], "RB", [3, 30], F32, axis=0)
band("c0b", "bC1", False, "iCol", [30, 1], "cb0"); band("bC1", "bC2", False, "iCol", [30, 1], "cb1")
band("bC2", "c1b", True, "iCol", [30, 1], "cb2")
n("Concat", ["cb0", "cb1", "cb2"], "CB", [30, 3], F32, axis=1)
n("MatMul", ["B", "CB"], "BC", [30, 3], F32); n("MatMul", ["RB", "BC"], "onraw", [3, 3], F32)
n("Greater", ["onraw", "half"], "onB", [3, 3], BOOL); n("Cast", ["onB"], "onf", [3, 3], F32, to=F32)

# ---- re-onehot via one free Equal: outval = Pad(on*dotcolor, value=-1) ----
n("Mul", ["pal", "dotMask"], "dcP", C10, F32); n("ReduceSum", ["dcP", "ax1"], "dc", [1, 1, 1, 1], F32, keepdims=1)
n("Reshape", ["onf", "sh1133"], "on33", [1, 1, 3, 3], F32)
n("Mul", ["on33", "dc"], "onDCf", [1, 1, 3, 3], F32); n("Cast", ["onDCf"], "onDC", [1, 1, 3, 3], F16, to=F16)
n("Pad", ["onDC", "padTL", "neg1"], "outval", [1, 1, 30, 30], F16, mode="constant")
n("Equal", ["outval", "pal16"], "output", [1, 10, 30, 30], BOOL)

# clean None inits
inits[:] = [x for x in inits if x is not None]
g = H.make_graph(nodes, "t134", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True)
path = "/tmp/ng/task134_downsample3.onnx"; onnx.save(m, path)

import onnxruntime as ort
task = json.load(open("neurogolf-2026/task134.json"))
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
