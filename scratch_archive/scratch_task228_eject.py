"""task228: a hollow rectangular box (border color = majority nonzero). 4 colored cells sit at the
INTERIOR corners. Output: keep the frame, CLEAR the interior, EJECT each interior corner cell to the
diagonally-OPPOSITE outer corner (one cell outside the box). 10x10 fixed. 266/266 (numpy).

CHEAP build: work on a cropped 10x10 value plane (V1-domain einsum crop). box bbox from the box-color
mask; read the 4 interior-corner colors via position masks; place them at the 4 outer corners
(diagonal swap); clear interior; value+1 re-onehot via Pad+Equal (free output)."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
N = 10
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs
Q = [1, 1, N, N]; RW = [1, 1, N, 1]; CW = [1, 1, 1, N]; SC = [1, 1, 1, 1]; C10 = [1, 10, 1, 1]
WF = F16   # working dtype for the cheap 10x10 planes

# ---- constants ----
ini(np.eye(N, 30, dtype=np.float32), F32, "E10")
ini(np.arange(10).astype(np.float32), F32, "pal")               # 0..9 value weights (f32 crop)
ini(np.array([1.0]), F32, "onex")
ini(np.arange(N).reshape(1, 1, N, 1).astype(np.float16), F16, "ridx")
ini(np.arange(N).reshape(1, 1, 1, N).astype(np.float16), F16, "cidx")
for nm, v in [("one", 1.0), ("cN", float(N))]:
    ini(np.float16(v), F16, nm)
ini((np.arange(10) != 0).reshape(1, 10, 1, 1).astype(np.float32), F32, "chNot0")
ini(np.arange(10).reshape(1, 10, 1, 1).astype(np.float32), F32, "pal0")    # 0..9 (channel index)
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float16), F16, "pal16")
ini([2, 3], I64, "axHW"); ini([1], I64, "ax1")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "padTo30")

# ---- box color (majority nonzero) ----
n("ReduceSum", ["input", "axHW"], "count", C10, F32, keepdims=1)
n("Mul", ["count", "chNot0"], "cntNZ", C10, F32)
n("ReduceMax", ["cntNZ"], "maxc", SC, F32, axes=[1], keepdims=1)
n("Equal", ["count", "maxc"], "bcmB", C10, BOOL); n("Cast", ["bcmB"], "bcm0", C10, F32, to=F32)
n("Mul", ["bcm0", "chNot0"], "bcm", C10, F32)
n("Mul", ["pal0", "bcm"], "bcP", C10, F32); n("ReduceSum", ["bcP", "ax1"], "bcf", SC, F32, keepdims=1)
n("Cast", ["bcf"], "bc", SC, WF, to=WF)

# ---- value plane V (1,1,10,10) and box mask ----
n("Einsum", ["E10", "input", "E10", "pal", "onex"], "Vf", Q, F32, equation="ih,bchw,jw,c,x->bxij")
n("Cast", ["Vf"], "V", Q, WF, to=WF)
n("Equal", ["V", "bc"], "bmB", Q, BOOL); n("Cast", ["bmB"], "boxMask", Q, WF, to=WF)

# ---- box bbox ----
n("ReduceMax", ["boxMask"], "brow", RW, WF, axes=[3], keepdims=1)
n("ReduceMax", ["boxMask"], "bcol", CW, WF, axes=[2], keepdims=1)
n("Mul", ["ridx", "brow"], "rr1", RW, WF); n("ReduceMax", ["rr1"], "R1", SC, WF, axes=[2], keepdims=1)
n("Sub", ["cN", "ridx"], "ridxR", RW, WF); n("Mul", ["ridxR", "brow"], "rr0", RW, WF)
n("ReduceMax", ["rr0"], "R0t", SC, WF, axes=[2], keepdims=1); n("Sub", ["cN", "R0t"], "R0", SC, WF)
n("Mul", ["cidx", "bcol"], "cc1", CW, WF); n("ReduceMax", ["cc1"], "C1", SC, WF, axes=[3], keepdims=1)
n("Sub", ["cN", "cidx"], "cidxR", CW, WF); n("Mul", ["cidxR", "bcol"], "cc0", CW, WF)
n("ReduceMax", ["cc0"], "C0t", SC, WF, axes=[3], keepdims=1); n("Sub", ["cN", "C0t"], "C0", SC, WF)
# corner index scalars
n("Add", ["R0", "one"], "R0p", SC, WF); n("Sub", ["R1", "one"], "R1m", SC, WF)
n("Add", ["C0", "one"], "C0p", SC, WF); n("Sub", ["C1", "one"], "C1m", SC, WF)
n("Sub", ["R0", "one"], "R0m", SC, WF); n("Add", ["R1", "one"], "R1p", SC, WF)
n("Sub", ["C0", "one"], "C0m", SC, WF); n("Add", ["C1", "one"], "C1p", SC, WF)

def cellmask(rr, cc, pfx):
    n("Equal", ["ridx", rr], pfx + "mr", RW, BOOL); n("Cast", [pfx + "mr"], pfx + "fr", RW, WF, to=WF)
    n("Equal", ["cidx", cc], pfx + "mc", CW, BOOL); n("Cast", [pfx + "mc"], pfx + "fc", CW, WF, to=WF)
    return n("Mul", [pfx + "fr", pfx + "fc"], pfx, Q, WF)
def readV(rr, cc, pfx):
    cellmask(rr, cc, pfx + "p")
    n("Mul", ["V", pfx + "p"], pfx + "v", Q, WF)
    return n("ReduceSum", [pfx + "v", "axHW"], pfx, SC, WF, keepdims=1)
# read interior corners
readV("R0p", "C0p", "TLi"); readV("R0p", "C1m", "TRi"); readV("R1m", "C0p", "BLi"); readV("R1m", "C1m", "BRi")
# eject to diagonally-opposite outer corner
def place(rr, cc, val, pfx):
    cellmask(rr, cc, pfx + "p")
    return n("Mul", [pfx + "p", val], pfx, Q, WF)
place("R1p", "C1p", "TLi", "eBR"); place("R1p", "C0m", "TRi", "eBL")
place("R0m", "C1p", "BLi", "eTR"); place("R0m", "C0m", "BRi", "eTL")
n("Add", ["eBR", "eBL"], "es1", Q, WF); n("Add", ["eTR", "eTL"], "es2", Q, WF); n("Add", ["es1", "es2"], "eject", Q, WF)
# clear interior strictly inside box
n("Greater", ["ridx", "R0"], "grR", RW, BOOL); n("Less", ["ridx", "R1"], "lsR", RW, BOOL)
n("And", ["grR", "lsR"], "inR", RW, BOOL); n("Cast", ["inR"], "inRf", RW, WF, to=WF)
n("Greater", ["cidx", "C0"], "grC", CW, BOOL); n("Less", ["cidx", "C1"], "lsC", CW, BOOL)
n("And", ["grC", "lsC"], "inC", CW, BOOL); n("Cast", ["inC"], "inCf", CW, WF, to=WF)
n("Mul", ["inRf", "inCf"], "interior", Q, WF); n("Sub", ["one", "interior"], "keep", Q, WF)
n("Mul", ["V", "keep"], "cleared", Q, WF)
n("Add", ["cleared", "eject"], "outval", Q, WF)

# ---- value+1 re-onehot (free Equal) ----
n("Add", ["outval", "one"], "outp1", Q, WF)
n("Pad", ["outp1", "padTo30"], "padded", [1, 1, 30, 30], WF, mode="constant")
n("Equal", ["padded", "pal16"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t228", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True)
path = "/tmp/ng/task228_eject.onnx"; onnx.save(m, path)

import onnxruntime as ort
task = json.load(open("neurogolf-2026/task228.json"))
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
