"""task093: a thick full-grid band of 5s (H or V); markers (non-5 nonzero) on each side; the band
GROWS perpendicular by the COUNT of markers per line; output = grown band only (5s), markers gone.
All grids 14x14. Output colors are ONLY {0,5}. Verified 265/265 (tmp/probe093.py).

WIN ANGLE (vs prior 'plane-heavy' build @12985): the growth is a 1-D PROFILE, not a 2-D plane.
For an H-band on rows [bt..bb], per column c: T(c)=bt-cntAbove(c), B(c)=bb+cntBelow(c); out(r,c)=
(r>=T(c))&(r<=B(c)) -> a broadcast compare of ridx (14,1) against T,B (1,14). Orientation handled
ONCE via TRANSPOSE-UNIFIED: Pwork = isH? Vin : Vin^T (always an H-band), run logic, transpose back.
Output is monochromatic -> value plane (band=5,bg=0), sentinel-99 Pad, Equal(arange(0,10)) -> free."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64, U8 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64, TP.UINT8
N = 14
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64, U8: np.uint8}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs
Q = [1, 1, N, N]; COL = [1, 1, N, 1]; ROW = [1, 1, 1, N]; SC = [1, 1, 1, 1]

# ---- constants ----
ini(np.arange(10), F32, "cw")
ini(np.eye(30, dtype=np.float32)[:N], F32, "R14")
ini(np.eye(30, dtype=np.float32)[:N], F32, "C14")
ini(np.arange(N).reshape(1, 1, N, 1).astype(np.float16), F16, "ridx")
for nm, v in [("c14f", float(N)), ("big", 100), ("half", 0.5), ("one16", 1)]:
    ini(np.float16(v), F16, nm)
ini([2], I64, "ax2"); ini([3], I64, "ax3")
ini(np.uint8(99), U8, "sent99"); ini(np.uint8(5), U8, "fiveU")
ini(np.uint8(1), U8, "oneU"); ini(np.uint8(0), U8, "zeroU")
ini(np.arange(10).reshape(1, 10, 1, 1).astype(np.uint8), U8, "pal")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")
ini([1, 1, N, N], I64, "sh_11NN")

# ---- value plane crop (einsum rank-3 f32 -> cast u8 -> reshape (1,1,N,N)); colors 0-9 ----
n("Einsum", ["input", "cw", "R14", "C14"], "Vin3", [1, N, N], F32, equation="nchw,c,rh,kw->nrk")
n("Cast", ["Vin3"], "Vin3u", [1, N, N], U8, to=U8)
n("Reshape", ["Vin3u", "sh_11NN"], "Vin", Q, U8)

# ---- orientation: isH = exists a full-width 5-row in Vin ----
n("Equal", ["Vin", "fiveU"], "eq5o", Q, BOOL); n("Cast", ["eq5o"], "eq5of", Q, F16, to=F16)
n("ReduceSum", ["eq5of", "ax3"], "rowcnt", COL, F16, keepdims=1)
n("Equal", ["rowcnt", "c14f"], "rowAll", COL, BOOL); n("Cast", ["rowAll"], "rowAllf", COL, F16, to=F16)
n("ReduceSum", ["rowAllf", "ax2"], "isHsum", SC, F16, keepdims=1)
n("Greater", ["isHsum", "half"], "isHb", SC, BOOL)
n("Cast", ["isHb"], "isHu", SC, U8, to=U8); n("Sub", ["oneU", "isHu"], "nisHu", SC, U8)

# ---- Pwork = isH? Vin : Vin^T  (always an H-band; uint8 select) ----
n("Transpose", ["Vin"], "VinT", Q, U8, perm=[0, 1, 3, 2])
n("Mul", ["isHu", "Vin"], "pw1", Q, U8); n("Mul", ["nisHu", "VinT"], "pw2", Q, U8)
n("Add", ["pw1", "pw2"], "Pwork", Q, U8)

# ---- H-logic on Pwork ----
n("Equal", ["Pwork", "fiveU"], "eq5", Q, BOOL); n("Cast", ["eq5"], "eq5f", Q, F16, to=F16)
n("ReduceSum", ["eq5f", "ax3"], "rcnt", COL, F16, keepdims=1)
n("Equal", ["rcnt", "c14f"], "rAll", COL, BOOL); n("Cast", ["rAll"], "rAllf", COL, F16, to=F16)
n("Mul", ["ridx", "rAllf"], "rb", COL, F16)                     # band rows = ridx, else 0
n("ReduceMax", ["rb"], "bb", SC, F16, axes=[2], keepdims=1)     # bottom band row
n("Sub", ["one16", "rAllf"], "nrAllf", COL, F16)
n("Mul", ["big", "nrAllf"], "bigterm", COL, F16)
n("Add", ["rb", "bigterm"], "mskmin", COL, F16)
n("ReduceMin", ["mskmin"], "bt", SC, F16, axes=[2], keepdims=1) # top band row
# markers = nonzero & !=5  (bool, single cast to f16)
n("Greater", ["Pwork", "zeroU"], "nz", Q, BOOL)
n("Not", ["eq5"], "neq5", Q, BOOL)
n("And", ["nz", "neq5"], "markb", Q, BOOL); n("Cast", ["markb"], "markf", Q, F16, to=F16)
n("ReduceSum", ["markf", "ax2"], "totMark", ROW, F16, keepdims=1)   # markers per col
n("Less", ["ridx", "bt"], "aboveB", COL, BOOL); n("Cast", ["aboveB"], "abovef", COL, F16, to=F16)
n("Einsum", ["abovef", "markf"], "cntA", ROW, F16, equation="nxra,nxrc->nxac")  # fuse Mul+sum
n("Sub", ["totMark", "cntA"], "cntB", ROW, F16)                 # below = total - above
n("Sub", ["bt", "cntA"], "T", ROW, F16)                         # top extent per col
n("Add", ["bb", "cntB"], "B", ROW, F16)                         # bottom extent per col
n("GreaterOrEqual", ["ridx", "T"], "geT", Q, BOOL)
n("LessOrEqual", ["ridx", "B"], "leB", Q, BOOL)
n("And", ["geT", "leB"], "outW", Q, BOOL)

# ---- orientation un-normalize (uint8 select) + monochrome output ----
n("Cast", ["outW"], "outWu", Q, U8, to=U8)
n("Transpose", ["outWu"], "outWTu", Q, U8, perm=[0, 1, 3, 2])
n("Mul", ["isHu", "outWu"], "s1", Q, U8); n("Mul", ["nisHu", "outWTu"], "s2", Q, U8)
n("Add", ["s1", "s2"], "maskU", Q, U8)
n("Mul", ["maskU", "fiveU"], "valU", Q, U8)                     # band=5, bg=0
n("Pad", ["valU", "pad30", "sent99"], "padded", [1, 1, 30, 30], U8, mode="constant")
n("Equal", ["padded", "pal"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t093", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True)
path = "/tmp/ng/task093_profile.onnx"; onnx.save(m, path)

# ---- self-verify ----
import onnxruntime as ort
task = json.load(open("neurogolf-2026/task093.json"))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
ok = 0
for e in exs:
    bm = scorer.convert_to_numpy(e)
    if bm is None: continue
    out = sess.run(["output"], {"input": bm["input"]})[0]
    if np.array_equal((out > 0.0).astype(np.float32), bm["output"]): ok += 1
print(f"ORT exact: {ok}/{len(exs)}")
r = scorer.evaluate(m, task, run_examples=True)
print("cost", r.get("cost"), "params", r.get("params"), "memory", r.get("memory"),
      "points", round(r.get("points", 0), 3), "ready", r.get("ready"))
