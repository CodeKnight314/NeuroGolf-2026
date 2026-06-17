"""task281: two scattered colors (counted over channels 1-7,9; ch8 excluded from the count
but counts toward the bbox; bg ch0). Output = the fg bbox painted as a filled rect: BORDER
ring = MAJORITY color, INTERIOR = minority color, in-grid elsewhere = 0, out-of-grid = all-0.
Grids are 11..13 -> build everything at N=13 (the banked net wasted the full 30x30 frame).
Einsum-crop emits 4D (1,1,N,N) planes (weight (1,10)) so no reshape is needed before one-hot.
See notes/task281.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
N = 13
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs

E = np.eye(30, dtype=np.float32)[:N]                              # (N,30) crop selector
ini(E, F32, "E")
ini(np.ones((1, 10), np.float32), F32, "w_all")                  # ingrid: any channel incl bg
ini(np.array([[0]+[1]*9], np.float32), F32, "w_fg")              # fg presence: incl ch8, excl bg
ini([2, 3], I64, "ax23"); ini([1], I64, "ax1")
ini(np.array([0]+[1]*7+[0]+[1]).reshape(1,10,1,1), F32, "cmask") # count channels 1-7,9
ini(np.arange(0,10).reshape(1,10,1,1).astype(np.float32), F32, "chval")
ini(np.arange(N).reshape(1, 1, N, 1).astype(np.float32), F32, "iotaR")
ini(np.arange(N).reshape(1, 1, 1, N).astype(np.float32), F32, "iotaC")
ini(np.arange(N).reshape(1, 1, N).astype(np.float32), F32, "iota1")
ini([1, 1, N, 1], I64, "shRN1"); ini([1, 1, 1, N], I64, "shR1N")
ini(np.float32(0.5), F32, "half")
ini(np.arange(0, 10).reshape(1, 10, 1, 1).astype(np.float16), F16, "pal")
ini(np.float16(-1.0), F16, "neg1"); ini(np.float16(0.0), F16, "zero16")
ini([0,0,0,0, 0,0,30-N,30-N], I64, "pad30")

# ---- majority / minority color from per-channel counts (full 30x30; counts are tiny) ----
n("ReduceSum", ["input", "ax23"], "cnt", [1,10,1,1], F32, keepdims=1)
n("Mul", ["cnt", "cmask"], "cntm", [1,10,1,1], F32)
n("ArgMax", ["cntm"], "maj_i", [1,1,1,1], I64, axis=1, keepdims=1)
n("Cast", ["maj_i"], "maj32", [1,1,1,1], F32, to=F32)
n("Greater", ["cntm", "half"], "pres", [1,10,1,1], BOOL)        # which counted colors present
n("Cast", ["pres"], "presf", [1,10,1,1], F32, to=F32)
n("Mul", ["presf", "chval"], "pcv", [1,10,1,1], F32)
n("ReduceSum", ["pcv", "ax1"], "sumcol", [1,1,1,1], F32, keepdims=1)  # = maj + min
n("Sub", ["sumcol", "maj32"], "min32", [1,1,1,1], F32)
n("Cast", ["maj32"], "majf", [1,1,1,1], F16, to=F16)
n("Cast", ["min32"], "minf", [1,1,1,1], F16, to=F16)

# ---- cropped row/col occupancy via single-axis Einsum-crop: (1,1,N), not (1,1,N,N) ----
n("Einsum", ["input", "w_fg", "E"], "rowfg", [1,1,N], F32, equation="nkij,ck,pi->ncp")
n("Einsum", ["input", "w_fg", "E"], "colfg", [1,1,N], F32, equation="nkij,ck,qj->ncq")
n("Einsum", ["input", "w_all", "E"], "rowall", [1,1,N], F32, equation="nkij,ck,pi->ncp")
n("Einsum", ["input", "w_all", "E"], "colall", [1,1,N], F32, equation="nkij,ck,qj->ncq")

# ---- bbox of fg: first/last occupied row & col (binarize so ArgMax=FIRST, not max-count) ----
n("Greater", ["rowfg", "half"], "rany", [1,1,N], BOOL)
n("Greater", ["colfg", "half"], "cany", [1,1,N], BOOL)
n("Cast", ["rany"], "ranyf", [1,1,N], F32, to=F32)
n("Cast", ["cany"], "canyf", [1,1,N], F32, to=F32)
n("ArgMax", ["ranyf"], "rmin_i", [1,1,1], I64, axis=2, keepdims=1)
n("ArgMax", ["canyf"], "cmin_i", [1,1,1], I64, axis=2, keepdims=1)
n("Cast", ["rmin_i"], "rmin", [1,1,1], F32, to=F32)   # (1,1,1) broadcasts vs iotaR/iotaC
n("Cast", ["cmin_i"], "cmin", [1,1,1], F32, to=F32)
n("Mul", ["iota1", "ranyf"], "rmul", [1,1,N], F32)
n("ReduceMax", ["rmul"], "rmax", [1,1,1], F32, axes=[2], keepdims=1)
n("Mul", ["iota1", "canyf"], "cmul", [1,1,N], F32)
n("ReduceMax", ["cmul"], "cmax", [1,1,1], F32, axes=[2], keepdims=1)

# ---- ingrid extent = outer product of all-channel row/col occupancy ----
n("Greater", ["rowall", "half"], "rallb", [1,1,N], BOOL)
n("Greater", ["colall", "half"], "callb", [1,1,N], BOOL)
n("Reshape", ["rallb", "shRN1"], "rall4", [1,1,N,1], BOOL)
n("Reshape", ["callb", "shR1N"], "call4", [1,1,1,N], BOOL)
n("And", ["rall4", "call4"], "ingrid", [1,1,N,N], BOOL)

# ---- in-bbox mask + border ring ----
n("GreaterOrEqual", ["iotaR", "rmin"], "rge", [1,1,N,1], BOOL)
n("LessOrEqual", ["iotaR", "rmax"], "rle", [1,1,N,1], BOOL)
n("And", ["rge", "rle"], "inrow", [1,1,N,1], BOOL)
n("GreaterOrEqual", ["iotaC", "cmin"], "cge", [1,1,1,N], BOOL)
n("LessOrEqual", ["iotaC", "cmax"], "cle", [1,1,1,N], BOOL)
n("And", ["cge", "cle"], "incol", [1,1,1,N], BOOL)
n("And", ["inrow", "incol"], "inbox", [1,1,N,N], BOOL)
n("Equal", ["iotaR", "rmin"], "ratmin", [1,1,N,1], BOOL)
n("Equal", ["iotaR", "rmax"], "ratmax", [1,1,N,1], BOOL)
n("Or", ["ratmin", "ratmax"], "redge", [1,1,N,1], BOOL)
n("Equal", ["iotaC", "cmin"], "catmin", [1,1,1,N], BOOL)
n("Equal", ["iotaC", "cmax"], "catmax", [1,1,1,N], BOOL)
n("Or", ["catmin", "catmax"], "cedge", [1,1,1,N], BOOL)
n("Or", ["redge", "cedge"], "edge", [1,1,N,N], BOOL)
n("And", ["inbox", "edge"], "border", [1,1,N,N], BOOL)

# ---- value plane via nested Where (bool masks select fp16 scalars directly) ----
# out-of-grid -> -1 ; in-grid bg -> 0 ; box interior -> min ; box border -> maj
n("Where", ["ingrid", "zero16", "neg1"], "start", [1,1,N,N], F16)
n("Where", ["inbox", "minf", "start"], "inner", [1,1,N,N], F16)
n("Where", ["border", "majf", "inner"], "masked", [1,1,N,N], F16)
n("Equal", ["masked", "pal"], "oh", [1,10,N,N], BOOL)
n("Pad", ["oh", "pad30"], "output", [1,10,30,30], BOOL)

g = H.make_graph(nodes, "t281", [H.make_tensor_value_info("input", F32, [1,10,30,30])],
                 [H.make_tensor_value_info("output", BOOL, [1,10,30,30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task281_cropfill.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task281.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
def oh(g):
    g = np.array(g); a = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(g.shape[0]):
        for c in range(g.shape[1]): a[0, g[r, c], r, c] = 1.0
    return a
ok = 0; bad = []
for i, e in enumerate(ex):
    out = sess.run(None, {"input": oh(e["input"])})[0][0] > 0.0
    exp = np.array(e["output"]); eh = np.zeros((10, 30, 30), bool)
    for r in range(exp.shape[0]):
        for c in range(exp.shape[1]): eh[exp[r, c], r, c] = True
    if np.array_equal(out, eh): ok += 1
    elif len(bad) < 5: bad.append(i)
print(f"ORT exact: {ok}/{len(ex)}  fails {bad}")
res = scorer.evaluate(m, d, run_examples=True)
print(f"cost={res['cost']} params={res['params']} memory={res['memory']} points={res['points']:.3f} ready={res['ready']}")
