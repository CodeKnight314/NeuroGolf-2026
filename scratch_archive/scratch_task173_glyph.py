"""task173: complete partial glyphs via local axis-neighbor templates. VARIABLE size, 266/266.

RULE (branchless cascade, verified 266/266 in numpy):
For each axis in {H(left/right), V(up/down), D1(UL/DR), D2(UR/DL)}:
  - DETECT M[c,b]=1 iff exists cell V==c with both axis-neighbors==b (b!=0,b!=c). Bijective per axis.
  - cvec[b]=c (b->c map), bvec[c]=b (c->b map), both from M.
  - COMPLETE  cc = empty * cvec[n1] * (n1==n2)            (fill empty where both neighbors agree on b)
  - STAMP     sc = empty * (bvec[n1] + bvec[n2])           (paint b onto empty axis-neighbors of c-cells)
out = V + Max(ccH,ccV,ccD1,ccD2, scH,scV,scD1,scD2)        (layers agree where >1 fire -> Max==first-nonzero)

WIN ANGLE vs the @78195 derive-salvage fallback: NO int32 gather, NO 10-channel shifted one-hot planes.
Shifts are folded into einsum shift-matrices that emit VALUE planes directly. complete = one einsum/axis
(5-op H/V, 7-op diag); detect M = same pattern -> (1,10,10); maps cvec/bvec = tiny matmuls off M; stamp =
paint(O.bvec, one einsum) then a 3x3 Conv neighbor-sum (the kernel handles the diagonal pair for free).
Cascade collapses to ONE Max (verified: <=2 layers ever fire on a cell, and they always agree)."""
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

P30 = [1, 1, 30, 30]; PV = [1, 30, 30]; M10 = [1, 10, 10]; V10 = [1, 10]

# ---- constants ----
ini(np.arange(10), F32, "ar10")                                   # value weights / map weights
Sm = np.eye(30, k=1).astype(np.float32)                            # S[x,w]=1 iff x=w-1  (read index-1 neighbor)
Sp = np.eye(30, k=-1).astype(np.float32)                           # S[x,w]=1 iff x=w+1  (read index+1 neighbor)
ini(Sm, F32, "Sm"); ini(Sp, F32, "Sp")
# mask for M: keep [c,b] iff c!=b and c!=0 and b!=0
maskCB = np.ones((10, 10), np.float32)
np.fill_diagonal(maskCB, 0.0); maskCB[0, :] = 0.0; maskCB[:, 0] = 0.0
ini(maskCB.reshape(1, 10, 10), F32, "maskCB")
ini(np.float32(0.0), F32, "zero"); ini(np.float32(1.0), F32, "one")
ini([10], I64, "sh10"); ini([1, 1, 30, 30], I64, "sh11NN"); ini([1, 1, 30, 30], I64, "shV"); ini([1], I64, "axes1")
ini((np.arange(1, 11)).reshape(1, 10, 1, 1).astype(np.float32), F32, "pal")  # value+1 palette 1..10
# 3x3 stamp kernels (neighbor-sum over the axis pair), Conv weight (1,1,3,3)
K = {"H":  [[0,0,0],[1,0,1],[0,0,0]],
     "V":  [[0,1,0],[0,0,0],[0,1,0]],
     "D1": [[1,0,0],[0,0,0],[0,0,1]],
     "D2": [[0,0,1],[0,0,0],[1,0,0]]}
for k, v in K.items():
    ini(np.array(v).reshape(1, 1, 3, 3), F32, "K"+k)

# ---- value plane V (1,1,30,30) and grid masks ----
n("Einsum", ["input", "ar10"], "Vraw", PV, F32, equation="nchw,c->nhw")
n("Reshape", ["Vraw", "shV"], "V", P30, F32)
n("ReduceSum", ["input", "axes1"], "inGrid", P30, F32, keepdims=1)          # one-hot -> 1 in-grid, 0 off
n("Equal", ["V", "zero"], "emptyB", P30, BOOL); n("Cast", ["emptyB"], "emptyF", P30, F32, to=F32)

# per-axis complete-einsum specs: (equation, [operand names after the 3 O's are matrices])
CC = {
 "H":  ("nbhx,nbhy,xw,yw,b->nhw",      ["Sm", "Sp"]),
 "V":  ("nbpw,nbqw,ph,qh,b->nhw",      ["Sm", "Sp"]),
 "D1": ("nbpx,nbqy,ph,xw,qh,yw,b->nhw",["Sm", "Sm", "Sp", "Sp"]),
 "D2": ("nbpx,nbqy,ph,xw,qh,yw,b->nhw",["Sm", "Sp", "Sp", "Sm"]),
}
MM = {  # detect-matrix einsum: O[c] . S1[b] . S2[b] -> (1,10,10)
 "H":  ("nchw,nbhx,nbhy,xw,yw->ncb",      ["Sm", "Sp"]),
 "V":  ("nchw,nbpw,nbqw,ph,qh->ncb",      ["Sm", "Sp"]),
 "D1": ("nchw,nbpx,nbqy,ph,xw,qh,yw->ncb",["Sm", "Sm", "Sp", "Sp"]),
 "D2": ("nchw,nbpx,nbqy,ph,xw,qh,yw->ncb",["Sm", "Sp", "Sp", "Sm"]),
}
layers = []
for ax in ["H", "V", "D1", "D2"]:
    # detect M -> cvec,bvec
    meq, mmats = MM[ax]
    n("Einsum", ["input", "input", "input"] + mmats, "cnt"+ax, M10, F32, equation=meq)
    n("Mul", ["cnt"+ax, "maskCB"], "cntm"+ax, M10, F32)
    n("Greater", ["cntm"+ax, "zero"], "Mb"+ax, M10, BOOL); n("Cast", ["Mb"+ax], "Mf"+ax, M10, F32, to=F32)
    n("Einsum", ["Mf"+ax, "ar10"], "cvecR"+ax, V10, F32, equation="ncb,c->nb")   # b->c
    n("Reshape", ["cvecR"+ax, "sh10"], "cvec"+ax, [10], F32)
    n("Einsum", ["Mf"+ax, "ar10"], "bvecR"+ax, V10, F32, equation="ncb,b->nc")   # c->b
    n("Reshape", ["bvecR"+ax, "sh10"], "bvec"+ax, [10], F32)
    # complete
    ceq, cmats = CC[ax]
    n("Einsum", ["input", "input"] + cmats + ["cvec"+ax], "ccR"+ax, PV, F32, equation=ceq)
    n("Reshape", ["ccR"+ax, "sh11NN"], "cc"+ax, P30, F32)
    # stamp: paint = O . bvec  then 3x3 neighbor-sum conv
    n("Einsum", ["input", "bvec"+ax], "pR"+ax, PV, F32, equation="nchw,c->nhw")
    n("Reshape", ["pR"+ax, "sh11NN"], "paint"+ax, P30, F32)
    n("Conv", ["paint"+ax, "K"+ax], "sc"+ax, P30, F32, pads=[1,1,1,1], kernel_shape=[3,3])
    layers += ["cc"+ax, "sc"+ax]

# ---- combine: fill = empty * Max(layers); out = V + fill ----
n("Max", layers, "fillmax", P30, F32)
n("Mul", ["emptyF", "fillmax"], "fill", P30, F32)
n("Add", ["V", "fill"], "outval", P30, F32)
# ---- value+1 re-onehot (off-grid 0 matches no channel) ----
n("Add", ["outval", "one"], "ovp1", P30, F32)
n("Mul", ["ovp1", "inGrid"], "shifted", P30, F32)
n("Equal", ["shifted", "pal"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t173", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True)
path = "/tmp/ng/task173_glyph.onnx"; onnx.save(m, path)

import onnxruntime as ort
task = json.load(open("neurogolf-2026/task173.json"))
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
