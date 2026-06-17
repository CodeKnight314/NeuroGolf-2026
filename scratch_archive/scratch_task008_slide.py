"""task008: exactly 2 colored shapes. The color-2 shape (mover) slides toward the other
(anchor) shape until their bounding boxes are 4-adjacent, along whichever single axis they are
separated on (columns overlap -> vertical slide; rows overlap -> horizontal slide). bbox-contact
rule verified 266/266. Grids <=16x16 -> build at N=16.

Works entirely in the value+1 plane Vp1 (in-grid bg=1, color k=k+1, out-of-grid=0): then
  outp1 = Vp1 + 2*(shifted_mover - mover)
re-creates the whole output (anchor kept, old mover cell -> bg, new mover cell -> 3) with no
ingrid mask and no per-color assembly. Mover translated by two shift-matrix Einsums built from a
single constant difference matrix diff[i,j]=j-i:  Srow=Equal(diff,-dr), Scol=Equal(diff,dc).
See notes/task008.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
N = 16
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs

E = np.eye(30, dtype=np.float32)[:N]
ini(E, F32, "E")
ini(np.arange(1, 11).reshape(1, 10).astype(np.float32), F32, "wp1")     # value+1 weights
ini((np.arange(N)[None, :] - np.arange(N)[:, None]).astype(np.float16), F16, "diff")  # diff[i,j]=j-i
ini(np.arange(N).reshape(1, 1, N, 1).astype(np.float16), F16, "iotaR")
ini(np.arange(N).reshape(1, 1, 1, N).astype(np.float16), F16, "iotaC")
ini(np.float32(2.5), F32, "two5"); ini(np.float32(1.5), F32, "one5"); ini(np.float32(3.5), F32, "thr5")
ini(np.float16(0.5), F16, "half16"); ini(np.float16(1.0), F16, "one16"); ini(np.float16(2.0), F16, "two16")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float16), F16, "palp1")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")
ini([1, 1], I64, "sh11")

# ---- value+1 crop plane ----
n("Einsum", ["input", "wp1", "E", "E"], "Vp1", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")

# ---- mover(color2 -> Vp1==3) and anchor(in-grid, !=bg, !=2 -> Vp1>=2 and Vp1!=3) ----
n("Greater", ["Vp1", "two5"], "ge3", [1, 1, N, N], BOOL)        # Vp1 >= 3  (color>=2)
n("Less", ["Vp1", "thr5"], "le3", [1, 1, N, N], BOOL)           # Vp1 <= 3
n("And", ["ge3", "le3"], "M2", [1, 1, N, N], BOOL)              # Vp1 == 3  -> mover
n("Greater", ["Vp1", "one5"], "nzc", [1, 1, N, N], BOOL)        # Vp1 >= 2  (in-grid non-bg)
n("Not", ["M2"], "notM2", [1, 1, N, N], BOOL)
n("And", ["nzc", "notM2"], "A", [1, 1, N, N], BOOL)             # anchor
n("Cast", ["M2"], "M2f", [1, 1, N, N], F16, to=F16)
n("Cast", ["A"], "Af", [1, 1, N, N], F16, to=F16)

# ---- per-axis occupancy ----
n("ReduceMax", ["M2f"], "mrow", [1, 1, N, 1], F16, axes=[3], keepdims=1)
n("ReduceMax", ["M2f"], "mcol", [1, 1, 1, N], F16, axes=[2], keepdims=1)
n("ReduceMax", ["Af"], "arow", [1, 1, N, 1], F16, axes=[3], keepdims=1)
n("ReduceMax", ["Af"], "acol", [1, 1, 1, N], F16, axes=[2], keepdims=1)

# ---- bbox corners (scalars 1,1,1,1, f16) ----
n("ArgMax", ["mrow"], "mr0_i", [1, 1, 1, 1], I64, axis=2, keepdims=1); n("Cast", ["mr0_i"], "mr0", [1, 1, 1, 1], F16, to=F16)
n("Mul", ["iotaR", "mrow"], "mr_m", [1, 1, N, 1], F16); n("ReduceMax", ["mr_m"], "mr1", [1, 1, 1, 1], F16, axes=[2, 3], keepdims=1)
n("ArgMax", ["mcol"], "mc0_i", [1, 1, 1, 1], I64, axis=3, keepdims=1); n("Cast", ["mc0_i"], "mc0", [1, 1, 1, 1], F16, to=F16)
n("Mul", ["iotaC", "mcol"], "mc_m", [1, 1, 1, N], F16); n("ReduceMax", ["mc_m"], "mc1", [1, 1, 1, 1], F16, axes=[2, 3], keepdims=1)
n("ArgMax", ["arow"], "ar0_i", [1, 1, 1, 1], I64, axis=2, keepdims=1); n("Cast", ["ar0_i"], "ar0", [1, 1, 1, 1], F16, to=F16)
n("Mul", ["iotaR", "arow"], "ar_m", [1, 1, N, 1], F16); n("ReduceMax", ["ar_m"], "ar1", [1, 1, 1, 1], F16, axes=[2, 3], keepdims=1)
n("ArgMax", ["acol"], "ac0_i", [1, 1, 1, 1], I64, axis=3, keepdims=1); n("Cast", ["ac0_i"], "ac0", [1, 1, 1, 1], F16, to=F16)
n("Mul", ["iotaC", "acol"], "ac_m", [1, 1, 1, N], F16); n("ReduceMax", ["ac_m"], "ac1", [1, 1, 1, 1], F16, axes=[2, 3], keepdims=1)

# ---- axis: columns overlap -> vertical ----
n("Mul", ["mcol", "acol"], "ovl_m", [1, 1, 1, N], F16); n("ReduceMax", ["ovl_m"], "ovl", [1, 1, 1, 1], F16, axes=[2, 3], keepdims=1)
n("Greater", ["ovl", "half16"], "colov", [1, 1, 1, 1], BOOL)

# ---- displacement (one axis active) ----
n("Less", ["mr1", "ar0"], "mAbove", [1, 1, 1, 1], BOOL)
n("Sub", ["ar0", "mr1"], "vd0", [1, 1, 1, 1], F16); n("Sub", ["vd0", "one16"], "dr_down", [1, 1, 1, 1], F16)
n("Sub", ["ar1", "mr0"], "vu0", [1, 1, 1, 1], F16); n("Add", ["vu0", "one16"], "dr_up", [1, 1, 1, 1], F16)
n("Where", ["mAbove", "dr_down", "dr_up"], "dr_v", [1, 1, 1, 1], F16)
n("Less", ["mc1", "ac0"], "mLeft", [1, 1, 1, 1], BOOL)
n("Sub", ["ac0", "mc1"], "hr0", [1, 1, 1, 1], F16); n("Sub", ["hr0", "one16"], "dc_right", [1, 1, 1, 1], F16)
n("Sub", ["ac1", "mc0"], "hl0", [1, 1, 1, 1], F16); n("Add", ["hl0", "one16"], "dc_left", [1, 1, 1, 1], F16)
n("Where", ["mLeft", "dc_right", "dc_left"], "dc_h", [1, 1, 1, 1], F16)
n("Cast", ["colov"], "colovf", [1, 1, 1, 1], F16, to=F16)
n("Mul", ["dr_v", "colovf"], "dr4", [1, 1, 1, 1], F16)           # dr = colov ? dr_v : 0
n("Sub", ["one16", "colovf"], "ncolovf", [1, 1, 1, 1], F16)
n("Mul", ["dc_h", "ncolovf"], "dc4", [1, 1, 1, 1], F16)          # dc = colov ? 0 : dc_h
n("Reshape", ["dr4", "sh11"], "dr2", [1, 1], F16); n("Reshape", ["dc4", "sh11"], "dc2", [1, 1], F16)
n("Neg", ["dr2"], "ndr", [1, 1], F16)

# ---- shift matrices from constant diff[i,j]=j-i:  Srow=Equal(diff,-dr), Scol=Equal(diff,dc) ----
n("Equal", ["diff", "ndr"], "Srow_b", [N, N], BOOL); n("Cast", ["Srow_b"], "Srow", [N, N], F16, to=F16)
n("Equal", ["diff", "dc2"], "Scol_b", [N, N], BOOL); n("Cast", ["Scol_b"], "Scol", [N, N], F16, to=F16)
n("Einsum", ["Srow", "M2f"], "trow", [1, 1, N, N], F16, equation="rk,nckq->ncrq")
n("Einsum", ["trow", "Scol"], "shifted", [1, 1, N, N], F16, equation="ncrk,kq->ncrq")

# ---- outp1 = Vp1 + 2*(shifted - mover) ----
n("Cast", ["Vp1"], "Vp1h", [1, 1, N, N], F16, to=F16)
n("Sub", ["shifted", "M2f"], "sm", [1, 1, N, N], F16)
n("Mul", ["sm", "two16"], "sm2", [1, 1, N, N], F16)
n("Add", ["Vp1h", "sm2"], "outp1", [1, 1, N, N], F16)
n("Pad", ["outp1", "pad30"], "padded", [1, 1, 30, 30], F16)
n("Equal", ["padded", "palp1"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t008", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task008_slide.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task008.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
