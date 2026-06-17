"""task225: a solid 2x2 color block (cells a=TL,b=TR,c=BL,d=BR) at top-left (p,q). Output keeps the
block and adds four 2x2 "exploded" copies at the diagonal corners, each the DIAGONALLY-OPPOSITE
cell's color (point reflection through the block center):
  BR-outer (p+2,q+2)=a   TL-outer (p-2,q-2)=d   TR-outer (p-2,q+2)=c   BL-outer (p+2,q-2)=b
clipped to grid. Verified 265/265 numpy. Fixed 6x6 -> N=6 (banked net cost 10190 wasted the 30x30
frame; at N=6 every spatial plane is 36 elts).

Construction: V-plane crop; (p,q)=ArgMax of row/col nonzero occupancy. a,b,c,d via row-extract
(ReduceMax of V*Eq(r,p)) then col-pick. Four outer blocks placed as row-band (x) col-band outer
products (GE&LE with iota in [0,6) auto-clips off-grid). outV = V + outerblocks (disjoint supports).
See notes/task225.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
N = 6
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
ini(np.arange(0, 10).reshape(1, 10).astype(np.float32), F32, "wval")
ini(np.arange(N).reshape(1, 1, N, 1).astype(np.float16), F16, "iotaR")
ini(np.arange(N).reshape(1, 1, 1, N).astype(np.float16), F16, "iotaC")
ini(np.float16(0.5), F16, "half16"); ini(np.float16(1.0), F16, "one16")
ini(np.float16(2.0), F16, "two16"); ini(np.float16(3.0), F16, "three16")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float16), F16, "palp1")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

# value plane + block top-left (p,q)
n("Einsum", ["input", "wval", "E", "E"], "V", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("Cast", ["V"], "Vh", [1, 1, N, N], F16, to=F16)
n("Greater", ["Vh", "half16"], "nz", [1, 1, N, N], BOOL); n("Cast", ["nz"], "nzf", [1, 1, N, N], F16, to=F16)
n("ReduceMax", ["nzf"], "rocc", [1, 1, N, 1], F16, axes=[3], keepdims=1)
n("ReduceMax", ["nzf"], "cocc", [1, 1, 1, N], F16, axes=[2], keepdims=1)
n("ArgMax", ["rocc"], "pi", [1, 1, 1, 1], I64, axis=2, keepdims=1); n("Cast", ["pi"], "pf", [1, 1, 1, 1], F16, to=F16)
n("ArgMax", ["cocc"], "qi", [1, 1, 1, 1], I64, axis=3, keepdims=1); n("Cast", ["qi"], "qf", [1, 1, 1, 1], F16, to=F16)
n("Add", ["pf", "one16"], "p1", [1, 1, 1, 1], F16)

# extract a,b,c,d (top/bottom rows of the block, then pick cols q,q+1)
n("Equal", ["iotaR", "pf"], "rEp", [1, 1, N, 1], BOOL); n("Cast", ["rEp"], "rEpf", [1, 1, N, 1], F16, to=F16)
n("Equal", ["iotaR", "p1"], "rEp1", [1, 1, N, 1], BOOL); n("Cast", ["rEp1"], "rEp1f", [1, 1, N, 1], F16, to=F16)
n("Mul", ["Vh", "rEpf"], "vtop_", [1, 1, N, N], F16); n("ReduceMax", ["vtop_"], "vtop", [1, 1, 1, N], F16, axes=[2], keepdims=1)
n("Mul", ["Vh", "rEp1f"], "vbot_", [1, 1, N, N], F16); n("ReduceMax", ["vbot_"], "vbot", [1, 1, 1, N], F16, axes=[2], keepdims=1)
n("Add", ["qf", "one16"], "q1", [1, 1, 1, 1], F16)
n("Equal", ["iotaC", "qf"], "cEq", [1, 1, 1, N], BOOL); n("Cast", ["cEq"], "cEqf", [1, 1, 1, N], F16, to=F16)
n("Equal", ["iotaC", "q1"], "cEq1", [1, 1, 1, N], BOOL); n("Cast", ["cEq1"], "cEq1f", [1, 1, 1, N], F16, to=F16)
n("Mul", ["vtop", "cEqf"], "a_", [1, 1, 1, N], F16); n("ReduceMax", ["a_"], "A", [1, 1, 1, 1], F16, axes=[3], keepdims=1)
n("Mul", ["vtop", "cEq1f"], "b_", [1, 1, 1, N], F16); n("ReduceMax", ["b_"], "B", [1, 1, 1, 1], F16, axes=[3], keepdims=1)
n("Mul", ["vbot", "cEqf"], "c_", [1, 1, 1, N], F16); n("ReduceMax", ["c_"], "Cc", [1, 1, 1, 1], F16, axes=[3], keepdims=1)
n("Mul", ["vbot", "cEq1f"], "d_", [1, 1, 1, N], F16); n("ReduceMax", ["d_"], "Dd", [1, 1, 1, 1], F16, axes=[3], keepdims=1)

# outer-block row/col bands (GE & LE; iota in [0,6) auto-clips off-grid)
n("Sub", ["pf", "two16"], "pm2", [1, 1, 1, 1], F16); n("Sub", ["pf", "one16"], "pm1", [1, 1, 1, 1], F16)
n("Add", ["pf", "two16"], "pp2", [1, 1, 1, 1], F16); n("Add", ["pf", "three16"], "pp3", [1, 1, 1, 1], F16)
n("Sub", ["qf", "two16"], "qm2", [1, 1, 1, 1], F16); n("Sub", ["qf", "one16"], "qm1", [1, 1, 1, 1], F16)
n("Add", ["qf", "two16"], "qp2", [1, 1, 1, 1], F16); n("Add", ["qf", "three16"], "qp3", [1, 1, 1, 1], F16)
n("GreaterOrEqual", ["iotaR", "pm2"], "rt_a", [1, 1, N, 1], BOOL); n("LessOrEqual", ["iotaR", "pm1"], "rt_b", [1, 1, N, 1], BOOL)
n("And", ["rt_a", "rt_b"], "rTop", [1, 1, N, 1], BOOL); n("Cast", ["rTop"], "rTopf", [1, 1, N, 1], F16, to=F16)
n("GreaterOrEqual", ["iotaR", "pp2"], "rb_a", [1, 1, N, 1], BOOL); n("LessOrEqual", ["iotaR", "pp3"], "rb_b", [1, 1, N, 1], BOOL)
n("And", ["rb_a", "rb_b"], "rBot", [1, 1, N, 1], BOOL); n("Cast", ["rBot"], "rBotf", [1, 1, N, 1], F16, to=F16)
n("GreaterOrEqual", ["iotaC", "qm2"], "cl_a", [1, 1, 1, N], BOOL); n("LessOrEqual", ["iotaC", "qm1"], "cl_b", [1, 1, 1, N], BOOL)
n("And", ["cl_a", "cl_b"], "cLeft", [1, 1, 1, N], BOOL); n("Cast", ["cLeft"], "cLeftf", [1, 1, 1, N], F16, to=F16)
n("GreaterOrEqual", ["iotaC", "qp2"], "cr_a", [1, 1, 1, N], BOOL); n("LessOrEqual", ["iotaC", "qp3"], "cr_b", [1, 1, 1, N], BOOL)
n("And", ["cr_a", "cr_b"], "cRight", [1, 1, 1, N], BOOL); n("Cast", ["cRight"], "cRightf", [1, 1, 1, N], F16, to=F16)

# topBand = d*cLeft + c*cRight (TL-outer=d, TR-outer=c); botBand = b*cLeft + a*cRight (BL=b, BR=a)
n("Mul", ["Dd", "cLeftf"], "tl", [1, 1, 1, N], F16); n("Mul", ["Cc", "cRightf"], "tr", [1, 1, 1, N], F16)
n("Add", ["tl", "tr"], "topBand", [1, 1, 1, N], F16)
n("Mul", ["B", "cLeftf"], "bl", [1, 1, 1, N], F16); n("Mul", ["A", "cRightf"], "br", [1, 1, 1, N], F16)
n("Add", ["bl", "br"], "botBand", [1, 1, 1, N], F16)
n("Mul", ["rTopf", "topBand"], "oT", [1, 1, N, N], F16); n("Mul", ["rBotf", "botBand"], "oB", [1, 1, N, N], F16)
n("Add", ["oT", "oB"], "outer", [1, 1, N, N], F16)
n("Add", ["Vh", "outer"], "outV", [1, 1, N, N], F16)

# value+1 collapse, pad, equal palette
n("Add", ["outV", "one16"], "Vp1", [1, 1, N, N], F16)
n("Pad", ["Vp1", "pad30"], "padded", [1, 1, 30, 30], F16)
n("Equal", ["padded", "palp1"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t225", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task225_explode.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task225.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
