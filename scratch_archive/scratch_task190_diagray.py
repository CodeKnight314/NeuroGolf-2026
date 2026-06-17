"""task190: a solid 2x2 block of color C, with up to 4 diagonal "spark" cells one step off its
corners. Each present spark extends a diagonal ray to the grid edge (away from the block). The two
rays live on the block's MAIN diagonal (c-r = q-p; TL up-left + BR down-right) and ANTI diagonal
(c+r = p+q+1; TR up-right + BL down-left). Block kept. Verified 266/266 numpy. Fixed 10x10 -> N=10
(banked cost 11204). Single color plane.

Construction: V-plane crop; C=ReduceMax(V) (one color). Block top-left (p,q) via Conv(nz, ones2x2,
pad bottom-right)==4 then ArgMax. Spark presence = value at the 4 corner-diagonal cells (row-extract
then col-pick). Rays = Equal(diff,md)/Equal(sum,ad) gated by (row above/below block) AND the matching
spark bool. out = block OR rays, colored C. See notes/task190.md."""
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

E = np.eye(30, dtype=np.float32)[:N]
ini(E, F32, "E")
ini(np.arange(0, 10).reshape(1, 10).astype(np.float32), F32, "wval")
ini((np.arange(N)[None, :] - np.arange(N)[:, None]).astype(np.float16), F16, "diff")  # c-r
ini((np.arange(N)[None, :] + np.arange(N)[:, None]).astype(np.float16), F16, "summ")  # c+r
ini(np.arange(N).reshape(1, 1, N, 1).astype(np.float16), F16, "iotaR")
ini(np.arange(N).reshape(1, 1, 1, N).astype(np.float16), F16, "iotaC")
ini(np.ones((1, 1, 2, 2), np.float16), F16, "k2")
ini(np.float16(0.5), F16, "half16"); ini(np.float16(1.0), F16, "one16"); ini(np.float16(2.0), F16, "two16")
ini(np.float16(4.0), F16, "four16")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float16), F16, "palp1")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

# value plane, color C, nonzero
n("Einsum", ["input", "wval", "E", "E"], "V", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("Cast", ["V"], "Vh", [1, 1, N, N], F16, to=F16)
n("ReduceMax", ["Vh"], "C", [1, 1, 1, 1], F16, axes=[2, 3], keepdims=1)
n("Greater", ["Vh", "half16"], "nz", [1, 1, N, N], BOOL); n("Cast", ["nz"], "nzf", [1, 1, N, N], F16, to=F16)

# block top-left (p,q): Conv 2x2 ones (pad bottom-right) == 4
n("Conv", ["nzf", "k2"], "cnt2", [1, 1, N, N], F16, pads=[0, 0, 1, 1])
n("Equal", ["cnt2", "four16"], "blk", [1, 1, N, N], BOOL); n("Cast", ["blk"], "blkf", [1, 1, N, N], F16, to=F16)
n("ReduceMax", ["blkf"], "prow", [1, 1, N, 1], F16, axes=[3], keepdims=1)
n("ReduceMax", ["blkf"], "pcol", [1, 1, 1, N], F16, axes=[2], keepdims=1)
n("ArgMax", ["prow"], "pi", [1, 1, 1, 1], I64, axis=2, keepdims=1); n("Cast", ["pi"], "pf", [1, 1, 1, 1], F16, to=F16)
n("ArgMax", ["pcol"], "qi", [1, 1, 1, 1], I64, axis=3, keepdims=1); n("Cast", ["qi"], "qf", [1, 1, 1, 1], F16, to=F16)
n("Add", ["pf", "one16"], "p1", [1, 1, 1, 1], F16); n("Add", ["qf", "one16"], "q1", [1, 1, 1, 1], F16)
n("Sub", ["qf", "pf"], "md", [1, 1, 1, 1], F16); n("Add", ["pf", "qf"], "ad0", [1, 1, 1, 1], F16); n("Add", ["ad0", "one16"], "ad", [1, 1, 1, 1], F16)
n("Sub", ["pf", "one16"], "pm1", [1, 1, 1, 1], F16); n("Add", ["pf", "two16"], "pp2", [1, 1, 1, 1], F16)
n("Sub", ["qf", "one16"], "qm1", [1, 1, 1, 1], F16); n("Add", ["qf", "two16"], "qp2", [1, 1, 1, 1], F16)

# spark presence at 4 corner-diagonal cells
n("Equal", ["iotaR", "pm1"], "rm1", [1, 1, N, 1], BOOL); n("Cast", ["rm1"], "rm1f", [1, 1, N, 1], F16, to=F16)
n("Equal", ["iotaR", "pp2"], "rp2", [1, 1, N, 1], BOOL); n("Cast", ["rp2"], "rp2f", [1, 1, N, 1], F16, to=F16)
n("Mul", ["Vh", "rm1f"], "vrm1_", [1, 1, N, N], F16); n("ReduceMax", ["vrm1_"], "vrm1", [1, 1, 1, N], F16, axes=[2], keepdims=1)
n("Mul", ["Vh", "rp2f"], "vrp2_", [1, 1, N, N], F16); n("ReduceMax", ["vrp2_"], "vrp2", [1, 1, 1, N], F16, axes=[2], keepdims=1)
n("Equal", ["iotaC", "qm1"], "cm1", [1, 1, 1, N], BOOL); n("Cast", ["cm1"], "cm1f", [1, 1, 1, N], F16, to=F16)
n("Equal", ["iotaC", "qp2"], "cp2", [1, 1, 1, N], BOOL); n("Cast", ["cp2"], "cp2f", [1, 1, 1, N], F16, to=F16)
n("Mul", ["vrm1", "cm1f"], "tl_", [1, 1, 1, N], F16); n("ReduceMax", ["tl_"], "vTL", [1, 1, 1, 1], F16, axes=[3], keepdims=1); n("Greater", ["vTL", "half16"], "TLs", [1, 1, 1, 1], BOOL)
n("Mul", ["vrm1", "cp2f"], "tr_", [1, 1, 1, N], F16); n("ReduceMax", ["tr_"], "vTR", [1, 1, 1, 1], F16, axes=[3], keepdims=1); n("Greater", ["vTR", "half16"], "TRs", [1, 1, 1, 1], BOOL)
n("Mul", ["vrp2", "cm1f"], "bl_", [1, 1, 1, N], F16); n("ReduceMax", ["bl_"], "vBL", [1, 1, 1, 1], F16, axes=[3], keepdims=1); n("Greater", ["vBL", "half16"], "BLs", [1, 1, 1, 1], BOOL)
n("Mul", ["vrp2", "cp2f"], "br_", [1, 1, 1, N], F16); n("ReduceMax", ["br_"], "vBR", [1, 1, 1, 1], F16, axes=[3], keepdims=1); n("Greater", ["vBR", "half16"], "BRs", [1, 1, 1, 1], BOOL)

# rays on main/anti diagonal, gated by row-band and matching spark
n("Equal", ["diff", "md"], "mainM", [1, 1, N, N], BOOL)
n("Equal", ["summ", "ad"], "antiM", [1, 1, N, N], BOOL)
n("Less", ["iotaR", "pf"], "rUp", [1, 1, N, 1], BOOL); n("Greater", ["iotaR", "p1"], "rDn", [1, 1, N, 1], BOOL)
n("And", ["rUp", "TLs"], "uM", [1, 1, N, 1], BOOL); n("And", ["rDn", "BRs"], "dM", [1, 1, N, 1], BOOL); n("Or", ["uM", "dM"], "mSel", [1, 1, N, 1], BOOL)
n("And", ["mainM", "mSel"], "mainRay", [1, 1, N, N], BOOL)
n("And", ["rUp", "TRs"], "uA", [1, 1, N, 1], BOOL); n("And", ["rDn", "BLs"], "dA", [1, 1, N, 1], BOOL); n("Or", ["uA", "dA"], "aSel", [1, 1, N, 1], BOOL)
n("And", ["antiM", "aSel"], "antiRay", [1, 1, N, N], BOOL)
n("Or", ["mainRay", "antiRay"], "rays", [1, 1, N, N], BOOL)

# block mask + union
n("GreaterOrEqual", ["iotaR", "pf"], "ge_r", [1, 1, N, 1], BOOL); n("LessOrEqual", ["iotaR", "p1"], "le_r", [1, 1, N, 1], BOOL); n("And", ["ge_r", "le_r"], "rBlk", [1, 1, N, 1], BOOL)
n("GreaterOrEqual", ["iotaC", "qf"], "ge_c", [1, 1, 1, N], BOOL); n("LessOrEqual", ["iotaC", "q1"], "le_c", [1, 1, 1, N], BOOL); n("And", ["ge_c", "le_c"], "cBlk", [1, 1, 1, N], BOOL)
n("And", ["rBlk", "cBlk"], "blockM", [1, 1, N, N], BOOL)
n("Or", ["blockM", "rays"], "outM", [1, 1, N, N], BOOL); n("Cast", ["outM"], "outMf", [1, 1, N, N], F16, to=F16)
n("Mul", ["outMf", "C"], "outV", [1, 1, N, N], F16)
n("Add", ["outV", "one16"], "Vp1", [1, 1, N, N], F16)
n("Pad", ["Vp1", "pad30"], "padded", [1, 1, 30, 30], F16)
n("Equal", ["padded", "palp1"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t190", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task190_diagray.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task190.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
