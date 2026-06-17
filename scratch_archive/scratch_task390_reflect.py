"""task390: a colour-2 box (rectangle of 2s) with colour-5 shapes inside. Output reflects each interior
5 across the NEARER of the two parallel bars to the OUTSIDE (distance preserved), removes interior 5s,
keeps the box. Orientation = horizontal bars iff max row-count of 2s >= max col-count. Fixed 15x15.
Verified 266/266 numpy.

Lean build: handle BOTH orientations with ONE row-reflection by working in a "unified" frame -
transpose the 2-plane and 5-plane for vertical examples (Where(horiz, plane, planeT)), reflect rows
across the nearer horizontal bar, then transpose the result back for vertical. Reflection matrix is a
constant a+r table Equal'd against a per-r threshold (2*rtop if nearer top else 2*rbot)."""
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

E = np.eye(30, dtype=np.float32)[:N]
ini(E, F32, "E")
ini(np.eye(10, dtype=np.float32)[2].reshape(1, 10), F32, "w2")
ini(np.eye(10, dtype=np.float32)[5].reshape(1, 10), F32, "w5")
ini(np.float16(0.5), F16, "half16"); ini(np.float16(1.0), F16, "one16")
ini(np.float16(2.0), F16, "two16"); ini(np.float16(5.0), F16, "five16"); ini(np.float16(N - 1), F16, "Nm1")
ini(np.arange(N).reshape(1, 1, N, 1).astype(np.float16), F16, "iotaR")        # row index a (1,1,N,1)
ini((N - 1 - np.arange(N)).reshape(1, 1, N, 1).astype(np.float16), F16, "riotaR")
ini(np.arange(N).reshape(1, 1, 1, N).astype(np.float16), F16, "iotaRr")       # r index (1,1,1,N)
ar = (np.arange(N).reshape(N, 1) + np.arange(N).reshape(1, N)).reshape(1, 1, N, N).astype(np.float16)
ini(ar, F16, "arsum")                                                         # (1,1,a,r): a+r
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.uint8), U8, "pal_u8")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")
ini([2], I64, "ax2i"); ini([3], I64, "ax3i")

# ---- crop colour-2 and colour-5 planes to (1,1,N,N) ----
n("Einsum", ["input", "w2", "E", "E"], "twosF", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("Einsum", ["input", "w5", "E", "E"], "fivesF", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("Cast", ["twosF"], "twos", [1, 1, N, N], F16, to=F16)
n("Cast", ["fivesF"], "fives", [1, 1, N, N], F16, to=F16)

# ---- orientation: horiz iff max per-row count of 2s >= max per-col count ----
n("ReduceSum", ["twos", "ax3i"], "rowc", [1, 1, N], F16, keepdims=0)
n("ReduceSum", ["twos", "ax2i"], "colc", [1, 1, N], F16, keepdims=0)
n("ReduceMax", ["rowc"], "maxrow", [1, 1], F16, axes=[2], keepdims=0)
n("ReduceMax", ["colc"], "maxcol", [1, 1], F16, axes=[2], keepdims=0)
n("GreaterOrEqual", ["maxrow", "maxcol"], "horiz", [1, 1], BOOL)   # broadcasts over (N,N) in Where

# ---- unify: for vertical, transpose so bars are always "rows" ----
n("Transpose", ["twos"], "twosT", [1, 1, N, N], F16, perm=[0, 1, 3, 2])
n("Transpose", ["fives"], "fivesT", [1, 1, N, N], F16, perm=[0, 1, 3, 2])
n("Where", ["horiz", "twos", "twosT"], "twosU", [1, 1, N, N], F16)
n("Where", ["horiz", "fives", "fivesT"], "fivesU", [1, 1, N, N], F16)

# ---- bars r_top/r_bot in unified frame ----
n("ReduceMax", ["twosU"], "rowhasU", [1, 1, N, 1], F16, axes=[3], keepdims=1)
n("Greater", ["rowhasU", "half16"], "rhb", [1, 1, N, 1], BOOL); n("Cast", ["rhb"], "rhf", [1, 1, N, 1], F16, to=F16)
n("Mul", ["iotaR", "rhf"], "rtimes", [1, 1, N, 1], F16); n("ReduceMax", ["rtimes"], "rbot", [1, 1, 1, 1], F16, axes=[2], keepdims=1)
n("Mul", ["riotaR", "rhf"], "rrev", [1, 1, N, 1], F16); n("ReduceMax", ["rrev"], "rtoprev", [1, 1, 1, 1], F16, axes=[2], keepdims=1)
n("Sub", ["Nm1", "rtoprev"], "rtop", [1, 1, 1, 1], F16)
n("Add", ["rtop", "rbot"], "rsum", [1, 1, 1, 1], F16)
n("Mul", ["rtop", "two16"], "twoRtop", [1, 1, 1, 1], F16)
n("Mul", ["rbot", "two16"], "twoRbot", [1, 1, 1, 1], F16)

# ---- per-r threshold thr[r] = 2rtop (r nearer top) else 2rbot ; REF[a,r] = (a+r == thr[r]) ----
n("Mul", ["iotaRr", "two16"], "twor", [1, 1, 1, N], F16)                    # 2r over r
n("LessOrEqual", ["twor", "rsum"], "nearTopb", [1, 1, 1, N], BOOL); n("Cast", ["nearTopb"], "nearTop", [1, 1, 1, N], F16, to=F16)
n("Sub", ["one16", "nearTop"], "nearBot", [1, 1, 1, N], F16)
n("Mul", ["nearTop", "twoRtop"], "thrA", [1, 1, 1, N], F16); n("Mul", ["nearBot", "twoRbot"], "thrB", [1, 1, 1, N], F16)
n("Add", ["thrA", "thrB"], "thr", [1, 1, 1, N], F16)                        # (1,1,1,r) broadcast over a
n("Equal", ["arsum", "thr"], "REFb", [1, 1, N, N], BOOL); n("Cast", ["REFb"], "REF", [1, 1, N, N], F16, to=F16)

# ---- reflect: reflU[n,c,a,q] = sum_r REF[a,r]*fivesU[n,c,r,q] ----
n("Einsum", ["REF", "fivesU"], "reflU", [1, 1, N, N], F16, equation="xyar,ncrq->ncaq")
n("Greater", ["reflU", "half16"], "reflUb", [1, 1, N, N], BOOL); n("Cast", ["reflUb"], "reflUf", [1, 1, N, N], F16, to=F16)

# ---- de-unify: transpose back for vertical, compose with the box ----
n("Transpose", ["reflUf"], "reflT", [1, 1, N, N], F16, perm=[0, 1, 3, 2])
n("Where", ["horiz", "reflUf", "reflT"], "out5", [1, 1, N, N], F16)
n("Mul", ["two16", "twos"], "boxv", [1, 1, N, N], F16)
n("Mul", ["five16", "out5"], "fiv", [1, 1, N, N], F16)
n("Add", ["boxv", "fiv"], "Vcolor", [1, 1, N, N], F16)
n("Add", ["Vcolor", "one16"], "Vfin", [1, 1, N, N], F16)        # all 15x15 in-grid -> +1, no IG mask
n("Cast", ["Vfin"], "Vu8", [1, 1, N, N], U8, to=U8)
n("Pad", ["Vu8", "pad30"], "padded", [1, 1, 30, 30], U8, mode="constant")
n("Equal", ["padded", "pal_u8"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t390", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task390_reflect.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task390.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
print(f"cost={res['cost']} params={res['params']} memory={res['memory']} points={res['points']} ready={res['ready']}")
