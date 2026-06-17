"""task260: a diagonal of color C (offset d0 = c-r) with adjacent triangle(s) of 5s. Output removes
the 5s, keeps the C diagonal, and adds an "echo" diagonal of C two steps beyond the furthest 5 on
each side that has 5s: if max5 = max(c-r over 5-cells) > d0 -> echo at max5+2; if min5 < d0 ->
echo at min5-2. Off-grid echoes vanish. Verified 266/266 numpy. All grids fixed 10x10 -> N=10
(banked net wasted the 30x30 frame, cost 12273).

Construction: V-plane crop; C = sum_k k*present[k] (present from ReduceMax over channels, k!=0,5
weighted); Cmask=Equal(V,C), Five=Equal(V,5). Offsets via the constant diff[i,j]=j-i matrix:
d0=ReduceMax(Where(Cmask,diff,-99)), max5=ReduceMax(Where(Five,diff,-99)), min5=ReduceMin(Where(
Five,diff,99)). Gated echoes via Where(Greater/Less, off+/-2, sentinel-out-of-range). Output diag
mask = Or of three Equal(diff, offset); value+1 collapse (Vp1 = 1 + C*mask), Pad to 30, Equal
palette. See notes/task260.md."""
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
ini(np.arange(0, 10).reshape(1, 10).astype(np.float32), F32, "wval")            # V-plane value weights
wC = np.arange(10).astype(np.float32); wC[0] = 0; wC[5] = 0                       # zero out 0 and 5
ini(wC.reshape(1, 10, 1, 1), F32, "wC4")
ini([1], I64, "ax1")
ini((np.arange(N)[None, :] - np.arange(N)[:, None]).astype(np.float16), F16, "diff")  # diff[r,c]=c-r
ini(np.float32(5.0), F32, "five32")
ini(np.float16(-99.0), F16, "neg99"); ini(np.float16(99.0), F16, "pos99")
ini(np.float16(2.0), F16, "two16"); ini(np.float16(1.0), F16, "one16"); ini(np.float16(0.0), F16, "zero16")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float16), F16, "palp1")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

# identify C = the unique non-{0,5} color
n("ReduceMax", ["input"], "cmax", [1, 10, 1, 1], F32, axes=[2, 3], keepdims=1)
n("Mul", ["cmax", "wC4"], "cwm", [1, 10, 1, 1], F32)
n("ReduceSum", ["cwm", "ax1"], "Cval", [1, 1, 1, 1], F32, keepdims=1)
n("Cast", ["Cval"], "Cval16", [1, 1, 1, 1], F16, to=F16)

# value plane crop (1,1,N,N); masks for C-diagonal and 5-cells
n("Einsum", ["input", "wval", "E", "E"], "V", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("Equal", ["V", "Cval"], "Cmask", [1, 1, N, N], BOOL)
n("Equal", ["V", "five32"], "Five", [1, 1, N, N], BOOL)

# diagonal offsets via masked reduce over the diff matrix
n("Where", ["Cmask", "diff", "neg99"], "dC", [1, 1, N, N], F16)
n("ReduceMax", ["dC"], "d0", [1, 1, 1, 1], F16, axes=[2, 3], keepdims=1)
n("Where", ["Five", "diff", "neg99"], "dplus", [1, 1, N, N], F16)
n("ReduceMax", ["dplus"], "max5", [1, 1, 1, 1], F16, axes=[2, 3], keepdims=1)
n("Where", ["Five", "diff", "pos99"], "dminus", [1, 1, N, N], F16)
n("ReduceMin", ["dminus"], "min5", [1, 1, 1, 1], F16, axes=[2, 3], keepdims=1)

# gated echoes: plus echo at max5+2 iff max5>d0 ; minus echo at min5-2 iff min5<d0
n("Greater", ["max5", "d0"], "gateP", [1, 1, 1, 1], BOOL)
n("Add", ["max5", "two16"], "ep", [1, 1, 1, 1], F16)
n("Where", ["gateP", "ep", "pos99"], "echoP", [1, 1, 1, 1], F16)
n("Less", ["min5", "d0"], "gateM", [1, 1, 1, 1], BOOL)
n("Sub", ["min5", "two16"], "em", [1, 1, 1, 1], F16)
n("Where", ["gateM", "em", "neg99"], "echoM", [1, 1, 1, 1], F16)

# output diagonal mask = union of the three diagonals (off-grid sentinels never match diff in [-9,9])
n("Equal", ["diff", "d0"], "m1", [1, 1, N, N], BOOL)
n("Equal", ["diff", "echoP"], "m2", [1, 1, N, N], BOOL)
n("Equal", ["diff", "echoM"], "m3", [1, 1, N, N], BOOL)
n("Or", ["m1", "m2"], "or1", [1, 1, N, N], BOOL)
n("Or", ["or1", "m3"], "mask", [1, 1, N, N], BOOL)

# value+1 collapse: Vp1 = 1 + C*mask ; Pad to 30 ; Equal palette
n("Where", ["mask", "Cval16", "zero16"], "mc", [1, 1, N, N], F16)
n("Add", ["mc", "one16"], "Vp1", [1, 1, N, N], F16)
n("Pad", ["Vp1", "pad30"], "padded", [1, 1, 30, 30], F16)
n("Equal", ["padded", "palp1"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t260", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task260_diagecho.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task260.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
