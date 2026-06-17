"""task379: dot->line cross-rays with 3x3 boxes. matmul-reach, orientation-agnostic.
Where-based compositing + bool masks; cropped NxN value plane padded back to 30.
Usage: python3 scratch_task379_crossrays.py [N]   (default N=30). See notes/task379.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64}

def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name

def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output":
        vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs

# constants
ini(np.arange(1, 11).reshape(1, 10, 1, 1), F32, "wconv")
ini(np.arange(1, 11).reshape(1, 10, 1, 1), F16, "pal")
for nm, v in [("c9", 9.), ("c3", 3.), ("one", 1.), ("half", .5), ("c0", 0.)]:
    ini(np.float16(v), F16, nm)
rr = np.arange(N)
ini((rr[:, None] >= rr[None, :]), F16, "triL")
ini((rr[:, None] <= rr[None, :]), F16, "triU")
ini(np.ones((1, 1, 3, 3)), F16, "ones33")
ini(np.zeros((1, 1), np.bool_), BOOL, "zb11")
ini(np.zeros((1, N), np.bool_), BOOL, "zbrow")
ini([1], I64, "ax1"); ini([0], I64, "cax"); ini(np.array(0), I64, "cax0")
for nm, v in [("i0", 0), ("i1", 1), ("iN1", N - 1), ("iN", N)]:
    ini([v], I64, nm)
ini([N, N], I64, "shNN"); ini([1, N], I64, "sh1N"); ini([1, 1, N, N], I64, "sh11NN")
ini([0, 0], I64, "cs0"); ini([N, N], I64, "csNN"); ini([2, 3], I64, "cax23")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

# value plane (Conv on free full input, then crop the 1-channel result to NxN)
n("Conv", ["input", "wconv"], "V4", [1, 1, 30, 30], F32)
src = "V4"
if N < 30:
    n("Slice", ["V4", "cs0", "csNN", "cax23"], "VN", [1, 1, N, N], F32); src = "VN"
n("Cast", [src], "VNf", [1, 1, N, N], F16, to=F16)
n("Reshape", ["VNf", "shNN"], "V", [N, N], F16)

# original mask + orientation flag
n("Greater", ["V", "half"], "M", [N, N], BOOL)
n("Cast", ["M"], "Mf", [N, N], F16, to=F16)
n("Equal", ["V", "c9"], "is9", [N, N], BOOL)
n("Cast", ["is9"], "is9f", [N, N], F16, to=F16)
n("ReduceSum", ["is9f", "ax1"], "rc9", [N, 1], F16, keepdims=1)
n("ReduceSum", ["Mf", "ax1"], "wr", [N, 1], F16, keepdims=1)
n("Equal", ["rc9", "wr"], "eqr", [N, 1], BOOL)
n("Greater", ["wr", "half"], "wpos", [N, 1], BOOL)
n("And", ["eqr", "wpos"], "rowline", [N, 1], BOOL)
n("Cast", ["rowline"], "rowlinef", [N, 1], F16, to=F16)
n("ReduceMax", ["rowlinef"], "hlf", [1, 1], F16, axes=[0, 1], keepdims=1)
n("Greater", ["hlf", "half"], "hlb", [1, 1], BOOL)
n("Transpose", ["V"], "Vt", [N, N], F16, perm=[1, 0])
n("Where", ["hlb", "V", "Vt"], "Vw", [N, N], F16)

# ---- horizontal solver on Vw ----
n("Greater", ["Vw", "half"], "Mw", [N, N], BOOL)
n("Cast", ["Mw"], "Mwf", [N, N], F16, to=F16)
n("Equal", ["Vw", "c9"], "is9w", [N, N], BOOL)
n("Cast", ["is9w"], "is9wf", [N, N], F16, to=F16)
n("Equal", ["Vw", "c3"], "is3w", [N, N], BOOL)
n("Cast", ["is3w"], "dot", [N, N], F16, to=F16)
n("ReduceSum", ["is9wf", "ax1"], "cnt9", [N, 1], F16, keepdims=1)
n("ReduceSum", ["Mwf", "ax1"], "ww", [N, 1], F16, keepdims=1)
n("Equal", ["cnt9", "ww"], "eqw", [N, 1], BOOL)
n("Greater", ["ww", "half"], "wwp", [N, 1], BOOL)
n("And", ["eqw", "wwp"], "line2", [N, 1], BOOL)
n("Cast", ["line2"], "linef", [N, 1], F16, to=F16)
n("CumSum", ["linef", "cax0"], "cumL", [N, 1], F16)
n("Reshape", ["cumL", "sh1N"], "cumLr", [1, N], F16)
n("Equal", ["cumL", "cumLr"], "sameseg", [N, N], BOOL)
n("Where", ["sameseg", "triL", "c0"], "T", [N, N], F16)
n("Where", ["sameseg", "triU", "c0"], "Tu", [N, N], F16)
n("Einsum", ["T", "dot"], "DApre", [N, N], F16, equation="rd,dc->rc")
n("Greater", ["DApre", "half"], "DAb", [N, N], BOOL)
n("Einsum", ["Tu", "dot"], "DBpre", [N, N], F16, equation="rd,dc->rc")
n("Greater", ["DBpre", "half"], "DBb", [N, N], BOOL)
n("ReduceMax", ["cumL"], "tot", [1, 1], F16, axes=[0], keepdims=1)
n("Sub", ["tot", "cumL"], "belowc", [N, 1], F16)
n("Greater", ["belowc", "half"], "below_b", [N, 1], BOOL)
n("Sub", ["cumL", "linef"], "abovec", [N, 1], F16)
n("Greater", ["abovec", "half"], "above_b", [N, 1], BOOL)
n("Slice", ["line2", "i1", "iN", "cax"], "lf_lo", [N - 1, 1], BOOL)
n("Concat", ["lf_lo", "zb11"], "lsu", [N, 1], BOOL, axis=0)
n("Not", ["lsu"], "nlsu", [N, 1], BOOL)
n("Slice", ["line2", "i0", "iN1", "cax"], "lf_hi", [N - 1, 1], BOOL)
n("Concat", ["zb11", "lf_hi"], "lsd", [N, 1], BOOL, axis=0)
n("Not", ["lsd"], "nlsd", [N, 1], BOOL)
n("And", ["DAb", "below_b"], "df1", [N, N], BOOL)
n("And", ["df1", "nlsu"], "downf", [N, N], BOOL)
n("And", ["DBb", "above_b"], "uf1", [N, N], BOOL)
n("And", ["uf1", "nlsd"], "upf", [N, N], BOOL)
n("Or", ["downf", "upf"], "rsum", [N, N], BOOL)
n("And", ["rsum", "Mw"], "rayb", [N, N], BOOL)
n("Slice", ["DAb", "i0", "iN1", "cax"], "DA_lo", [N - 1, N], BOOL)
n("Concat", ["zbrow", "DA_lo"], "DA_dn", [N, N], BOOL, axis=0)
n("Slice", ["DBb", "i1", "iN", "cax"], "DB_hi", [N - 1, N], BOOL)
n("Concat", ["DB_hi", "zbrow"], "DB_up", [N, N], BOOL, axis=0)
n("Or", ["DA_dn", "DB_up"], "bcor", [N, N], BOOL)
n("And", ["line2", "bcor"], "bc_b", [N, N], BOOL)
n("Cast", ["bc_b"], "bcf", [N, N], F16, to=F16)
n("Reshape", ["bcf", "sh11NN"], "bc4", [1, 1, N, N], F16)
n("Conv", ["bc4", "ones33"], "ringc", [1, 1, N, N], F16, pads=[1, 1, 1, 1])
n("Greater", ["ringc", "half"], "ringb4", [1, 1, N, N], BOOL)
n("Reshape", ["ringb4", "shNN"], "ringb", [N, N], BOOL)
n("Where", ["ringb", "c9", "Vw"], "oV1", [N, N], F16)
n("Where", ["rayb", "c3", "oV1"], "oV2", [N, N], F16)
n("Where", ["bc_b", "c3", "oV2"], "oVw", [N, N], F16)

# ---- un-transpose + mask + pad-back + re-one-hot ----
n("Transpose", ["oVw"], "oVt", [N, N], F16, perm=[1, 0])
n("Where", ["hlb", "oVw", "oVt"], "oVf", [N, N], F16)
n("Where", ["M", "oVf", "c0"], "oVm", [N, N], F16)
n("Reshape", ["oVm", "sh11NN"], "oV4", [1, 1, N, N], F16)
fin = "oV4"
if N < 30:
    n("Pad", ["oV4", "pad30"], "oVp", [1, 1, 30, 30], F16); fin = "oVp"
n("Equal", [fin, "pal"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t379", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True)
path = f"/tmp/ng/task379_n{N}.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task379.json"))
ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
print(f"N={N}  ORT exact: {ok}/{len(ex)}  fails {bad}")
res = scorer.evaluate(m, d, run_examples=True)
print(f"N={N}  cost={res['cost']} points={res['points']:.3f} ready={res['ready']}")
