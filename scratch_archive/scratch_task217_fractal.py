"""task217: input has one 3x3 pattern P (its nonzero bbox top-left anchors a 3x3 motif),
placed anywhere in a 9x9 grid. Output (9x9) = fractal: block (i,j) = P iff P[i,j]!=0, else
empty. i.e. OUT[3i+a,3j+b] = (P[i,j]!=0) * P[a,b]  =  Kron(mask, P). Build at N=9.
See notes/task217.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
N = 9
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
ini(np.array([0] + [1] * 9, np.float32).reshape(1, 10), F32, "w_fg")   # fg presence (excl bg)
ini(np.float32(0.5), F32, "half")
ini(np.float16(0.5), F16, "half16")
ini(np.arange(0, 10).reshape(1, 10, 1, 1).astype(np.float16), F16, "pal")
ini([3, 3], I64, "three"); ini([2, 3], I64, "axes23")
ini([1], I64, "one1"); ini([3, 3], I64, "sh33"); ini([1, 1, N, N], I64, "sh11NN")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

# value plane (1,1,N,N)
n("Einsum", ["input", "wval", "E", "E"], "V", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")

# bbox top-left (r0,c0) of nonzeros via single-axis occupancy
n("Einsum", ["input", "w_fg", "E"], "rowfg", [1, 1, N], F32, equation="nkij,ck,pi->ncp")
n("Einsum", ["input", "w_fg", "E"], "colfg", [1, 1, N], F32, equation="nkij,ck,qj->ncq")
n("Greater", ["rowfg", "half"], "rb", [1, 1, N], BOOL)
n("Greater", ["colfg", "half"], "cb", [1, 1, N], BOOL)
n("Cast", ["rb"], "rbf", [1, 1, N], F32, to=F32)
n("Cast", ["cb"], "cbf", [1, 1, N], F32, to=F32)
n("ArgMax", ["rbf"], "r0", [1, 1, 1], I64, axis=2, keepdims=1)
n("ArgMax", ["cbf"], "c0", [1, 1, 1], I64, axis=2, keepdims=1)
n("Reshape", ["r0", "one1"], "r0a", [1], I64)
n("Reshape", ["c0", "one1"], "c0a", [1], I64)
n("Concat", ["r0a", "c0a"], "starts", [2], I64, axis=0)
n("Add", ["starts", "three"], "ends", [2], I64)

# extract 3x3 pattern P = V[r0:r0+3, c0:c0+3]
n("Slice", ["V", "starts", "ends", "axes23"], "P4", [1, 1, 3, 3], F32)
n("Reshape", ["P4", "sh33"], "P", [3, 3], F32)
n("Cast", ["P"], "Pf", [3, 3], F16, to=F16)
n("Greater", ["Pf", "half16"], "maskb", [3, 3], BOOL)
n("Cast", ["maskb"], "maskf", [3, 3], F16, to=F16)

# fractal Kron: OUT[3i+a,3j+b] = mask[i,j]*P[a,b]
n("Einsum", ["maskf", "Pf"], "kron", [3, 3, 3, 3], F16, equation="ij,ab->iajb")
n("Reshape", ["kron", "sh11NN"], "outv", [1, 1, N, N], F16)
n("Equal", ["outv", "pal"], "oh", [1, 10, N, N], BOOL)
n("Pad", ["oh", "pad30"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t217", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task217_fractal.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task217.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
