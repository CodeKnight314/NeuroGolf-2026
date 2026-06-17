"""task128: each colored block (solid rect, one per column-range) moves UP by its own height.
Per-column: a column's contiguous segment [top, top+h-1] -> [top-h, top-1], same color. All grids
are 15x15 fixed. Build at N=15. See notes/task128.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
N = 15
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
ini([2], I64, "ax2")
ini(np.arange(N).reshape(1, 1, N, 1).astype(np.float32), F32, "iotaR")
ini(np.float32(0.5), F32, "half")
ini(np.arange(0, 10).reshape(1, 10, 1, 1).astype(np.float16), F16, "pal")
ini(np.float16(0.0), F16, "zero16")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

# value plane (1,1,N,N): color value, 0=bg/out-of-grid
n("Einsum", ["input", "wval", "E", "E"], "V", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("Greater", ["V", "half"], "colored", [1, 1, N, N], BOOL)
n("Cast", ["colored"], "coloredf", [1, 1, N, N], F32, to=F32)

# per-column: top row (first colored), height (count), color value
n("ArgMax", ["coloredf"], "top_i", [1, 1, 1, N], I64, axis=2, keepdims=1)
n("Cast", ["top_i"], "top", [1, 1, 1, N], F32, to=F32)
n("ReduceSum", ["coloredf", "ax2"], "hc", [1, 1, 1, N], F32, keepdims=1)
n("ReduceMax", ["V"], "vc", [1, 1, 1, N], F32, axes=[2], keepdims=1)
n("Cast", ["vc"], "vcf", [1, 1, 1, N], F16, to=F16)
n("Sub", ["top", "hc"], "lower", [1, 1, 1, N], F32)

# output rows in [top-h, top-1] get the column's color; columns with no color stay empty
n("GreaterOrEqual", ["iotaR", "lower"], "ge", [1, 1, N, N], BOOL)
n("Less", ["iotaR", "top"], "lt", [1, 1, N, N], BOOL)
n("And", ["ge", "lt"], "mask", [1, 1, N, N], BOOL)
n("Where", ["mask", "vcf", "zero16"], "outval", [1, 1, N, N], F16)
n("Equal", ["outval", "pal"], "oh", [1, 10, N, N], BOOL)
n("Pad", ["oh", "pad30"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t128", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task128_liftup.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task128.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
