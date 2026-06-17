"""task078: colour-2 cells rise up their column and stack contiguously just BELOW
the lowest colour-1 cell in that column (anti-gravity into the 1-shape's underside).
1-shape unchanged; 2-count per column preserved. 10x10, palette {0,1,2}.
See notes/task078.md."""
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

ini(np.arange(0, 10), F32, "wv")
ini(np.eye(30)[:N], F32, "Esel")
ini(np.arange(0, 10).reshape(1, 10, 1, 1), F16, "pal")
for nm, v in [("c0", 0.), ("c1", 1.), ("c2", 2.), ("cneg1", -1.), ("half", .5)]:
    ini(np.float16(v), F16, nm)
ini(np.arange(N).reshape(N, 1), F16, "iotaR")
ini([N, N], I64, "shNN"); ini([1, 1, N, N], I64, "sh11NN")
ini([0], I64, "ax0"); ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

n("Einsum", ["input", "wv", "Esel", "Esel"], "Ve", [1, N, N], F32, equation="nkij,k,pi,qj->npq")
n("Cast", ["Ve"], "Vef", [1, N, N], F16, to=F16)
n("Reshape", ["Vef", "shNN"], "V", [N, N], F16)

n("Equal", ["V", "c1"], "ones", [N, N], BOOL); n("Cast", ["ones"], "onesf", [N, N], F16, to=F16)
n("Equal", ["V", "c2"], "twos", [N, N], BOOL); n("Cast", ["twos"], "twosf", [N, N], F16, to=F16)

# lowest-1 row per column (-1 if none)
n("Mul", ["iotaR", "onesf"], "rowterm", [N, N], F16)
n("ReduceMax", ["rowterm"], "maxr", [1, N], F16, axes=[0], keepdims=1)
n("ReduceMax", ["onesf"], "colhas1", [1, N], F16, axes=[0], keepdims=1)
n("Greater", ["colhas1", "half"], "colhas1b", [1, N], BOOL)
n("Where", ["colhas1b", "maxr", "cneg1"], "low1", [1, N], F16)
# count of 2s per column
n("ReduceSum", ["twosf", "ax0"], "n2", [1, N], F16, keepdims=1)

# new-2 mask: 1 <= (r - low1) <= n2
n("Sub", ["iotaR", "low1"], "rank", [N, N], F16)
n("GreaterOrEqual", ["rank", "c1"], "ge1", [N, N], BOOL)
n("LessOrEqual", ["rank", "n2"], "len2", [N, N], BOOL)
n("And", ["ge1", "len2"], "new2", [N, N], BOOL)

# compose: 1 where ones, else 2 where new2, else 0
n("Where", ["new2", "c2", "c0"], "two_or_0", [N, N], F16)
n("Where", ["ones", "c1", "two_or_0"], "outV", [N, N], F16)
n("Reshape", ["outV", "sh11NN"], "outV4", [1, 1, N, N], F16)
n("Equal", ["outV4", "pal"], "oh", [1, 10, N, N], BOOL)
n("Pad", ["oh", "pad30"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t078", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task078_stack.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task078.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
print(f"cost={res['cost']} points={res['points']:.3f} ready={res['ready']}")
