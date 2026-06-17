"""task232: each colour dot emits a rightward ray on its row, alternating
[dot-colour, 5, dot-colour, 5, ...] from the dot to the right grid edge.
Crop N=16 (covers the 14-cap). See notes/task232.md."""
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

ini(np.arange(1, 11).reshape(1, 10, 1, 1), F32, "wconv")
ini(np.arange(1, 11).reshape(1, 10, 1, 1), F16, "pal")
for nm, v in [("c0", 0.), ("c1", 1.), ("c6", 6.), ("half", .5), ("oh", 1.5)]:
    ini(np.float16(v), F16, nm)
ini(np.arange(N).reshape(1, N), F16, "iotaR")          # (1,N) f16
ini(np.arange(N).reshape(1, N), I64, "iotaRi")         # (1,N) int64
ini(np.array(2), I64, "two")                           # scalar int64
ini([0, 0], I64, "cs0"); ini([N, N], I64, "csN"); ini([2, 3], I64, "cax23")
ini([N, N], I64, "shNN"); ini([1, 1, N, N], I64, "sh4")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

n("Conv", ["input", "wconv"], "V4", [1, 1, 30, 30], F32)
n("Slice", ["V4", "cs0", "csN", "cax23"], "VN", [1, 1, N, N], F32)
n("Cast", ["VN"], "VNf", [1, 1, N, N], F16, to=F16)
n("Reshape", ["VNf", "shNN"], "V", [N, N], F16)

n("Greater", ["V", "half"], "ingrid", [N, N], BOOL)
n("Cast", ["ingrid"], "ingf", [N, N], F16, to=F16)
n("Greater", ["V", "oh"], "dot", [N, N], BOOL)          # in-grid non-bg
n("Cast", ["dot"], "dotf", [N, N], F16, to=F16)
n("ReduceMax", ["dotf"], "rowhas", [N, 1], F16, axes=[1], keepdims=1)
n("Greater", ["rowhas", "half"], "rowhasb", [N, 1], BOOL)
n("ArgMax", ["dotf"], "dotcol", [N, 1], I64, axis=1, keepdims=1)
n("Cast", ["dotcol"], "dotcolf", [N, 1], F16, to=F16)
n("Mul", ["V", "dotf"], "vdot", [N, N], F16)
n("ReduceMax", ["vdot"], "dcolor", [N, 1], F16, axes=[1], keepdims=1)

# reach = (c >= dotcol) & rowhas & ingrid
n("GreaterOrEqual", ["iotaR", "dotcolf"], "ge", [N, N], BOOL)
n("And", ["ge", "rowhasb"], "r1", [N, N], BOOL)
n("And", ["r1", "ingrid"], "reach", [N, N], BOOL)
# parity: even iff (c mod 2)==(dotcol mod 2)
n("Mod", ["iotaRi", "two"], "colpar", [1, N], I64, fmod=0)
n("Mod", ["dotcol", "two"], "dotpar", [N, 1], I64, fmod=0)
n("Equal", ["colpar", "dotpar"], "even", [N, N], BOOL)
# value: reach ? (even? dotcolor : 5) : (in-grid? bg : 0)
n("Where", ["even", "dcolor", "c6"], "rayv", [N, N], F16)
n("Where", ["reach", "rayv", "ingf"], "outV", [N, N], F16)
n("Reshape", ["outV", "sh4"], "oV4", [1, 1, N, N], F16)
n("Pad", ["oV4", "pad30"], "oVp", [1, 1, 30, 30], F16)
n("Equal", ["oVp", "pal"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t232", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task232_altray.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task232.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
