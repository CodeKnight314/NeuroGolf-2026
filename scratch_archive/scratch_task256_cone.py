"""task256: a horizontal 2-seed of width W at row R, left-anchored (col0). Output draws a
right-triangle cone bounded by the antidiagonal r+c < R+W: rows above R -> color 3, the
seed row -> 2, rows below -> 1; outside the cone / out-of-grid -> background. Closed form
out[r,c] = (2 + [r<R] - [r>R]) if r+c < R+W else 0. Max size 13x13. See notes/task256.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
N = 13
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs

ini(np.eye(10)[2], F32, "w2")              # channel-2 selector (the seed cells)
ini(np.ones(10), F32, "wones")             # presence (in-grid) selector
ini(np.eye(30)[:N], F32, "E")              # crop selector (N,30)
ini(np.arange(0, 10).reshape(1, 10, 1, 1), F16, "pal")
ini(np.float32(0.5), F32, "half32")
ini(np.float16(2.0), F16, "two16"); ini(np.float16(-1.0), F16, "neg1")
ini(np.arange(N).reshape(N, 1).astype(np.float16), F16, "iotaR")   # (N,1)
ini(np.arange(N).reshape(1, N).astype(np.float16), F16, "iotaC")   # (1,N)
ini([N, N], I64, "shNN"); ini([1, 1, N, N], I64, "sh11NN")
ini([0, 1], I64, "ax01")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

# seed plane (channel-2) and presence plane, cropped to NxN
n("Einsum", ["input", "w2", "E", "E"], "S2e", [1, N, N], F32, equation="nkij,k,pi,qj->npq")
n("Einsum", ["input", "wones", "E", "E"], "Ge", [1, N, N], F32, equation="nkij,k,pi,qj->npq")
n("Reshape", ["S2e", "shNN"], "S2", [N, N], F32)
n("Reshape", ["Ge", "shNN"], "G", [N, N], F32)
n("Greater", ["G", "half32"], "ingrid", [N, N], BOOL)

# R = seed row (ArgMax of row-projection); W = count of 2s
n("ReduceMax", ["S2"], "rowproj", [N, 1], F32, axes=[1], keepdims=1)
n("ArgMax", ["rowproj"], "R64", [1, 1], I64, axis=0, keepdims=1)
n("Cast", ["R64"], "Rf", [1, 1], F16, to=F16)
n("ReduceSum", ["S2", "ax01"], "Wf32", [1, 1], F32, keepdims=1)
n("Cast", ["Wf32"], "Wf", [1, 1], F16, to=F16)
n("Add", ["Rf", "Wf"], "k", [1, 1], F16)               # antidiagonal threshold

# cone mask: r + c < k
n("Add", ["iotaR", "iotaC"], "rsum", [N, N], F16)
n("Less", ["rsum", "k"], "mask", [N, N], BOOL)
n("Cast", ["mask"], "maskf", [N, N], F16, to=F16)

# per-row colour value = 2 + [r<R] - [r>R]  -> 3 above, 2 at, 1 below
n("Less", ["iotaR", "Rf"], "lt", [N, 1], BOOL)
n("Greater", ["iotaR", "Rf"], "gt", [N, 1], BOOL)
n("Cast", ["lt"], "ltf", [N, 1], F16, to=F16)
n("Cast", ["gt"], "gtf", [N, 1], F16, to=F16)
n("Sub", ["ltf", "gtf"], "dlt", [N, 1], F16)
n("Add", ["dlt", "two16"], "cv", [N, 1], F16)

# out value = mask * colour ; out-of-grid -> -1 sentinel ; re-one-hot ; pad
n("Mul", ["maskf", "cv"], "outv", [N, N], F16)
n("Where", ["ingrid", "outv", "neg1"], "masked", [N, N], F16)
n("Reshape", ["masked", "sh11NN"], "masked4", [1, 1, N, N], F16)
n("Equal", ["masked4", "pal"], "oh", [1, 10, N, N], BOOL)
n("Pad", ["oh", "pad30"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t256", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task256_cone.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task256.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
