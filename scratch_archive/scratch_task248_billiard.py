"""task248: a single colour-1 seed at the bottom-left shoots a diagonal ray UP-RIGHT
that bounces off the left/right walls (billiard reflection); the path cells become 1.
Exactly one 1 per row. Column per row = triangle wave: c[r] = (W-1) - |((sc+sr-r) mod
2(W-1)) - (W-1)|. H=10, W in 2..10. See notes/task248.md."""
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

ini(np.ones(10), F32, "wones")                          # presence weights
ini(np.eye(10)[1], F32, "w1")                           # channel-1 selector
ini(np.eye(30)[:N], F32, "Esel")                        # crop selector (N,30)
ini(np.arange(0, 10).reshape(1, 10, 1, 1), F16, "pal")
ini(np.float32(0.5), F32, "half32"); ini(np.float16(-1.0), F16, "neg1")
ini(np.float16(1.0), F16, "one16"); ini(np.float16(0.0), F16, "zero16")
ini(np.arange(N).reshape(N, 1).astype(np.int64), I64, "iotaRc")   # (N,1) row idx
ini(np.arange(N).reshape(1, N).astype(np.int64), I64, "iotaCr")   # (1,N) col idx
ini(np.int64(1), I64, "i1"); ini(np.int64(2), I64, "i2")
ini([N, N], I64, "shNN"); ini([1, 1, N, N], I64, "sh11NN")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

# presence plane (in-grid incl value-0) and seed plane (channel-1 only)
n("Einsum", ["input", "wones", "Esel", "Esel"], "Ge", [1, N, N], F32, equation="nkij,k,pi,qj->npq")
n("Reshape", ["Ge", "shNN"], "G", [N, N], F32)
n("Greater", ["G", "half32"], "ingrid", [N, N], BOOL)
n("Einsum", ["input", "w1", "Esel", "Esel"], "Se", [1, N, N], F32, equation="nkij,k,pi,qj->npq")
n("Reshape", ["Se", "shNN"], "S", [N, N], F32)

# W = number of in-grid columns
n("ReduceMax", ["G"], "colany", [1, N], F32, axes=[0], keepdims=1)
n("Greater", ["colany", "half32"], "colanyb", [1, N], BOOL)
n("Cast", ["colanyb"], "colanyf", [1, N], F32, to=F32)
n("ReduceSum", ["colanyf", "axc"], "Wf", [1, 1], F32, keepdims=1)
n("Cast", ["Wf"], "W64", [1, 1], I64, to=I64)

# seed position sr, sc via ArgMax of the seed plane projections
n("ReduceMax", ["S"], "scol", [1, N], F32, axes=[0], keepdims=1)   # 1 at sc
n("ReduceMax", ["S"], "srow", [N, 1], F32, axes=[1], keepdims=1)   # 1 at sr
n("ArgMax", ["scol"], "sc", [1, 1], I64, axis=1, keepdims=1)
n("ArgMax", ["srow"], "sr", [1, 1], I64, axis=0, keepdims=1)

# per-row triangle-wave column: phase = (sc+sr) - r ; ph = phase mod 2(W-1) ;
# c = (W-1) - |ph - (W-1)|
n("Add", ["sc", "sr"], "scsr", [1, 1], I64)
n("Sub", ["scsr", "iotaRc"], "phase", [N, 1], I64)        # (N,1)
n("Sub", ["W64", "i1"], "Wm1", [1, 1], I64)
n("Mul", ["Wm1", "i2"], "period", [1, 1], I64)
n("Mod", ["phase", "period"], "ph", [N, 1], I64)
n("Sub", ["ph", "Wm1"], "phd", [N, 1], I64)
n("Abs", ["phd"], "aphd", [N, 1], I64)
n("Sub", ["Wm1", "aphd"], "ccol", [N, 1], I64)            # column per row (N,1)

# place a 1 at (r, ccol[r]); compose one-hot via value plane + sentinel
n("Equal", ["iotaCr", "ccol"], "rayb", [N, N], BOOL)      # (1,N)==(N,1) -> (N,N)
n("Where", ["rayb", "one16", "zero16"], "rayv", [N, N], F16)
n("Where", ["ingrid", "rayv", "neg1"], "outv", [N, N], F16)
n("Reshape", ["outv", "sh11NN"], "outv4", [1, 1, N, N], F16)
n("Equal", ["outv4", "pal"], "oh", [1, 10, N, N], BOOL)
n("Pad", ["oh", "pad30"], "output", [1, 10, 30, 30], BOOL)

ini([1], I64, "axc")

g = H.make_graph(nodes, "t248", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task248_billiard.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task248.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
