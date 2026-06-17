"""task132: each colour appears as a few (1-2) cells; fill that colour's axis-aligned
bounding box. Bboxes are disjoint. Background = in-grid cells not covered by any box.
Separable: rowfill_k(r) = r in [rmin_k,rmax_k], colfill_k(c) = c in [cmin_k,cmax_k];
value(r,c) = sum_k k * rowfill_k(r) * colfill_k(c) via an Einsum over the channel axis k
(disjoint boxes => at most one term nonzero). Max size 15x15. See notes/task132.md."""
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

ini(np.array([0] + [1] * 9).reshape(1, 10, 1, 1), F32, "chmask")   # zero channel 0
ini(np.arange(0, 10).reshape(1, 10, 1, 1).astype(np.float16), F16, "kw")  # colour weight per channel
ini(np.arange(N).reshape(1, 1, N, 1).astype(np.float32), F32, "iotaR")
ini((N - 1 - np.arange(N)).reshape(1, 1, N, 1).astype(np.float32), F32, "revR")
ini(np.arange(N).reshape(1, 1, 1, N).astype(np.float32), F32, "iotaC")
ini((N - 1 - np.arange(N)).reshape(1, 1, 1, N).astype(np.float32), F32, "revC")
ini(np.float32(N - 1), F32, "Nm1"); ini(np.float32(0.5), F32, "half32")
ini(np.arange(0, 10).reshape(1, 10, 1, 1), F16, "pal"); ini(np.float16(-1.0), F16, "neg1")
ini([0], I64, "s0"); ini([N], I64, "eN"); ini([2], I64, "ax2"); ini([3], I64, "ax3")
ini([1], I64, "ax1")
ini([1, 10, N], I64, "shR3"); ini([1, 1, N, N], I64, "sh11NN")
ini([1, N, 1], I64, "shRany"); ini([1, 1, N], I64, "shCany")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

# per-row / per-col presence (max over the other spatial axis), cropped to N, ch0 zeroed
n("ReduceMax", ["input"], "rowpresR", [1, 10, 30, 1], F32, axes=[3], keepdims=1)
n("ReduceMax", ["input"], "colpresR", [1, 10, 1, 30], F32, axes=[2], keepdims=1)
n("Slice", ["rowpresR", "s0", "eN", "ax2"], "rowpres0", [1, 10, N, 1], F32)
n("Slice", ["colpresR", "s0", "eN", "ax3"], "colpres0", [1, 10, 1, N], F32)
n("Mul", ["rowpres0", "chmask"], "rowpres", [1, 10, N, 1], F32)
n("Mul", ["colpres0", "chmask"], "colpres", [1, 10, 1, N], F32)

# row range [rmin,rmax] per channel via max of iota / reversed-iota over present rows
n("Mul", ["iotaR", "rowpres"], "rmul", [1, 10, N, 1], F32)
n("ReduceMax", ["rmul"], "rmax", [1, 10, 1, 1], F32, axes=[2], keepdims=1)
n("Mul", ["revR", "rowpres"], "rrev", [1, 10, N, 1], F32)
n("ReduceMax", ["rrev"], "rmm", [1, 10, 1, 1], F32, axes=[2], keepdims=1)
n("Sub", ["Nm1", "rmm"], "rmin", [1, 10, 1, 1], F32)
n("GreaterOrEqual", ["iotaR", "rmin"], "rge", [1, 10, N, 1], BOOL)
n("LessOrEqual", ["iotaR", "rmax"], "rle", [1, 10, N, 1], BOOL)
n("And", ["rge", "rle"], "rowfill", [1, 10, N, 1], BOOL)
# col range
n("Mul", ["iotaC", "colpres"], "cmul", [1, 10, 1, N], F32)
n("ReduceMax", ["cmul"], "cmax", [1, 10, 1, 1], F32, axes=[3], keepdims=1)
n("Mul", ["revC", "colpres"], "crev", [1, 10, 1, N], F32)
n("ReduceMax", ["crev"], "cmm", [1, 10, 1, 1], F32, axes=[3], keepdims=1)
n("Sub", ["Nm1", "cmm"], "cmin", [1, 10, 1, 1], F32)
n("GreaterOrEqual", ["iotaC", "cmin"], "cge", [1, 10, 1, N], BOOL)
n("LessOrEqual", ["iotaC", "cmax"], "cle", [1, 10, 1, N], BOOL)
n("And", ["cge", "cle"], "colfill", [1, 10, 1, N], BOOL)

# value plane = sum_k k * rowfill_k(r) * colfill_k(c)  (Einsum contracts channel k)
n("Cast", ["rowfill"], "rff", [1, 10, N, 1], F16, to=F16)
n("Cast", ["colfill"], "cff", [1, 10, 1, N], F16, to=F16)
n("Mul", ["rff", "kw"], "rfk0", [1, 10, N, 1], F16)
n("Reshape", ["rfk0", "shR3"], "rfk", [1, 10, N], F16)
n("Reshape", ["cff", "shR3"], "cfk", [1, 10, N], F16)
n("Einsum", ["rfk", "cfk"], "valp", [1, N, N], F16, equation="akr,akc->arc")

# in-grid mask = rowany(r) AND colany(c)  (any channel incl background present)
n("ReduceMax", ["rowpresR"], "rowanyR", [1, 1, 30, 1], F32, axes=[1], keepdims=1)
n("Slice", ["rowanyR", "s0", "eN", "ax2"], "rowany0", [1, 1, N, 1], F32)
n("Reshape", ["rowany0", "shRany"], "rowany", [1, N, 1], F32)
n("ReduceMax", ["colpresR"], "colanyR", [1, 1, 1, 30], F32, axes=[1], keepdims=1)
n("Slice", ["colanyR", "s0", "eN", "ax3"], "colany0", [1, 1, 1, N], F32)
n("Reshape", ["colany0", "shCany"], "colany", [1, 1, N], F32)
n("Mul", ["rowany", "colany"], "ingf", [1, N, N], F32)
n("Greater", ["ingf", "half32"], "ingrid", [1, N, N], BOOL)

# mask out-of-grid to -1 sentinel; re-one-hot; pad
n("Where", ["ingrid", "valp", "neg1"], "masked", [1, N, N], F16)
n("Reshape", ["masked", "sh11NN"], "masked4", [1, 1, N, N], F16)
n("Equal", ["masked4", "pal"], "oh", [1, 10, N, N], BOOL)
n("Pad", ["oh", "pad30"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t132", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task132_bbox.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task132.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
