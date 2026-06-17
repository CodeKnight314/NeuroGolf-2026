"""task091: crop to the 5-edge frame bbox (rows[min5-1..max5+1] x cols[min5..max5]),
shift to top-left of 30x30, mask the rest to 0. Dynamic shift-crop (no size gamble).
See notes/task091.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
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
for nm, v in [("c6", 6.), ("one", 1.), ("big", 100.), ("three", 3.), ("zero", 0.), ("f29", 29.)]:
    ini(np.float16(v), F16, nm)
ini(np.arange(30), F16, "iota1d")                 # (30,)
ini(np.arange(30).reshape(30, 1), F16, "iotaC")   # (30,1)
ini(np.arange(30).reshape(1, 30), F16, "iotaR")   # (1,30)
ini([30, 30], I64, "shNN"); ini([1, 1, 30, 30], I64, "sh4")

# value plane
n("Conv", ["input", "wconv"], "V4", [1, 1, 30, 30], F32)
n("Cast", ["V4"], "Vf", [1, 1, 30, 30], F16, to=F16)
n("Reshape", ["Vf", "shNN"], "V", [30, 30], F16)

# 5-mask -> per-row / per-col presence
n("Equal", ["V", "c6"], "five", [30, 30], BOOL)
n("Cast", ["five"], "fivef", [30, 30], F16, to=F16)
n("ReduceMax", ["fivef"], "row5", [30, 1], F16, axes=[1], keepdims=1)
n("ReduceMax", ["fivef"], "col5", [1, 30], F16, axes=[0], keepdims=1)

# min/max 5 row & col (scalars)
n("Mul", ["iotaC", "row5"], "ir", [30, 1], F16)
n("ReduceMax", ["ir"], "maxr", [], F16, axes=[0, 1], keepdims=0)
n("Sub", ["one", "row5"], "nrow5", [30, 1], F16)
n("Mul", ["nrow5", "big"], "nrb", [30, 1], F16)
n("Add", ["ir", "nrb"], "irm", [30, 1], F16)
n("ReduceMin", ["irm"], "minr", [], F16, axes=[0, 1], keepdims=0)
n("Mul", ["iotaR", "col5"], "ic", [1, 30], F16)
n("ReduceMax", ["ic"], "maxc", [], F16, axes=[0, 1], keepdims=0)
n("Sub", ["one", "col5"], "ncol5", [1, 30], F16)
n("Mul", ["ncol5", "big"], "ncb", [1, 30], F16)
n("Add", ["ic", "ncb"], "icm", [1, 30], F16)
n("ReduceMin", ["icm"], "minc", [], F16, axes=[0, 1], keepdims=0)

# bbox: r0=minr-1, c0=minc, fh=maxr-minr+3, fw=maxc-minc+1
n("Sub", ["minr", "one"], "r0", [], F16)
n("Sub", ["maxr", "minr"], "dr", [], F16)
n("Add", ["dr", "three"], "fh", [], F16)
n("Sub", ["maxc", "minc"], "dc", [], F16)
n("Add", ["dc", "one"], "fw", [], F16)

# shift indices = clamp(iota + start, 0, 29) -> int64
n("Add", ["iota1d", "r0"], "ridx_f", [30], F16)
n("Clip", ["ridx_f", "zero", "f29"], "ridx_c", [30], F16)
n("Cast", ["ridx_c"], "ridx", [30], I64, to=I64)
n("Add", ["iota1d", "minc"], "cidx_f", [30], F16)
n("Clip", ["cidx_f", "zero", "f29"], "cidx_c", [30], F16)
n("Cast", ["cidx_c"], "cidx", [30], I64, to=I64)

# gather-shift then mask to frame size
n("Gather", ["V", "ridx"], "sh0", [30, 30], F16, axis=0)
n("Gather", ["sh0", "cidx"], "shifted", [30, 30], F16, axis=1)
n("Less", ["iotaC", "fh"], "vrow", [30, 1], BOOL)
n("Less", ["iotaR", "fw"], "vcol", [1, 30], BOOL)
n("And", ["vrow", "vcol"], "valid", [30, 30], BOOL)
n("Where", ["valid", "shifted", "zero"], "outV", [30, 30], F16)
n("Reshape", ["outV", "sh4"], "oV4", [1, 1, 30, 30], F16)
n("Equal", ["oV4", "pal"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t091", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task091_framecrop.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task091.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
