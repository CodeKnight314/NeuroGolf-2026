"""task390: a colour-2 box of two parallel bars (horizontal OR vertical); colour-5
shapes sit inside. Output reflects each 5 across the NEARER bar to the OUTSIDE
(distance preserved), removes the interior 5s, keeps the box.
Orientation = horizontal bars iff some row has >= as many 2s as the fullest column.
Guarded-Gather reflection (task154 pattern). 15x15. See notes/task390.md."""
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

ini(np.arange(0, 10), F32, "wv")
ini(np.eye(30)[:N], F32, "Esel")
ini(np.arange(0, 10).reshape(1, 10, 1, 1), F16, "pal")
for nm, v in [("c0", 0.), ("c2", 2.), ("c5", 5.), ("half", .5), ("two", 2.), ("c14", 14.), ("cN", float(N)), ("big", 100.)]:
    ini(np.float16(v), F16, nm)
ini(np.arange(N).reshape(N, 1), F16, "iotaR2")     # (N,1)
ini(np.arange(N).reshape(1, N), F16, "iotaC2")     # (1,N)
ini(np.arange(N), F16, "iotaR1")                   # (N,)
ini([N, N], I64, "shNN"); ini([1, 1, N, N], I64, "sh11NN")
ini([0, 0, 1, 0], I64, "padrow"); ini([0, 0, 0, 1], I64, "padcol")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")
ini([1], I64, "sumax_c")                           # ReduceSum axis input
ini([0], I64, "sumax_r")
ini([1], I64, "sh0")                               # reshape 2*edge to (1,) (avoid 0-d)

# value plane (colour) cropped to NxN
n("Einsum", ["input", "wv", "Esel", "Esel"], "Ve", [1, N, N], F32, equation="nkij,k,pi,qj->npq")
n("Cast", ["Ve"], "Vef", [1, N, N], F16, to=F16)
n("Reshape", ["Vef", "shNN"], "V", [N, N], F16)

# box (colour 2) bbox edges
n("Equal", ["V", "c2"], "twom", [N, N], BOOL)
n("Cast", ["twom"], "twomf", [N, N], F16, to=F16)
n("ReduceMax", ["twomf"], "rowhas", [N, 1], F16, axes=[1], keepdims=1)   # (N,1) row has a 2
n("ReduceMax", ["twomf"], "colhas", [1, N], F16, axes=[0], keepdims=1)   # (1,N)
# top = min row w/ 2 ; bot = max row ; via iota*has +(1-has)*big
n("Mul", ["iotaR2", "rowhas"], "rterm0", [N, 1], F16)
n("Sub", ["half", "rowhas"], "nrh0", [N, 1], F16)                      # 0.5-has  (<0 if has)
n("Less", ["nrh0", "c0"], "rhas_b", [N, 1], BOOL)                      # has a 2 in row
n("Where", ["rhas_b", "rterm0", "big"], "rtop", [N, 1], F16)
n("ReduceMin", ["rtop"], "top", [1, 1], F16, axes=[0, 1], keepdims=1)
n("ReduceMax", ["rterm0"], "bot", [1, 1], F16, axes=[0, 1], keepdims=1)
n("Mul", ["iotaC2", "colhas"], "cterm0", [1, N], F16)
n("Sub", ["half", "colhas"], "nch0", [1, N], F16)
n("Less", ["nch0", "c0"], "chas_b", [1, N], BOOL)
n("Where", ["chas_b", "cterm0", "big"], "cleft", [1, N], F16)
n("ReduceMin", ["cleft"], "left", [1, 1], F16, axes=[0, 1], keepdims=1)
n("ReduceMax", ["cterm0"], "right", [1, 1], F16, axes=[0, 1], keepdims=1)
# midpoints
n("Add", ["top", "bot"], "tb", [1, 1], F16); n("Mul", ["tb", "half"], "midr", [1, 1], F16)
n("Add", ["left", "right"], "lr", [1, 1], F16); n("Mul", ["lr", "half"], "midc", [1, 1], F16)

# orientation: horizontal bars iff max row-count of 2s >= max col-count
n("ReduceSum", ["twomf", "sumax_c"], "rowsum", [N, 1], F16, keepdims=1)
n("ReduceSum", ["twomf", "sumax_r"], "colsum", [1, N], F16, keepdims=1)
n("ReduceMax", ["rowsum"], "maxrow", [1, 1], F16, axes=[0, 1], keepdims=1)
n("ReduceMax", ["colsum"], "maxcol", [1, 1], F16, axes=[0, 1], keepdims=1)
n("GreaterOrEqual", ["maxrow", "maxcol"], "horiz", [1, 1], BOOL)

# 5 mask, split into halves
n("Equal", ["V", "c5"], "in5", [N, N], BOOL)
n("Cast", ["in5"], "in5f", [N, N], F16, to=F16)
n("LessOrEqual", ["iotaR2", "midr"], "lor_b", [N, 1], BOOL); n("Cast", ["lor_b"], "lor", [N, 1], F16, to=F16)
n("Mul", ["in5f", "lor"], "half_top", [N, N], F16)
n("Greater", ["iotaR2", "midr"], "hir_b", [N, 1], BOOL); n("Cast", ["hir_b"], "hir", [N, 1], F16, to=F16)
n("Mul", ["in5f", "hir"], "half_bot", [N, N], F16)
n("LessOrEqual", ["iotaC2", "midc"], "loc_b", [1, N], BOOL); n("Cast", ["loc_b"], "loc", [1, N], F16, to=F16)
n("Mul", ["in5f", "loc"], "half_left", [N, N], F16)
n("Greater", ["iotaC2", "midc"], "hic_b", [1, N], BOOL); n("Cast", ["hic_b"], "hic", [1, N], F16, to=F16)
n("Mul", ["in5f", "hic"], "half_right", [N, N], F16)

def reflect(src, edge, axis, out):
    # out[..]=src[2*edge - iota] along axis, guarded (bad idx -> zero pad lane)
    pad = "padrow" if axis == 0 else "padcol"
    pshape = [N + 1, N] if axis == 0 else [N, N + 1]
    n("Pad", [src, pad], out + "_pad", pshape, F16)
    n("Mul", [edge, "two"], out + "_2e", [1, 1], F16)
    n("Reshape", [out + "_2e", "sh0"], out + "_2es", [1], F16)       # (1,) 2*edge
    n("Sub", [out + "_2es", "iotaR1"], out + "_idxf", [N], F16)      # (N,)
    n("GreaterOrEqual", [out + "_idxf", "c0"], out + "_v1", [N], BOOL)
    n("LessOrEqual", [out + "_idxf", "c14"], out + "_v2", [N], BOOL)
    n("And", [out + "_v1", out + "_v2"], out + "_v", [N], BOOL)
    n("Where", [out + "_v", out + "_idxf", "cN"], out + "_idg", [N], F16)
    n("Cast", [out + "_idg"], out + "_idx", [N], I64, to=I64)
    n("Gather", [out + "_pad", out + "_idx"], out, [N, N], F16, axis=axis)
    return out

reflect("half_top", "top", 0, "refl_top")
reflect("half_bot", "bot", 0, "refl_bot")
reflect("half_left", "left", 1, "refl_left")
reflect("half_right", "right", 1, "refl_right")
n("Add", ["refl_top", "refl_bot"], "out5_h", [N, N], F16)
n("Add", ["refl_left", "refl_right"], "out5_v", [N, N], F16)
n("Where", ["horiz", "out5_h", "out5_v"], "out5", [N, N], F16)
n("Greater", ["out5", "half"], "out5b", [N, N], BOOL)

# compose value plane: box 2s, reflected 5s, else 0
n("Where", ["out5b", "c5", "c0"], "five_or_0", [N, N], F16)
n("Where", ["twom", "c2", "five_or_0"], "outV", [N, N], F16)
n("Reshape", ["outV", "sh11NN"], "outV4", [1, 1, N, N], F16)
n("Equal", ["outV4", "pal"], "oh", [1, 10, N, N], BOOL)
n("Pad", ["oh", "pad30"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t390", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task390_reflectout.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task390.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
    elif len(bad) < 6: bad.append(i)
print(f"ORT exact: {ok}/{len(ex)}  fails {bad}")
res = scorer.evaluate(m, d, run_examples=True)
print(f"cost={res['cost']} points={res['points']:.3f} ready={res['ready']}")
