"""task093: a thick band (strip) of 5s, horizontal OR vertical, spanning the full grid. Markers
(any non-5 nonzero color) sit on either side. The band GROWS perpendicular: on each side, in each
line (column for a horizontal band / row for a vertical band), it extends outward by the COUNT of
markers on that side (a bar-chart). Markers removed. All grids 14x14 -> N=14.
See notes/task093.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
N = 14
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
ini([2], I64, "ax2"); ini([3], I64, "ax3")
ini(np.arange(N).reshape(1, 1, N, 1).astype(np.float32), F32, "iotaR")
ini(np.arange(N).reshape(1, 1, 1, N).astype(np.float32), F32, "iotaC")
ini(np.float32(0.5), F32, "half"); ini(np.float32(5.0), F32, "five"); ini(np.float32(float(N)), F32, "fullN")
ini(np.float16(5.0), F16, "five16"); ini(np.float16(0.0), F16, "zero16")
ini(np.arange(0, 10).reshape(1, 10, 1, 1).astype(np.float16), F16, "pal")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

# value plane, band(=5) mask, marker(=nonzero,!=5) mask
n("Einsum", ["input", "wval", "E", "E"], "V", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("Equal", ["V", "five"], "band", [1, 1, N, N], BOOL)
n("Cast", ["band"], "bandf", [1, 1, N, N], F32, to=F32)
n("Greater", ["V", "half"], "nz", [1, 1, N, N], BOOL)
n("Not", ["band"], "nb", [1, 1, N, N], BOOL)
n("And", ["nz", "nb"], "mark", [1, 1, N, N], BOOL)
n("Cast", ["mark"], "markf", [1, 1, N, N], F32, to=F32)

# orientation: full-of-5 rows (horizontal band) / cols (vertical band)
n("ReduceSum", ["bandf", "ax3"], "rowcnt", [1, 1, N, 1], F32, keepdims=1)
n("ReduceSum", ["bandf", "ax2"], "colcnt", [1, 1, 1, N], F32, keepdims=1)
n("Equal", ["rowcnt", "fullN"], "rowall", [1, 1, N, 1], BOOL)
n("Equal", ["colcnt", "fullN"], "colall", [1, 1, 1, N], BOOL)
n("Cast", ["rowall"], "rowallf", [1, 1, N, 1], F32, to=F32)
n("Cast", ["colall"], "colallf", [1, 1, 1, N], F32, to=F32)
n("ReduceMax", ["rowallf"], "isH", [1, 1, 1, 1], F32, axes=[2, 3], keepdims=1)
n("ReduceMax", ["colallf"], "isV", [1, 1, 1, 1], F32, axes=[2, 3], keepdims=1)
n("Greater", ["isH", "half"], "isHb", [1, 1, 1, 1], BOOL)
n("Greater", ["isV", "half"], "isVb", [1, 1, 1, 1], BOOL)

# ---- HORIZONTAL branch: band rows [bt,bb]; extend up/down per column by marker count ----
n("ArgMax", ["rowallf"], "bt_i", [1, 1, 1, 1], I64, axis=2, keepdims=1)
n("Cast", ["bt_i"], "bt", [1, 1, 1, 1], F32, to=F32)
n("Mul", ["iotaR", "rowallf"], "rmul", [1, 1, N, 1], F32)
n("ReduceMax", ["rmul"], "bb", [1, 1, 1, 1], F32, axes=[2], keepdims=1)
n("Less", ["iotaR", "bt"], "above", [1, 1, N, 1], BOOL)              # rows above band
n("Greater", ["iotaR", "bb"], "below", [1, 1, N, 1], BOOL)
n("Cast", ["above"], "abovef", [1, 1, N, 1], F32, to=F32)
n("Cast", ["below"], "belowf", [1, 1, N, 1], F32, to=F32)
n("Mul", ["markf", "abovef"], "mUp", [1, 1, N, N], F32)
n("Mul", ["markf", "belowf"], "mDn", [1, 1, N, N], F32)
n("ReduceSum", ["mUp", "ax2"], "nUp", [1, 1, 1, N], F32, keepdims=1)  # markers above, per col
n("ReduceSum", ["mDn", "ax2"], "nDn", [1, 1, 1, N], F32, keepdims=1)
n("Sub", ["bt", "iotaR"], "dUp", [1, 1, N, 1], F32)                  # bt - r (>=1 above band)
n("Sub", ["iotaR", "bb"], "dDn", [1, 1, N, 1], F32)
n("LessOrEqual", ["dUp", "nUp"], "leUp", [1, 1, N, N], BOOL)
n("LessOrEqual", ["dDn", "nDn"], "leDn", [1, 1, N, N], BOOL)
n("And", ["above", "leUp"], "extUp", [1, 1, N, N], BOOL)
n("And", ["below", "leDn"], "extDn", [1, 1, N, N], BOOL)
n("Or", ["extUp", "extDn"], "extH", [1, 1, N, N], BOOL)

# ---- VERTICAL branch: band cols [bl,br]; extend left/right per row by marker count ----
n("ArgMax", ["colallf"], "bl_i", [1, 1, 1, 1], I64, axis=3, keepdims=1)
n("Cast", ["bl_i"], "bl", [1, 1, 1, 1], F32, to=F32)
n("Mul", ["iotaC", "colallf"], "cmul", [1, 1, 1, N], F32)
n("ReduceMax", ["cmul"], "br", [1, 1, 1, 1], F32, axes=[3], keepdims=1)
n("Less", ["iotaC", "bl"], "left", [1, 1, 1, N], BOOL)
n("Greater", ["iotaC", "br"], "right", [1, 1, 1, N], BOOL)
n("Cast", ["left"], "leftf", [1, 1, 1, N], F32, to=F32)
n("Cast", ["right"], "rightf", [1, 1, 1, N], F32, to=F32)
n("Mul", ["markf", "leftf"], "mL", [1, 1, N, N], F32)
n("Mul", ["markf", "rightf"], "mR", [1, 1, N, N], F32)
n("ReduceSum", ["mL", "ax3"], "nL", [1, 1, N, 1], F32, keepdims=1)   # markers left, per row
n("ReduceSum", ["mR", "ax3"], "nR", [1, 1, N, 1], F32, keepdims=1)
n("Sub", ["bl", "iotaC"], "dL", [1, 1, 1, N], F32)
n("Sub", ["iotaC", "br"], "dR", [1, 1, 1, N], F32)
n("LessOrEqual", ["dL", "nL"], "leL", [1, 1, N, N], BOOL)
n("LessOrEqual", ["dR", "nR"], "leR", [1, 1, N, N], BOOL)
n("And", ["left", "leL"], "extL", [1, 1, N, N], BOOL)
n("And", ["right", "leR"], "extR", [1, 1, N, N], BOOL)
n("Or", ["extL", "extR"], "extV", [1, 1, N, N], BOOL)

# select orientation, union with band
n("And", ["extH", "isHb"], "selH", [1, 1, N, N], BOOL)
n("And", ["extV", "isVb"], "selV", [1, 1, N, N], BOOL)
n("Or", ["selH", "selV"], "ext", [1, 1, N, N], BOOL)
n("Or", ["band", "ext"], "five_mask", [1, 1, N, N], BOOL)
n("Where", ["five_mask", "five16", "zero16"], "outval", [1, 1, N, N], F16)
n("Equal", ["outval", "pal"], "oh", [1, 10, N, N], BOOL)
n("Pad", ["oh", "pad30"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t093", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task093_growbar.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task093.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
