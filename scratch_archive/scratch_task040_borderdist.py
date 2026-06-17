"""task040: fixed 10x10. Two solid opposite borders — EITHER col0 & col9 (vertical case) OR row0
& row9 (horizontal case) — each a single solid color. Interior marker cells recolor to the color
of the NEARER border (by column-half in the vertical case, row-half in the horizontal case).
RULE (verified 266/266). Banked cost 7868 (full 30x30 net); rebuilt at true N=10.

Key trick: recolor EVERY nonzero cell to a "nearer-border color field"; the border cells sit in
their own half so the field maps them back to their own color -> a single uniform rule.
- vertical_f = (col0 fully nonzero) : detect orientation from the left border's fill count.
- vfield[j] = cl*leftHalf[j] + cr*rightHalf[j]   (constant half masks; depends only on column)
- hfield[i] = ct*topHalf[i] + cb*botHalf[i]       (depends only on row)
- field = vertical_f*vfield + (1-vertical_f)*hfield ; outV = nz * field. See notes/task040.md."""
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

N = 10
lh = (np.arange(N) <= (N - 1 - np.arange(N))).astype(np.float16)  # j<=9-j -> left half (cols 0..4)
ini(np.eye(30, dtype=np.float32)[:N], F32, "EN")
ini(np.arange(0, 10).reshape(1, 10).astype(np.float32), F32, "ar10")
ini(lh.reshape(1, 1, 1, N), F16, "leftH"); ini((1 - lh).reshape(1, 1, 1, N), F16, "rightH")
ini(lh.reshape(1, 1, N, 1), F16, "topH"); ini((1 - lh).reshape(1, 1, N, 1), F16, "botH")
ini([0], I64, "i0"); ini([N - 1], I64, "iL")
ini(np.float16(0.0), F16, "zero16"); ini(np.float16(1.0), F16, "one16"); ini(np.float32(float(N)), F32, "Nf")
ini([2], I64, "axrow")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float16), F16, "palp1")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

# value plane + nonzero mask
n("Einsum", ["input", "ar10", "EN", "EN"], "V", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("Cast", ["V"], "Vh", [1, 1, N, N], F16, to=F16)
n("Greater", ["Vh", "zero16"], "nz", [1, 1, N, N], BOOL); n("Cast", ["nz"], "nzf", [1, 1, N, N], F16, to=F16)

# the four border colors (max over the border line; solid -> the color)
n("Gather", ["Vh", "i0"], "col0", [1, 1, N, 1], F16, axis=3)
n("Gather", ["Vh", "iL"], "colL", [1, 1, N, 1], F16, axis=3)
n("Gather", ["Vh", "i0"], "row0", [1, 1, 1, N], F16, axis=2)
n("Gather", ["Vh", "iL"], "rowL", [1, 1, 1, N], F16, axis=2)
n("ReduceMax", ["col0"], "cl", [1, 1, 1, 1], F16, axes=[2], keepdims=1)
n("ReduceMax", ["colL"], "cr", [1, 1, 1, 1], F16, axes=[2], keepdims=1)
n("ReduceMax", ["row0"], "ct", [1, 1, 1, 1], F16, axes=[3], keepdims=1)
n("ReduceMax", ["rowL"], "cb", [1, 1, 1, 1], F16, axes=[3], keepdims=1)

# orientation: vertical iff col0 fully nonzero (count == N)
n("Cast", ["nz"], "nzf32", [1, 1, N, N], F32, to=F32)
n("Gather", ["nzf32", "i0"], "nz0", [1, 1, N, 1], F32, axis=3)
n("ReduceSum", ["nz0", "axrow"], "c0cnt", [1, 1, 1, 1], F32, keepdims=1)
n("Equal", ["c0cnt", "Nf"], "vert", [1, 1, 1, 1], BOOL); n("Cast", ["vert"], "vf", [1, 1, 1, 1], F16, to=F16)

# vfield (column-based) and hfield (row-based)
n("Mul", ["cl", "leftH"], "vL", [1, 1, 1, N], F16); n("Mul", ["cr", "rightH"], "vR", [1, 1, 1, N], F16)
n("Add", ["vL", "vR"], "vfield", [1, 1, 1, N], F16)
n("Mul", ["ct", "topH"], "hT", [1, 1, N, 1], F16); n("Mul", ["cb", "botH"], "hB", [1, 1, N, 1], F16)
n("Add", ["hT", "hB"], "hfield", [1, 1, N, 1], F16)
# field = vf*vfield + (1-vf)*hfield  -> broadcasts (1,1,1,N) and (1,1,N,1) to (1,1,N,N)
n("Sub", ["one16", "vf"], "nvf", [1, 1, 1, 1], F16)
n("Mul", ["vf", "vfield"], "fv", [1, 1, 1, N], F16); n("Mul", ["nvf", "hfield"], "fh", [1, 1, N, 1], F16)
n("Add", ["fv", "fh"], "field", [1, 1, N, N], F16)
n("Mul", ["nzf", "field"], "outV", [1, 1, N, N], F16)

n("Add", ["outV", "one16"], "Vp1", [1, 1, N, N], F16)
n("Pad", ["Vp1", "pad30"], "padded", [1, 1, 30, 30], F16)
n("Equal", ["padded", "palp1"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t040", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task040_borderdist.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task040.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
