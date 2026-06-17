"""task304: 3x3 input -> 9x9 self-fractal. M = the most frequent (nonzero) color. Output block
(a,b) (a 3x3 tile) is a copy of the whole input iff input[a,b]==M, else empty. I.e.
out = Kron(mask, input) where mask = (input==M). Verified 266/266 numpy. Fixed 3x3->9x9 (banked
cost 10279 wasted the 30x30 frame; tiny grids).

Construction: count[k]=ReduceSum(input) with index 0 pushed to -inf; M-channel indicator ind =
Equal(count, max). mask3 = crop-Einsum weighted by ind (1 where dominant color); V3 = crop-Einsum
weighted by arange (the value plane). out = Einsum('ncab,ncij->ncaibj', mask3, V3) reshaped (9,9)
= the Kron product. value+1, Pad, Equal palette. See notes/task304.md."""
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

E3 = np.eye(30, dtype=np.float32)[:3]
ini(E3, F32, "E3")
ini(np.arange(0, 10).reshape(1, 10).astype(np.float32), F32, "ar10")
big0 = np.zeros((1, 10, 1, 1), np.float32); big0[0, 0, 0, 0] = 1000.0
ini(big0, F32, "big0")
ini([2, 3], I64, "axall"); ini([1, 10], I64, "sh110"); ini([1, 1, 9, 9], I64, "sh1199")
ini(np.float16(1.0), F16, "one16")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float16), F16, "palp1")
ini([0, 0, 0, 0, 0, 0, 30 - 9, 30 - 9], I64, "pad30")

# dominant (most frequent nonzero) color indicator
n("ReduceSum", ["input", "axall"], "count", [1, 10, 1, 1], F32, keepdims=1)
n("Sub", ["count", "big0"], "cadj", [1, 10, 1, 1], F32)
n("ReduceMax", ["cadj"], "maxc", [1, 1, 1, 1], F32, axes=[1], keepdims=1)
n("Equal", ["cadj", "maxc"], "ind", [1, 10, 1, 1], BOOL); n("Cast", ["ind"], "indf", [1, 10, 1, 1], F32, to=F32)
n("Reshape", ["indf", "sh110"], "indw", [1, 10], F32)

# dominant-cell mask (3x3) and value plane (3x3) via crop-Einsums
n("Einsum", ["input", "indw", "E3", "E3"], "mask3", [1, 1, 3, 3], F32, equation="nkij,ck,pi,qj->ncpq")
n("Einsum", ["input", "ar10", "E3", "E3"], "V3", [1, 1, 3, 3], F32, equation="nkij,ck,pi,qj->ncpq")

# Kron(mask3, V3) -> 9x9
n("Einsum", ["mask3", "V3"], "out6", [1, 1, 3, 3, 3, 3], F32, equation="ncab,ncij->ncaibj")
n("Reshape", ["out6", "sh1199"], "out9", [1, 1, 9, 9], F32)
n("Cast", ["out9"], "out9h", [1, 1, 9, 9], F16, to=F16)
n("Add", ["out9h", "one16"], "Vp1", [1, 1, 9, 9], F16)
n("Pad", ["Vp1", "pad30"], "padded", [1, 1, 30, 30], F16)
n("Equal", ["padded", "palp1"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t304", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task304_fractal.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task304.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
