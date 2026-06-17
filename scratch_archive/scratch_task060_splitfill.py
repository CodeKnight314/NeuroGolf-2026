"""task060: fixed 5x11. One row carries two endpoint colors (col0 = left color, col10 = right).
Output fills that row: cols 0-4 = left color, col5 = 5, cols 6-10 = right color; all other rows
stay empty. RULE (verified 265/265). Banked cost 5581 (full 30x30 net); rebuilt at true N=5x11.

Construction: V crop (1,1,5,11) -> Vh. left=Gather col0, right=Gather col10 (each (1,1,5,1)).
rowactive = (left>0)|(right>0) -> (1,1,5,1). fill = left*leftMask + right*rightMask + 5*midMask
(constant column masks: cols0-4 / col5 / cols6-10). outV = rowactive*fill. value+1, Pad, Equal."""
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

HH, WW = 5, 11
mid = WW // 2  # =5
lm = np.zeros((1, 1, 1, WW), np.float16); lm[0, 0, 0, :mid] = 1
rm = np.zeros((1, 1, 1, WW), np.float16); rm[0, 0, 0, mid + 1:] = 1
mm5 = np.zeros((1, 1, 1, WW), np.float16); mm5[0, 0, 0, mid] = 5
ini(np.eye(30, dtype=np.float32)[:HH], F32, "EH"); ini(np.eye(30, dtype=np.float32)[:WW], F32, "EW")
ini(np.arange(0, 10).reshape(1, 10).astype(np.float32), F32, "ar10")
ini(lm, F16, "leftM"); ini(rm, F16, "rightM"); ini(mm5, F16, "mid5")
ini([0], I64, "i0"); ini([WW - 1], I64, "iL")
ini(np.float16(0.0), F16, "zero16"); ini(np.float16(1.0), F16, "one16")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float16), F16, "palp1")
ini([0, 0, 0, 0, 0, 0, 30 - HH, 30 - WW], I64, "pad30")

# value plane (5x11): rows via EH, cols via EW
n("Einsum", ["input", "ar10", "EH", "EW"], "V", [1, 1, HH, WW], F32, equation="nkij,ck,pi,qj->ncpq")
n("Cast", ["V"], "Vh", [1, 1, HH, WW], F16, to=F16)
n("Gather", ["Vh", "i0"], "left", [1, 1, HH, 1], F16, axis=3)
n("Gather", ["Vh", "iL"], "right", [1, 1, HH, 1], F16, axis=3)
n("Add", ["left", "right"], "lr", [1, 1, HH, 1], F16)
n("Greater", ["lr", "zero16"], "ra", [1, 1, HH, 1], BOOL); n("Cast", ["ra"], "raf", [1, 1, HH, 1], F16, to=F16)
n("Mul", ["left", "leftM"], "fL", [1, 1, HH, WW], F16)
n("Mul", ["right", "rightM"], "fR", [1, 1, HH, WW], F16)
n("Add", ["fL", "fR"], "fLR", [1, 1, HH, WW], F16)
n("Add", ["fLR", "mid5"], "fill", [1, 1, HH, WW], F16)
n("Mul", ["raf", "fill"], "outV", [1, 1, HH, WW], F16)

n("Add", ["outV", "one16"], "Vp1", [1, 1, HH, WW], F16)
n("Pad", ["Vp1", "pad30"], "padded", [1, 1, 30, 30], F16)
n("Equal", ["padded", "palp1"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t060", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task060_splitfill.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task060.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
