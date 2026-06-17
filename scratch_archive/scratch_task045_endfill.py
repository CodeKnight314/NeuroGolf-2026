"""task045: fixed 10x10. Input has color ONLY at the two row-endpoints (col 0 and col 9).
RULE (verified 265/265): for each row, if the two endpoints are equal AND nonzero, fill the
entire row with that color; otherwise leave the row unchanged (endpoints preserved). Banked
cost 7425 (a full-30x30 net); rebuilt at true N=10.

Construction (lean, single value plane, arithmetic row-select):
- V crop-Einsum (1,1,10,10). left=Gather col0, right=Gather col9 (each (1,1,10,1)).
- match = (left==right) AND (left>0)  -> per-row bool (1,1,10,1).
- outV = match*left + (1-match)*V : matched rows broadcast left's color across all cols;
  unmatched rows keep V. value+1, Pad to 30, Equal(palette). See notes/task045.md."""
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

ini(np.eye(30, dtype=np.float32)[:10], F32, "E10")
ini(np.arange(0, 10).reshape(1, 10).astype(np.float32), F32, "ar10")
ini([0], I64, "i0"); ini([9], I64, "i9")
ini(np.float16(0.0), F16, "zero16"); ini(np.float16(1.0), F16, "one16")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float16), F16, "palp1")
ini([0, 0, 0, 0, 0, 0, 30 - 10, 30 - 10], I64, "pad30")

# value plane (10x10) and the two endpoint columns
n("Einsum", ["input", "ar10", "E10", "E10"], "V", [1, 1, 10, 10], F32, equation="nkij,ck,pi,qj->ncpq")
n("Cast", ["V"], "Vh", [1, 1, 10, 10], F16, to=F16)
n("Gather", ["Vh", "i0"], "left", [1, 1, 10, 1], F16, axis=3)
n("Gather", ["Vh", "i9"], "right", [1, 1, 10, 1], F16, axis=3)

# match = endpoints equal AND nonzero
n("Equal", ["left", "right"], "eqLR", [1, 1, 10, 1], BOOL)
n("Greater", ["left", "zero16"], "pos", [1, 1, 10, 1], BOOL)
n("And", ["eqLR", "pos"], "match", [1, 1, 10, 1], BOOL)
n("Cast", ["match"], "matchf", [1, 1, 10, 1], F16, to=F16)
n("Sub", ["one16", "matchf"], "nm", [1, 1, 10, 1], F16)

# outV = match*left (broadcast over cols) + (1-match)*V
n("Mul", ["matchf", "left"], "fillV", [1, 1, 10, 1], F16)
n("Mul", ["nm", "Vh"], "keepV", [1, 1, 10, 10], F16)
n("Add", ["keepV", "fillV"], "outV", [1, 1, 10, 10], F16)

n("Add", ["outV", "one16"], "Vp1", [1, 1, 10, 10], F16)
n("Pad", ["Vp1", "pad30"], "padded", [1, 1, 30, 30], F16)
n("Equal", ["padded", "palp1"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t045", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task045_endfill.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task045.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
