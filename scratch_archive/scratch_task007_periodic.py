"""task007: fixed 7x7. The grid is an anti-diagonal periodic pattern of period 3: out[i,j] depends
only on (i+j)%3. The input is a PARTIAL copy of that pattern (some cells blanked); the output is
the full tiling. RULE (verified 266/266). Banked cost 5058 (full 30x30 net); rebuilt at true N=7.

Construction (N=7; (i+j)%3 classes are CONSTANT masks since the grid is fixed-size):
- V crop-Einsum (1,1,7,7) -> Vh. C0/C1/C2 = constant (i+j)%3 partition masks.
- pv_k = ReduceMax(Vh * Ck) over spatial -> the pattern color for class k (max picks the nonzero
  copy; blanks are 0). outV = pv0*C0 + pv1*C1 + pv2*C2. value+1, Pad to 30, Equal(palette)."""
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

N = 7
ini(np.eye(30, dtype=np.float32)[:N], F32, "EN")
ini(np.arange(0, 10).reshape(1, 10).astype(np.float32), F32, "ar10")
for k in range(3):
    Ck = (np.add.outer(np.arange(N), np.arange(N)) % 3 == k).astype(np.float16).reshape(1, 1, N, N)
    ini(Ck, F16, f"C{k}")
ini(np.float16(1.0), F16, "one16")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float16), F16, "palp1")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

n("Einsum", ["input", "ar10", "EN", "EN"], "V", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("Cast", ["V"], "Vh", [1, 1, N, N], F16, to=F16)
terms = []
for k in range(3):
    n("Mul", ["Vh", f"C{k}"], f"p{k}", [1, 1, N, N], F16)
    n("ReduceMax", [f"p{k}"], f"pv{k}", [1, 1, 1, 1], F16, axes=[2, 3], keepdims=1)
    n("Mul", [f"pv{k}", f"C{k}"], f"t{k}", [1, 1, N, N], F16)
    terms.append(f"t{k}")
n("Add", [terms[0], terms[1]], "s01", [1, 1, N, N], F16)
n("Add", ["s01", terms[2]], "outV", [1, 1, N, N], F16)

n("Add", ["outV", "one16"], "Vp1", [1, 1, N, N], F16)
n("Pad", ["Vp1", "pad30"], "padded", [1, 1, 30, 30], F16)
n("Equal", ["padded", "palp1"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t007", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task007_periodic.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task007.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
