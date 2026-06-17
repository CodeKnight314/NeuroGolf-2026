"""task010: fixed 9x9. Columns hold bottom-anchored bars of color 5 (varying heights, no ties).
RULE (verified 265/265): recolor each bar by its HEIGHT RANK — tallest bar -> 1, 2nd-tallest -> 2,
3rd -> 3, ... (rank = 1 + count of strictly taller columns). Empty columns stay 0. Banked cost
5015 (full 30x30 net); rebuilt at true N=9.

Construction (N=9, single value plane; height/rank logic on tiny vectors):
- V crop -> Vh; m5 = (Vh==5); h[j] = ReduceSum(m5 over rows) (1,1,1,9) f32.
- pairwise: hj = reshape h to (1,1,9,1); taller[j,k] = Greater(h(1,1,1,9), hj) -> (1,1,9,9);
  cnt[j] = ReduceSum over k -> (1,1,9,1) = #strictly-taller. rank = (cnt+1)*(h[j]>0).
- reshape rank to (1,1,1,9) and paint: outV = m5 * rank (per-column value on the 5-cells).
  value+1, Pad to 30, Equal(palette). See notes/task010.md."""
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

N = 9
ini(np.eye(30, dtype=np.float32)[:N], F32, "EN")
ini(np.arange(0, 10).reshape(1, 10).astype(np.float32), F32, "ar10")
ini(np.float16(5.0), F16, "five16")
ini(np.float32(0.0), F32, "zero32"); ini(np.float32(1.0), F32, "one32")
ini([2], I64, "axrow"); ini([3], I64, "axk")
ini([1, 1, N, 1], I64, "shJ1"); ini([1, 1, 1, N], I64, "sh1J")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float16), F16, "palp1")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

n("Einsum", ["input", "ar10", "EN", "EN"], "V", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("Cast", ["V"], "Vh", [1, 1, N, N], F16, to=F16)
n("Equal", ["Vh", "five16"], "m5", [1, 1, N, N], BOOL); n("Cast", ["m5"], "m5f", [1, 1, N, N], F16, to=F16)
n("Cast", ["m5f"], "m5f32", [1, 1, N, N], F32, to=F32)
n("ReduceSum", ["m5f32", "axrow"], "h", [1, 1, 1, N], F32, keepdims=1)   # heights, indexed by col

# pairwise strictly-taller count -> rank
n("Reshape", ["h", "shJ1"], "hj", [1, 1, N, 1], F32)
n("Greater", ["h", "hj"], "taller", [1, 1, N, N], BOOL); n("Cast", ["taller"], "tallerf", [1, 1, N, N], F32, to=F32)
n("ReduceSum", ["tallerf", "axk"], "cnt", [1, 1, N, 1], F32, keepdims=1)  # #strictly taller (axis2=j)
n("Add", ["cnt", "one32"], "rk", [1, 1, N, 1], F32)
n("Greater", ["hj", "zero32"], "nzc", [1, 1, N, 1], BOOL); n("Cast", ["nzc"], "nzcf", [1, 1, N, 1], F32, to=F32)
n("Mul", ["rk", "nzcf"], "rankj", [1, 1, N, 1], F32)
n("Reshape", ["rankj", "sh1J"], "rankc", [1, 1, 1, N], F32)
n("Cast", ["rankc"], "rankh", [1, 1, 1, N], F16, to=F16)
n("Mul", ["m5f", "rankh"], "outV", [1, 1, N, N], F16)

ini(np.float16(1.0), F16, "one16")
n("Add", ["outV", "one16"], "Vp1", [1, 1, N, N], F16)
n("Pad", ["Vp1", "pad30"], "padded", [1, 1, 30, 30], F16)
n("Equal", ["padded", "palp1"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t010", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task010_rankbars.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task010.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
