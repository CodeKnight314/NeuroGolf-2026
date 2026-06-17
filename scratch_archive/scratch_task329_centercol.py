"""task329: keep ONLY the center column (index W//2), zero every other cell. Verified 266/266.
Grids are odd squares (3,5,7,9) so center col = (W-1)/2. Output same size.

Construction (value space, grid is top-left, detect W from the one-hot in-grid mask):
- V  = Einsum('nkij,k,pi,qj->npq', input, arange10, E, E) -> (1,N,N) color value plane (0 out-of-grid).
- IG = Einsum('nkij,k,pi,qj->npq', input, ones10,  E, E) -> (1,N,N) = 1 in-grid (one channel set), 0 out.
- colpres = ReduceMax(IG over rows); W = ReduceSum(colpres); cc = (W-1)/2.
- colmask[c] = (iota_c == cc); Vkeep = V*colmask.
- Vp1 = (Vkeep+1)*IG  (in-grid non-center -> 1 -> bg; center -> color+1; out-of-grid -> 0).
- Cast uint8, Pad N->30, Equal vs [1..10] -> output (free)."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64, U8 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64, TP.UINT8
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64, U8: np.uint8}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs

N = 10
DT = F16
ini(np.arange(10).astype(np.float32), F32, "w10")
ini(np.ones(10, np.float32), F32, "ones10")
ini(np.eye(30, dtype=np.float32)[:N], F32, "E")
ini(np.arange(N).reshape(1,1,N).astype(np.float16), DT, "iotac")
ini(np.float16(1.0), DT, "one"); ini(np.float16(0.5), DT, "half")
ini([2], I64, "axc")                       # ReduceSum axes (axis 2)
ini([1,1,N,N], I64, "shNN")
ini(np.arange(1,11).reshape(1,10,1,1).astype(np.uint8), U8, "palp1")
ini([0,0,0,0, 0,0,30-N,30-N], I64, "pad30")

n("Einsum", ["input","w10","E","E"], "Vf", [1,N,N], F32, equation="nkij,k,pi,qj->npq")
n("Einsum", ["input","ones10","E","E"], "IGf", [1,N,N], F32, equation="nkij,k,pi,qj->npq")
n("Cast", ["Vf"], "V", [1,N,N], DT, to=DT)
n("Cast", ["IGf"], "IG", [1,N,N], DT, to=DT)
n("ReduceMax", ["IG"], "colpres", [1,1,N], DT, axes=[1], keepdims=1)
n("ReduceSum", ["colpres","axc"], "W", [1,1,1], DT, keepdims=1)
n("Sub", ["W","one"], "Wm1", [1,1,1], DT)
n("Mul", ["Wm1","half"], "cc", [1,1,1], DT)
n("Equal", ["iotac","cc"], "cmb", [1,1,N], BOOL); n("Cast", ["cmb"], "cm", [1,1,N], DT, to=DT)
n("Mul", ["V","cm"], "Vkeep", [1,N,N], DT)
n("Add", ["Vkeep","one"], "Vp1a", [1,N,N], DT)
n("Mul", ["Vp1a","IG"], "Vp1", [1,N,N], DT)
n("Reshape", ["Vp1","shNN"], "Vp1r", [1,1,N,N], DT)
n("Cast", ["Vp1r"], "Vu", [1,1,N,N], U8, to=U8)
n("Pad", ["Vu","pad30"], "padded", [1,1,30,30], U8)
n("Equal", ["padded","palp1"], "output", [1,10,30,30], BOOL)

g = H.make_graph(nodes, "t329", [H.make_tensor_value_info("input", F32, [1,10,30,30])],
                 [H.make_tensor_value_info("output", BOOL, [1,10,30,30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task329_centercol.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task329.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
def oh(g):
    g = np.array(g); a = np.zeros((1,10,30,30), np.float32)
    for r in range(g.shape[0]):
        for c in range(g.shape[1]): a[0, g[r,c], r, c] = 1.0
    return a
ok=0; bad=[]
for i,e in enumerate(ex):
    out = sess.run(None, {"input": oh(e["input"])})[0][0] > 0.0
    exp = np.array(e["output"]); eh = np.zeros((10,30,30), bool)
    for r in range(exp.shape[0]):
        for c in range(exp.shape[1]): eh[exp[r,c], r, c] = True
    if np.array_equal(out, eh): ok += 1
    elif len(bad) < 5: bad.append(i)
print(f"ORT exact: {ok}/{len(ex)}  fails {bad}")
res = scorer.evaluate(m, d, run_examples=True)
print(f"cost={res['cost']} params={res['params']} memory={res['memory']} points={res['points']:.3f} ready={res['ready']}")
