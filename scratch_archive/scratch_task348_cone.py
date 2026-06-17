"""task348: a vertical 7-line (single column, top portion). Output = an upward-expanding triangle/cone
from the line's BOTTOM tip, alternating colors: cell (r,c) in cone iff |c-center| <= tip_row - r;
color = 7 if |c-center| even else 8; else 0. Verified 266/266. Grids <= 10.

Construction (value space):
- V/IG planes (1,N,N); e7=(V==7); center=ReduceMax(iotac*ReduceMax(e7,rows)); tip=ReduceMax(iotar*ReduceMax(e7,cols)).
- d=|iotac-center|; inrow=tip-iotar; tri=(d<=inrow). parity d2=d-2*floor(d/2); color=7+d2.
- Vout=tri*color; Vp1=(Vout+1)*IG; Cast uint8, Pad N->30, Equal vs [1..10]."""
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
ini(np.arange(10).astype(np.float32), F32, "w10"); ini(np.ones(10, np.float32), F32, "ones10")
ini(np.eye(30, dtype=np.float32)[:N], F32, "E")
ini(np.arange(N).reshape(1,1,N).astype(np.float16), F16, "iotac")
ini(np.arange(N).reshape(1,N,1).astype(np.float16), F16, "iotar")
ini(np.float16(7.0), F16, "seven"); ini(np.float16(0.5), F16, "half"); ini(np.float16(2.0), F16, "two"); ini(np.float16(1.0), F16, "one")
ini([1,1,N,N], I64, "shNN")
ini(np.arange(1,11).reshape(1,10,1,1).astype(np.uint8), U8, "palp1")
ini([0,0,0,0, 0,0,30-N,30-N], I64, "pad30")

n("Einsum", ["input","w10","E","E"], "Vf", [1,N,N], F32, equation="nkij,k,pi,qj->npq")
n("Einsum", ["input","ones10","E","E"], "IGf", [1,N,N], F32, equation="nkij,k,pi,qj->npq")
n("Cast", ["Vf"], "V", [1,N,N], F16, to=F16); n("Cast", ["IGf"], "IG", [1,N,N], F16, to=F16)
n("Equal", ["V","seven"], "e7_b", [1,N,N], BOOL); n("Cast", ["e7_b"], "e7", [1,N,N], F16, to=F16)
# center col, tip row
n("ReduceMax", ["e7"], "colhas", [1,1,N], F16, axes=[1], keepdims=1)
n("Mul", ["iotac","colhas"], "cidx", [1,1,N], F16); n("ReduceMax", ["cidx"], "center", [1,1,1], F16, axes=[2], keepdims=1)
n("ReduceMax", ["e7"], "rowhas", [1,N,1], F16, axes=[2], keepdims=1)
n("Mul", ["iotar","rowhas"], "ridx", [1,N,1], F16); n("ReduceMax", ["ridx"], "tip", [1,1,1], F16, axes=[1], keepdims=1)
# distance, triangle, parity color
n("Sub", ["iotac","center"], "dc0", [1,1,N], F16); n("Abs", ["dc0"], "d", [1,1,N], F16)
n("Sub", ["tip","iotar"], "inrow", [1,N,1], F16)
n("LessOrEqual", ["d","inrow"], "tri_b", [1,N,N], BOOL); n("Cast", ["tri_b"], "tri", [1,N,N], F16, to=F16)
n("Mul", ["d","half"], "dh", [1,1,N], F16); n("Floor", ["dh"], "dhf", [1,1,N], F16)
n("Mul", ["dhf","two"], "d2x", [1,1,N], F16); n("Sub", ["d","d2x"], "d2", [1,1,N], F16)   # parity 0/1
n("Add", ["d2","seven"], "color", [1,1,N], F16)   # 7 or 8
n("Mul", ["tri","color"], "Vout", [1,N,N], F16)
n("Add", ["Vout","one"], "Vp1a", [1,N,N], F16); n("Mul", ["Vp1a","IG"], "Vp1", [1,N,N], F16)
n("Reshape", ["Vp1","shNN"], "Vp1r", [1,1,N,N], F16)
n("Cast", ["Vp1r"], "Vu", [1,1,N,N], U8, to=U8)
n("Pad", ["Vu","pad30"], "padded", [1,1,30,30], U8)
n("Equal", ["padded","palp1"], "output", [1,10,30,30], BOOL)

g = H.make_graph(nodes, "t348", [H.make_tensor_value_info("input", F32, [1,10,30,30])],
                 [H.make_tensor_value_info("output", BOOL, [1,10,30,30])], inits, value_info=vinfo)
mdl = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(mdl)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task348_cone.onnx"; onnx.save(mdl, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task348.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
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
res = scorer.evaluate(mdl, d, run_examples=True)
print(f"cost={res['cost']} params={res['params']} memory={res['memory']} points={res['points']:.3f} ready={res['ready']}")
