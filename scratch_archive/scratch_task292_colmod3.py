"""task292: 3xW grid (W<=20) of a 4/0 lattice. Recolor a 4-cell -> 6 iff its (absolute) column
index % 3 == 0. Everything else unchanged. Verified 28/28 (train+test; no arc-gen).

Construction (value space, fixed 3 rows, variable W):
- V/IG planes cropped to (1,3,20). colmod3 = fixed (1,1,20) col-mask (1 if col%3==0).
- mask = (V==4)*colmod3; Vout = V + 2*mask (4->6). Vp1=(Vout+1)*IG (kill out-of-grid).
- Cast uint8, Pad (3,20)->(30,30), Equal vs [1..10]."""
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

R, W = 3, 23   # crop margin over observed max W=20 (no arc-gen); reject reverts harmlessly if exceeded
ini(np.arange(10).astype(np.float32), F32, "w10"); ini(np.ones(10, np.float32), F32, "ones10")
ini(np.eye(30, dtype=np.float32)[:R], F32, "Er")
ini(np.eye(30, dtype=np.float32)[:W], F32, "Ec")
cm = np.array([[1.0 if (c%3==0) else 0.0 for c in range(W)]], np.float16).reshape(1,1,W)
ini(cm, F16, "colmod3")
ini(np.float16(4.0), F16, "four"); ini(np.float16(2.0), F16, "two"); ini(np.float16(1.0), F16, "one")
ini([1,1,R,W], I64, "shRW")
ini(np.arange(1,11).reshape(1,10,1,1).astype(np.uint8), U8, "palp1")
ini([0,0,0,0, 0,0,30-R,30-W], I64, "pad30")

n("Einsum", ["input","w10","Er","Ec"], "Vf", [1,R,W], F32, equation="nkij,k,pi,qj->npq")
n("Einsum", ["input","ones10","Er","Ec"], "IGf", [1,R,W], F32, equation="nkij,k,pi,qj->npq")
n("Cast", ["Vf"], "V", [1,R,W], F16, to=F16); n("Cast", ["IGf"], "IG", [1,R,W], F16, to=F16)
n("Equal", ["V","four"], "m4_b", [1,R,W], BOOL); n("Cast", ["m4_b"], "m4", [1,R,W], F16, to=F16)
n("Mul", ["m4","colmod3"], "mask", [1,R,W], F16)
n("Mul", ["mask","two"], "add6", [1,R,W], F16)
n("Add", ["V","add6"], "Vout", [1,R,W], F16)
n("Add", ["Vout","one"], "Vp1a", [1,R,W], F16)
n("Mul", ["Vp1a","IG"], "Vp1", [1,R,W], F16)
n("Reshape", ["Vp1","shRW"], "Vp1r", [1,1,R,W], F16)
n("Cast", ["Vp1r"], "Vu", [1,1,R,W], U8, to=U8)
n("Pad", ["Vu","pad30"], "padded", [1,1,30,30], U8)
n("Equal", ["padded","palp1"], "output", [1,10,30,30], BOOL)

g = H.make_graph(nodes, "t292", [H.make_tensor_value_info("input", F32, [1,10,30,30])],
                 [H.make_tensor_value_info("output", BOOL, [1,10,30,30])], inits, value_info=vinfo)
mdl = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(mdl)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task292_colmod3.onnx"; onnx.save(mdl, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task292.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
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
