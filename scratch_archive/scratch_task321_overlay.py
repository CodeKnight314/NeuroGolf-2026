"""task321: fixed 4x14 -> 4x4. Three 4x4 panels at cols 0-3 / 5-8 / 10-13 (separated by color-2
columns 4 and 9). Output = first-NONZERO overlay (priority panel1 > panel2 > panel3): out[i,j] =
P1[i,j] if !=0 else P2[i,j] if !=0 else P3[i,j].  RULE verified 267/267.

Construction (value space; panels are tiny 4x4 so only the pad costs; uint8 pad halves it):
- extract 3 value panels Va,Vb,Vc = Einsum('nkij,ck,pi,qj->ncpq', input, arange10, SR4, SCp) at the
  3 column groups (channel-contracted -> each cell holds its color value), (1,1,4,4) each.
- overlay: inner = Vb + (Vb==0)*Vc ; Vout = Va + (Va==0)*inner  (f16, first-nonzero).
- re-one-hot: Vout+1 (bg 0 -> 1), Cast uint8, Pad (1,1,4,4)->(1,1,30,30) uint8 (900B, half of f16),
  Equal vs palette+1 = [1..10] -> output (free pad-to-output)."""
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

ini(np.arange(10).reshape(1,10).astype(np.float32), F32, "w10")     # value weights, c=1
# FIXED selection matrices as INITIALIZERS (params, not memory): rows/cols are constant (input 4x14)
E = np.eye(30, dtype=np.float32)
ini(E[0:4],  F32, "E03")    # rows 0-3 / panel1 cols 0-3
ini(E[5:9],  F32, "E58")    # panel2 cols 5-8
ini(E[10:14],F32, "EAD")    # panel3 cols 10-13
ini(np.float16(0.0), F16, "z16"); ini(np.float16(1.0), F16, "one16")
ini(np.arange(1,11).reshape(1,10,1,1).astype(np.uint8), U8, "palp1")
ini([0,0,0,0, 0,0,26,26], I64, "pad30")

def panel(csel, tag):
    n("Einsum", ["input","w10","E03", csel], f"V{tag}", [1,1,4,4], F32, equation="nkij,ck,pi,qj->ncpq")
    n("Cast", [f"V{tag}"], f"V{tag}h", [1,1,4,4], F16, to=F16)
    return f"V{tag}h"
Va = panel("E03","A"); Vb = panel("E58","B"); Vc = panel("EAD","C")

# first-nonzero overlay
n("Equal", [Vb,"z16"], "zb2", [1,1,4,4], BOOL); n("Cast", ["zb2"], "zf2", [1,1,4,4], F16, to=F16)
n("Mul", ["zf2", Vc], "t2", [1,1,4,4], F16); n("Add", [Vb,"t2"], "inner", [1,1,4,4], F16)
n("Equal", [Va,"z16"], "zb1", [1,1,4,4], BOOL); n("Cast", ["zb1"], "zf1", [1,1,4,4], F16, to=F16)
n("Mul", ["zf1","inner"], "t1", [1,1,4,4], F16); n("Add", [Va,"t1"], "Vout", [1,1,4,4], F16)

n("Add", ["Vout","one16"], "Vp1", [1,1,4,4], F16)
n("Cast", ["Vp1"], "Vp1u", [1,1,4,4], U8, to=U8)
n("Pad", ["Vp1u","pad30"], "padded", [1,1,30,30], U8)
n("Equal", ["padded","palp1"], "output", [1,10,30,30], BOOL)

g = H.make_graph(nodes, "t321", [H.make_tensor_value_info("input", F32, [1,10,30,30])],
                 [H.make_tensor_value_info("output", BOOL, [1,10,30,30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task321_overlay.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task321.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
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
