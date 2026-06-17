"""task059: fixed 11x11, separators (color 5) at rows/cols 3 & 7 -> 3x3 grid of 3x3 cells. One marker
color C (nonzero, !=5) scattered. Output: keep separators; fill EVERY cell whose marker-count == the
global max entirely with C; clear everything else. Verified 266/266 (ties fill multiple cells).

Construction (value space, fixed grid):
- V value plane; sep=(V==5); C=ReduceMax(V*(1-sep)) (the single non-5 nonzero color); mc=(V==C).
- cnt = Einsum('nrc,br,Bc->nbB', mc, BR, BC) per-cell counts (BR/BC=fixed (3,11) band-membership,
  separators excluded). maxc=ReduceMax(cnt); fillcell=Equal(cnt,maxc).
- fillexp = Einsum('nbB,br,Bc->nrc', fillcell, BR, BC) expands the chosen cells back to 11x11.
- Vout = 5*sep + C*fillexp; Vp1=Vout+1, Cast uint8, Pad 11->30, Equal vs [1..10]."""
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

M = 11
ini(np.arange(10).astype(np.float32), F32, "w10")
ini(np.eye(30, dtype=np.float32)[:M], F32, "E")
BR = np.zeros((3,M), np.float16)
for bi,band in enumerate([[0,1,2],[4,5,6],[8,9,10]]):
    for r in band: BR[bi,r]=1
ini(BR, F16, "BR")               # band membership rows (separators 3,7 excluded)
ini(BR, F16, "BC")               # same for cols (symmetric)
ini(np.float16(5.0), F16, "five"); ini(np.float16(1.0), F16, "one")
ini([1,1,M,M], I64, "shMM")
ini(np.arange(1,11).reshape(1,10,1,1).astype(np.uint8), U8, "palp1")
ini([0,0,0,0, 0,0,30-M,30-M], I64, "pad30")

n("Einsum", ["input","w10","E","E"], "Vf", [1,M,M], F32, equation="nkij,k,pi,qj->npq")
n("Cast", ["Vf"], "V", [1,M,M], F16, to=F16)
n("Equal", ["V","five"], "sep_b", [1,M,M], BOOL); n("Cast", ["sep_b"], "sep", [1,M,M], F16, to=F16)
n("Sub", ["one","sep"], "nsep", [1,M,M], F16); n("Mul", ["V","nsep"], "vnon5", [1,M,M], F16)
n("ReduceMax", ["vnon5"], "C", [1,1,1], F16, axes=[1,2], keepdims=1)
n("Equal", ["V","C"], "mc_b", [1,M,M], BOOL); n("Cast", ["mc_b"], "mc", [1,M,M], F16, to=F16)
n("Einsum", ["mc","BR","BC"], "cnt", [1,3,3], F16, equation="nrc,br,Bc->nbB")
n("ReduceMax", ["cnt"], "maxc", [1,1,1], F16, axes=[1,2], keepdims=1)
n("Equal", ["cnt","maxc"], "fc_b", [1,3,3], BOOL); n("Cast", ["fc_b"], "fc", [1,3,3], F16, to=F16)
n("Einsum", ["fc","BR","BC"], "fillexp", [1,M,M], F16, equation="nbB,br,Bc->nrc")
n("Mul", ["sep","five"], "sep5", [1,M,M], F16)
n("Mul", ["fillexp","C"], "cf", [1,M,M], F16)
n("Add", ["sep5","cf"], "Vout", [1,M,M], F16)
n("Add", ["Vout","one"], "Vp1", [1,M,M], F16)
n("Reshape", ["Vp1","shMM"], "Vp1r", [1,1,M,M], F16)
n("Cast", ["Vp1r"], "Vu", [1,1,M,M], U8, to=U8)
n("Pad", ["Vu","pad30"], "padded", [1,1,30,30], U8)
n("Equal", ["padded","palp1"], "output", [1,10,30,30], BOOL)

g = H.make_graph(nodes, "t059", [H.make_tensor_value_info("input", F32, [1,10,30,30])],
                 [H.make_tensor_value_info("output", BOOL, [1,10,30,30])], inits, value_info=vinfo)
mdl = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(mdl)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task059_maxcell.onnx"; onnx.save(mdl, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task059.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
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
