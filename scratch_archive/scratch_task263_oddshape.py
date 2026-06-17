"""task263: input is N copies (N in 3..5) of one 3x3 binary shape, each in a distinct color,
arranged in a line (horizontal 3x3N or vertical 3Nx3). Exactly ONE block has a DIFFERENT mask
(odd-one-out). Output = that odd 3x3 block (its color + pattern). Verified 267/267 in numpy.

Construction (value space, reduction -> output is 3x3):
- Extract up to 5 blocks for BOTH orientations via one Einsum each (crop+gather+colormap fused):
    Bh = Einsum('ncrw,c,ir,Kjw->nKij', input, colorval, E3, G53)   # horizontal: block K cols [3K,3K+3)
    Bv = Einsum('ncrw,c,Kir,jw->nKij', input, colorval, G53, E3)   # vertical:   block K rows [3K,3K+3)
  E3=eye(30)[:3], G53[K,a,x]=1 iff x==3K+a. Wrong orientation captures only 1 real block,
  so ishoriz = (total nonzero cells in Bh) > (in Bv) -- no extent detection needed.
- B = ishoriz*Bh + (1-ishoriz)*Bv. mask=(B>0). real block = block with any content.
- majority mask per cell (over real blocks): maj = 2*sum_k mask > countreal.
- odd = block with max L1 distance to maj (commons have dist 0, empties masked out).
- Vout = the odd block; re-onehot: +1, uint8, Pad 3->30, Equal vs [1..10]."""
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

# ---- initializers ----
ini(np.arange(10).astype(np.float32), F32, "colorval")          # channel -> color value
ini(np.eye(30, dtype=np.float32)[:3], F32, "E3")                # (3,30) crop/select 0..2
G53 = np.zeros((5, 3, 30), np.float32)                           # [K,a,x]=1 iff x==3K+a
for K in range(5):
    for a in range(3):
        G53[K, a, 3*K + a] = 1.0
ini(G53, F32, "G53")
ini(np.float16(2.0), F16, "two"); ini(np.float16(0.5), F16, "half")
ini(np.array([2,3], np.int64), I64, "ax23"); ini(np.array([1], np.int64), I64, "ax1")
ini([1,1,3,3], I64, "sh1133")
ini(np.arange(10).reshape(1,10,1,1).astype(np.float16), F16, "palf")
ini([0,0,0,0, 0,0,27,27], I64, "pad30")

# ---- extract blocks for both orientations ----
n("Einsum", ["input","colorval","E3","G53"], "Bhf", [1,5,3,3], F32, equation="ncrw,c,ir,Kjw->nKij")
n("Einsum", ["input","colorval","G53","E3"], "Bvf", [1,5,3,3], F32, equation="ncrw,c,Kir,jw->nKij")
n("Cast", ["Bhf"], "Bh", [1,5,3,3], F16, to=F16); n("Cast", ["Bvf"], "Bv", [1,5,3,3], F16, to=F16)

# orientation from input scan: vertical -> content in rows>=3; horizontal -> content in cols>=3
m3 = np.zeros(30, np.float32); m3[3:] = 1.0; ini(m3, F32, "m3")
n("Einsum", ["input","m3"], "r3", [1], F32, equation="ncrw,r->n")
n("Einsum", ["input","m3"], "c3", [1], F32, equation="ncrw,w->n")
n("Greater", ["c3","r3"], "ishoriz_b", [1], BOOL); n("Cast", ["ishoriz_b"], "ishoriz", [1], F16, to=F16)
ini([1,1,1,1], I64, "sh1111")
n("Reshape", ["ishoriz","sh1111"], "ih4", [1,1,1,1], F16)
n("Sub", ["Bh","Bv"], "dB", [1,5,3,3], F16); n("Mul", ["dB","ih4"], "dBs", [1,5,3,3], F16)
n("Add", ["Bv","dBs"], "B", [1,5,3,3], F16)

# masks + majority
n("Greater", ["B","half"], "mask_b", [1,5,3,3], BOOL); n("Cast", ["mask_b"], "mask", [1,5,3,3], F16, to=F16)
n("ReduceSum", ["mask","ax1"], "sumcell", [1,1,3,3], F16, keepdims=1)   # (1,1,3,3)
n("ReduceSum", ["mask","ax23"], "bcc", [1,5,1,1], F16, keepdims=1)      # block cell count (1,5,1,1)
n("Greater", ["bcc","half"], "realf_b", [1,5,1,1], BOOL); n("Cast", ["realf_b"], "realf", [1,5,1,1], F16, to=F16)
n("ReduceSum", ["realf","ax1"], "countreal", [1,1,1,1], F16, keepdims=1)
n("Mul", ["sumcell","two"], "sum2", [1,1,3,3], F16)
n("Greater", ["sum2","countreal"], "maj_b", [1,1,3,3], BOOL); n("Cast", ["maj_b"], "maj", [1,1,3,3], F16, to=F16)

# odd block = max L1 distance to majority; L1 = |mask|+|maj|-2*(mask.maj) avoids (1,5,3,3) diff/abs
n("ReduceSum", ["maj","ax23"], "summaj", [1,1,1,1], F16, keepdims=1)
n("Mul", ["mask","maj"], "mm", [1,5,3,3], F16)
n("ReduceSum", ["mm","ax23"], "mmsum", [1,5,1,1], F16, keepdims=1)
n("Add", ["bcc","summaj"], "tmp", [1,5,1,1], F16)
n("Mul", ["mmsum","two"], "twomm", [1,5,1,1], F16)
n("Sub", ["tmp","twomm"], "dist", [1,5,1,1], F16)
n("Mul", ["dist","realf"], "scores", [1,5,1,1], F16)
n("ReduceMax", ["scores"], "maxs", [1,1,1,1], F16, axes=[1], keepdims=1)
n("Equal", ["scores","maxs"], "oddoh_b", [1,5,1,1], BOOL); n("Cast", ["oddoh_b"], "oddoh", [1,5,1,1], F16, to=F16)
# select odd block via einsum
ini([1,5], I64, "sh15"); n("Reshape", ["oddoh","sh15"], "oddoh2", [1,5], F16)
n("Einsum", ["B","oddoh2"], "Vout", [1,3,3], F16, equation="nKij,nK->nij")

# re-onehot in (1,10,3,3) and Pad straight to output (reduction: Pad of one-hot is FREE)
n("Reshape", ["Vout","sh1133"], "Voutr", [1,1,3,3], F16)
n("Equal", ["Voutr","palf"], "Voh_b", [1,10,3,3], BOOL)
n("Pad", ["Voh_b","pad30"], "output", [1,10,30,30], BOOL)

g = H.make_graph(nodes, "t263", [H.make_tensor_value_info("input", F32, [1,10,30,30])],
                 [H.make_tensor_value_info("output", BOOL, [1,10,30,30])], inits, value_info=vinfo)
mdl = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(mdl)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task263_oddshape.onnx"; onnx.save(mdl, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task263.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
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
    elif len(bad) < 6: bad.append(i)
print(f"ORT exact: {ok}/{len(ex)}  fails {bad}")
res = scorer.evaluate(mdl, d, run_examples=True)
print(f"cost={res['cost']} params={res['params']} memory={res['memory']} points={res['points']:.3f} ready={res['ready']}")
