"""task109: 4-fold symmetrize about a center separator cross. N odd (7..13). Separator color S = full
center row m AND col m (m=(N-1)/2); ONE quadrant holds a shape (color != S). Output (N-1)x(N-1) =
separators removed, shape recolored to S, 4-fold mirrored. Verified 266/266.

Construction (compaction matrix + reversal-matrix symmetrize, all keyed on detected m):
- V/IG planes; N=ReduceSum(ReduceMax(IG)); m=(N-1)/2; S=V[m,m].
- M = (V>0) & (r!=m) & (c!=m)  (shape mask, separators excluded).
- compact: Srow[a,r]=Equal(r, a+(a>=m)); Mc = Srow@M@Srow^T  (removes row m & col m).
- symmetrize: rev[a,b]=Equal(b, 2m-1-a); Sym = (Mc | rev@Mc | Mc@rev^T | rev@Mc@rev^T).
- region=(r<2m)&(c<2m); Vp1=(S*Sym+1)*region; uint8, Pad 13->30, Equal vs [1..10]."""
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

M = 13
ini(np.arange(10).astype(np.float32), F32, "w10"); ini(np.ones(10, np.float32), F32, "ones10")
ini(np.eye(30, dtype=np.float32)[:M], F32, "E")
ini(np.arange(M).reshape(M,1).astype(np.float16), F16, "iA")    # (M,1) for matrix a-index
ini(np.arange(M).reshape(1,M).astype(np.float16), F16, "iR")    # (1,M) for matrix r-index
ini(np.arange(M).reshape(1,M,1).astype(np.float16), F16, "irB") # (1,M,1) plane row
ini(np.arange(M).reshape(1,1,M).astype(np.float16), F16, "icB") # (1,1,M) plane col
ini(np.float16(0.5), F16, "half"); ini(np.float16(1.0), F16, "one"); ini(np.float16(2.0), F16, "two")
ini([2], I64, "ax2"); ini([1,2], I64, "ax12"); ini([1,1], I64, "sh11"); ini([1,1,M,M], I64, "shMM")
ini(np.arange(1,11).reshape(1,10,1,1).astype(np.uint8), U8, "palp1")
ini([0,0,0,0, 0,0,30-M,30-M], I64, "pad30")

n("Einsum", ["input","w10","E","E"], "Vf", [1,M,M], F32, equation="nkij,k,pi,qj->npq")
n("Einsum", ["input","ones10","E","E"], "IGf", [1,M,M], F32, equation="nkij,k,pi,qj->npq")
n("Cast", ["Vf"], "V", [1,M,M], F16, to=F16); n("Cast", ["IGf"], "IG", [1,M,M], F16, to=F16)

# detect N, m
n("ReduceMax", ["IG"], "colpres", [1,1,M], F16, axes=[1], keepdims=1)
n("ReduceSum", ["colpres","ax2"], "Nn", [1,1,1], F16, keepdims=1)
n("Sub", ["Nn","one"], "Nm1", [1,1,1], F16); n("Mul", ["Nm1","half"], "m3", [1,1,1], F16)
n("Reshape", ["m3","sh11"], "m2", [1,1], F16)
n("Mul", ["m3","two"], "twom", [1,1,1], F16)            # 2m for region

# S = V[m,m]
n("Equal", ["irB","m3"], "rowm_b", [1,M,1], BOOL); n("Cast", ["rowm_b"], "rowm", [1,M,1], F16, to=F16)
n("Equal", ["icB","m3"], "colm_b", [1,1,M], BOOL); n("Cast", ["colm_b"], "colm", [1,1,M], F16, to=F16)
n("Mul", ["rowm","colm"], "Smask", [1,M,M], F16)
n("Mul", ["V","Smask"], "VS", [1,M,M], F16); n("ReduceSum", ["VS","ax12"], "S", [1,1,1], F16, keepdims=1)

# shape mask M = (V>0) & off-row-m & off-col-m
n("Greater", ["V","half"], "nz_b", [1,M,M], BOOL); n("Cast", ["nz_b"], "nz", [1,M,M], F16, to=F16)
n("Sub", ["one","rowm"], "offr", [1,M,1], F16); n("Sub", ["one","colm"], "offc", [1,1,M], F16)
n("Mul", ["nz","offr"], "Ma", [1,M,M], F16); n("Mul", ["Ma","offc"], "Msh", [1,M,M], F16)

# compaction matrix Srow[a,r] = Equal(r, a + (a>=m))
n("GreaterOrEqual", ["iA","m2"], "step_b", [M,1], BOOL); n("Cast", ["step_b"], "step", [M,1], F16, to=F16)
n("Add", ["iA","step"], "tgt", [M,1], F16)
n("Equal", ["iR","tgt"], "Srow_b", [M,M], BOOL); n("Cast", ["Srow_b"], "Srow", [M,M], F16, to=F16)
n("Einsum", ["Srow","Msh","Srow"], "Mc", [1,M,M], F16, equation="ar,nrc,bc->nab")

# reversal rev[a,b] = Equal(b, 2m-1-a)
n("Mul", ["iA","two"], "iA2", [M,1], F16)  # not used; keep simple below
n("Add", ["m2","m2"], "twom2", [1,1], F16); n("Sub", ["twom2","one"], "m2m1", [1,1], F16)
n("Sub", ["m2m1","iA"], "revtgt", [M,1], F16)
n("Equal", ["iR","revtgt"], "rev_b", [M,M], BOOL); n("Cast", ["rev_b"], "rev", [M,M], F16, to=F16)

n("Einsum", ["rev","Mc"], "RMc", [1,M,M], F16, equation="ar,nrc->nac")
n("Einsum", ["Mc","rev"], "McR", [1,M,M], F16, equation="nrc,bc->nrb")
n("Einsum", ["rev","Mc","rev"], "RMcR", [1,M,M], F16, equation="ar,nrc,bc->nab")
n("Add", ["Mc","RMc"], "s1", [1,M,M], F16); n("Add", ["McR","RMcR"], "s2", [1,M,M], F16)
n("Add", ["s1","s2"], "ssum", [1,M,M], F16)
n("Greater", ["ssum","half"], "Sym_b", [1,M,M], BOOL); n("Cast", ["Sym_b"], "Sym", [1,M,M], F16, to=F16)

# region = (r<2m)&(c<2m); Vp1 = (S*Sym+1)*region
n("Less", ["irB","twom"], "ltr_b", [1,M,1], BOOL); n("Cast", ["ltr_b"], "ltr", [1,M,1], F16, to=F16)
n("Less", ["icB","twom"], "ltc_b", [1,1,M], BOOL); n("Cast", ["ltc_b"], "ltc", [1,1,M], F16, to=F16)
n("Mul", ["ltr","ltc"], "region", [1,M,M], F16)
n("Mul", ["S","Sym"], "Vv", [1,M,M], F16); n("Add", ["Vv","one"], "Vp1a", [1,M,M], F16)
n("Mul", ["Vp1a","region"], "Vp1", [1,M,M], F16)
n("Reshape", ["Vp1","shMM"], "Vp1r", [1,1,M,M], F16)
n("Cast", ["Vp1r"], "Vu", [1,1,M,M], U8, to=U8)
n("Pad", ["Vu","pad30"], "padded", [1,1,30,30], U8)
n("Equal", ["padded","palp1"], "output", [1,10,30,30], BOOL)

g = H.make_graph(nodes, "t109", [H.make_tensor_value_info("input", F32, [1,10,30,30])],
                 [H.make_tensor_value_info("output", BOOL, [1,10,30,30])], inits, value_info=vinfo)
mdl = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(mdl)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task109_symm.onnx"; onnx.save(mdl, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task109.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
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
