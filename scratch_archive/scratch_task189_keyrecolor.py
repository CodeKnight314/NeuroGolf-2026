"""task189: 9x9 input has an all-8 cross (one full row R in {2,6}, one full col C in {2,6}) splitting
it into a 6x6 monochrome SHAPE (color 3) in one corner and a 2x2 multicolor KEY in the opposite
corner (the other two quadrants are empty). Output 6x6 = the shape mask recolored per 3x3 quadrant
by the key: output[i,j] = (shape[i,j]!=0) * key[i//3, j//3]. Verified 266/266.

Construction (value space, REDUCTION 9->6, Pad one-hot to output = free):
- V (1,9,9) value plane via Einsum. shapemask=(V==3).
- cross row = the row whose ReduceMin over cols == 8 (only the all-8 row); R=sum(iota*cross_row); C sim.
- shape corner start rs=3 if R==2 else 0; key corner start kr=0 if R==2 else 7 (cols analogous).
- move shape to origin with shift-matrices SR[i,r]=Equal(r,i+rs): shape_out=SR @ shapemask @ SC^T.
- key=KR @ V @ KC^T (2x2). keyup[i,j]=key[i//3,j//3] via U3(6,2). Vout=shape_out*keyup."""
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
ini(np.arange(10).astype(np.float32), F32, "colorval")
ini(np.eye(30, dtype=np.float32)[:9], F32, "E9")
ini(np.arange(9).reshape(1,9).astype(np.float16), F16, "iota9")        # for R/C
ini(np.arange(9).reshape(1,1,9).astype(np.float16), F16, "iota9c")     # for shift compares
ini(np.arange(6).reshape(1,6,1).astype(np.float16), F16, "iota6")
ini(np.arange(2).reshape(1,2,1).astype(np.float16), F16, "iota2")
U3 = np.zeros((6,2), np.float16)                                        # U3[i,a]=1 iff a==i//3
for i in range(6): U3[i, i//3] = 1.0
ini(U3, F16, "U3")
ini(np.arange(10).reshape(1,10,1,1).astype(np.float16), F16, "palf")
for nm,v in [("three",3.0),("two",2.0),("eight",8.0),("seven",7.0),("one",1.0)]:
    ini(np.float16(v), F16, nm)
ini([1,1,1], I64, "sh111"); ini([1,1,6,6], I64, "sh1166")
ini([0,0,0,0, 0,0,24,24], I64, "pad30")

# ---- value plane + shape mask ----
n("Einsum", ["input","colorval","E9","E9"], "Vf", [1,9,9], F32, equation="ncrw,c,pr,qw->npq")
n("Cast", ["Vf"], "V", [1,9,9], F16, to=F16)
n("Equal", ["V","three"], "shm_b", [1,9,9], BOOL); n("Cast", ["shm_b"], "shapemask", [1,9,9], F16, to=F16)

# ---- locate cross (all-8 row/col) ----
n("ReduceMin", ["V"], "rowmin", [1,9], F16, axes=[2], keepdims=0)
n("ReduceMin", ["V"], "colmin", [1,9], F16, axes=[1], keepdims=0)
n("Equal", ["rowmin","eight"], "cr_b", [1,9], BOOL); n("Cast", ["cr_b"], "cross_row", [1,9], F16, to=F16)
n("Equal", ["colmin","eight"], "cc_b", [1,9], BOOL); n("Cast", ["cc_b"], "cross_col", [1,9], F16, to=F16)
n("Mul", ["iota9","cross_row"], "Rp", [1,9], F16); n("ReduceSum", ["Rp","ax1"], "R", [1,1], F16, keepdims=1)
n("Mul", ["iota9","cross_col"], "Cp", [1,9], F16); n("ReduceSum", ["Cp","ax1"], "C", [1,1], F16, keepdims=1)

# ---- corner offsets ----
ini(np.array([1], np.int64), I64, "ax1")
n("Equal", ["R","two"], "e2r_b", [1,1], BOOL); n("Cast", ["e2r_b"], "e2r", [1,1], F16, to=F16)
n("Equal", ["C","two"], "e2c_b", [1,1], BOOL); n("Cast", ["e2c_b"], "e2c", [1,1], F16, to=F16)
n("Mul", ["e2r","three"], "rs", [1,1], F16); n("Mul", ["e2c","three"], "cs", [1,1], F16)
n("Sub", ["one","e2r"], "ne2r", [1,1], F16); n("Mul", ["ne2r","seven"], "kr", [1,1], F16)
n("Sub", ["one","e2c"], "ne2c", [1,1], F16); n("Mul", ["ne2c","seven"], "kc", [1,1], F16)
n("Reshape", ["rs","sh111"], "rs1", [1,1,1], F16); n("Reshape", ["cs","sh111"], "cs1", [1,1,1], F16)
n("Reshape", ["kr","sh111"], "kr1", [1,1,1], F16); n("Reshape", ["kc","sh111"], "kc1", [1,1,1], F16)

# ---- shift matrices ----
n("Add", ["iota6","rs1"], "ish", [1,6,1], F16); n("Equal", ["iota9c","ish"], "SR_b", [1,6,9], BOOL); n("Cast", ["SR_b"], "SR", [1,6,9], F16, to=F16)
n("Add", ["iota6","cs1"], "jsh", [1,6,1], F16); n("Equal", ["iota9c","jsh"], "SC_b", [1,6,9], BOOL); n("Cast", ["SC_b"], "SC", [1,6,9], F16, to=F16)
n("Add", ["iota2","kr1"], "ash", [1,2,1], F16); n("Equal", ["iota9c","ash"], "KR_b", [1,2,9], BOOL); n("Cast", ["KR_b"], "KR", [1,2,9], F16, to=F16)
n("Add", ["iota2","kc1"], "bsh", [1,2,1], F16); n("Equal", ["iota9c","bsh"], "KC_b", [1,2,9], BOOL); n("Cast", ["KC_b"], "KC", [1,2,9], F16, to=F16)

# ---- move shape to origin; extract key; upsample key; recolor ----
n("Einsum", ["SR","shapemask","SC"], "shape_out", [1,6,6], F16, equation="nir,nrc,njc->nij")
n("Einsum", ["KR","V","KC"], "key", [1,2,2], F16, equation="nar,nrc,nbc->nab")
n("Einsum", ["U3","key","U3"], "keyup", [1,6,6], F16, equation="ia,nab,jb->nij")
n("Mul", ["shape_out","keyup"], "Vout", [1,6,6], F16)

# ---- re-onehot + Pad to output ----
n("Reshape", ["Vout","sh1166"], "Voutr", [1,1,6,6], F16)
n("Equal", ["Voutr","palf"], "Voh_b", [1,10,6,6], BOOL)
n("Pad", ["Voh_b","pad30"], "output", [1,10,30,30], BOOL)

g = H.make_graph(nodes, "t189", [H.make_tensor_value_info("input", F32, [1,10,30,30])],
                 [H.make_tensor_value_info("output", BOOL, [1,10,30,30])], inits, value_info=vinfo)
mdl = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(mdl)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task189_keyrecolor.onnx"; onnx.save(mdl, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task189.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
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
