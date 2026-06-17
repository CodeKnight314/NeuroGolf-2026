"""task091 re-golf (was 19520 value-plane build): crop to the color-5 frame bbox, keeping the
border. Frame = a rectangle whose L/R vertical edges are runs of color 5, corners color 8, plus
color-8 noise scattered outside. Output = input[r0..r1, c0..c1] where
  c0=min col with a 5, c1=max col with a 5, r0=(min row with 5)-1, r1=(max row with 5)+1.
Build with the task029 ONE-HOT DIRECT-EXTRACT primitive: shift matrices SR/SC select the bbox
window, Einsum('nkrw,nar,nbw->nkab', input, SR, SC) writes the cropped one-hot straight to output
(free). Detection is just color-5 row/col sums (no plane materialized). Verified 266/266 exact-op sim."""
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

ini(np.eye(10)[5].astype(np.float32), F32, "oh5")              # color-5 channel selector (10,)
ini(np.arange(30).reshape(1, 30).astype(np.float32), F32, "iota1")   # (1,30) col/row index
ini(np.arange(30).reshape(1, 1, 30).astype(np.float32), F32, "iotar")# (1,1,30) input index r
ini(np.arange(30).reshape(1, 30).astype(np.float32), F32, "aidx")    # (1,30) output index a
ini(np.float32(1.0), F32, "one")
ini(np.float32(99.0), F32, "big")
ini([1, 1], I64, "sh11")
ini([1, 30, 1], I64, "sh1301")

# ---- color-5 row/col occupancy (counts straight from einsum, no plane) ----
n("Einsum", ["input", "oh5"], "rsum", [1, 30], F32, equation="nkrw,k->nr")   # 5s per row
n("Einsum", ["input", "oh5"], "csum", [1, 30], F32, equation="nkrw,k->nw")   # 5s per col
n("Min", ["rsum", "one"], "rocc", [1, 30], F32)
n("Min", ["csum", "one"], "cocc", [1, 30], F32)

# ---- frame bbox: c0/c1 = first/last col with a 5; r0=(first row5)-1, r1=(last row5)+1 ----
n("Mul", ["iota1", "rocc"], "ir", [1, 30], F32); n("ReduceMax", ["ir"], "r1raw", [1], F32, axes=[1], keepdims=0)
n("Mul", ["iota1", "cocc"], "ic", [1, 30], F32); n("ReduceMax", ["ic"], "c1", [1], F32, axes=[1], keepdims=0)
n("Sub", ["one", "rocc"], "rinv", [1, 30], F32); n("Mul", ["rinv", "big"], "rpush", [1, 30], F32)
n("Add", ["iota1", "rpush"], "rmsk", [1, 30], F32); n("ReduceMin", ["rmsk"], "r0raw", [1], F32, axes=[1], keepdims=0)
n("Sub", ["one", "cocc"], "cinv", [1, 30], F32); n("Mul", ["cinv", "big"], "cpush", [1, 30], F32)
n("Add", ["iota1", "cpush"], "cmsk", [1, 30], F32); n("ReduceMin", ["cmsk"], "c0", [1], F32, axes=[1], keepdims=0)
n("Add", ["r1raw", "one"], "r1", [1], F32); n("Sub", ["r0raw", "one"], "r0", [1], F32)
n("Add", ["r1", "one"], "r1p", [1], F32); n("Sub", ["r1p", "r0"], "Hb", [1], F32)   # Hb = r1-r0+1
n("Add", ["c1", "one"], "c1p", [1], F32); n("Sub", ["c1p", "c0"], "Wb", [1], F32)   # Wb = c1-c0+1

# ---- shift matrices: SR[a,r]=1 iff r==off+a (a<size else pushed out of range) ----
def shift(off, sz, nm):
    n("Reshape", [off, "sh11"], nm+"o", [1, 1], F32)
    n("GreaterOrEqual", ["aidx", sz], nm+"ge_b", [1, 30], BOOL); n("Cast", [nm+"ge_b"], nm+"ge", [1, 30], F32, to=F32)
    n("Mul", [nm+"ge", "big"], nm+"push", [1, 30], F32)
    n("Add", [nm+"o", "aidx"], nm+"oa", [1, 30], F32)
    n("Add", [nm+"oa", nm+"push"], nm+"t", [1, 30], F32)
    n("Reshape", [nm+"t", "sh1301"], nm+"t3", [1, 30, 1], F32)
    n("Equal", [nm+"t3", "iotar"], nm+"_b", [1, 30, 30], BOOL); n("Cast", [nm+"_b"], nm, [1, 30, 30], F32, to=F32)
    return nm
shift("r0", "Hb", "SR")
shift("c0", "Wb", "SC")

# ---- extract one-hot bbox window straight to output (free) ----
n("Einsum", ["input", "SR", "SC"], "output", [1, 10, 30, 30], F32, equation="nkrw,nar,nbw->nkab")

g = H.make_graph(nodes, "t091", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", F32, [1, 10, 30, 30])], inits, value_info=vinfo)
mdl = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(mdl)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task091_onehotcrop.onnx"; onnx.save(mdl, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task091.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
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
    elif len(bad) < 6: bad.append((i, exp.shape))
print(f"ORT exact: {ok}/{len(ex)}  fails {bad}")
res = scorer.evaluate(mdl, d, run_examples=True)
print(f"cost={res['cost']} params={res['params']} memory={res['memory']} points={res['points']:.3f} ready={res['ready']}")
