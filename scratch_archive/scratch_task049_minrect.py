"""task049: grid has several solid monochrome rectangles (+ some notched shapes) on 0 bg.
Output = the color with the FEWEST cells, drawn as a solid block at the ORIGIN sized to its bbox.
(min-count nonzero color -> solid (bh x bw) block; verified 268/268, no ties, min region always solid.)

Cheap build: detection in f16 (per-color row/col occupancy -> #occ rows/cols = bh,bw since the min
region is solid; total count for the argmin). Output is a pure OUTER PRODUCT of three 0/1 vectors
written straight to "output" (free): output = Einsum('nk,nr,nc->nkrc', selmask, rowmask, colmask),
selmask = the min color, rowmask = rows<bh, colmask = cols<bw. No (1,30,30) intermediate at all."""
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

ini(np.float16(1.0), F16, "one")
ini(np.float16(0.0), F16, "zero16")
ini(np.float16(99.0), F16, "big16")
ini(np.arange(30).reshape(1, 30).astype(np.float16), F16, "iota1")          # (1,30) for rows<bh masks
ini(np.array([0] + [1]*9, np.float16), F16, "colmask0")                     # exclude color 0 (10,)
ini(np.array([99] + [0]*9, np.float16), F16, "excl0")                       # push ch0 out of argmin (10,)
ini([2], I64, "ax2")
ini([1, 1], I64, "sh11")

# ---- per-color row/col occupancy + total count (f16; small ints exact) ----
n("Einsum", ["input"], "rcF", [1, 10, 30], F32, equation="nkrw->nkr"); n("Cast", ["rcF"], "rc", [1, 10, 30], F16, to=F16)
n("Einsum", ["input"], "ccF", [1, 10, 30], F32, equation="nkrw->nkw"); n("Cast", ["ccF"], "cc", [1, 10, 30], F16, to=F16)
n("Einsum", ["input"], "cntF", [1, 10], F32, equation="nkrw->nk"); n("Cast", ["cntF"], "cnt", [1, 10], F16, to=F16)
n("Min", ["rc", "one"], "ro", [1, 10, 30], F16); n("ReduceSum", ["ro", "ax2"], "Hocc", [1, 10], F16, keepdims=0)
n("Min", ["cc", "one"], "co", [1, 10, 30], F16); n("ReduceSum", ["co", "ax2"], "Wocc", [1, 10], F16, keepdims=0)

# ---- min nonzero count color (push absent colors and ch0 out of the argmin) ----
n("Equal", ["cnt", "zero16"], "eq0_b", [1, 10], BOOL); n("Cast", ["eq0_b"], "eq0", [1, 10], F16, to=F16)
n("Mul", ["eq0", "big16"], "zp", [1, 10], F16)
n("Add", ["cnt", "zp"], "cadj", [1, 10], F16)
n("Add", ["cadj", "excl0"], "cntpos", [1, 10], F16)
n("ReduceMin", ["cntpos"], "minc", [1, 1], F16, axes=[1], keepdims=1)
n("Equal", ["cnt", "minc"], "sel_b", [1, 10], BOOL); n("Cast", ["sel_b"], "sel", [1, 10], F16, to=F16)
n("Mul", ["sel", "colmask0"], "selmask", [1, 10], F16)                      # unique min color

# ---- dims of the selected color (#occ == bbox since the min region is solid) ----
n("Einsum", ["selmask", "Hocc"], "bhs", [1], F16, equation="nk,nk->n"); n("Reshape", ["bhs", "sh11"], "bhs1", [1, 1], F16)
n("Einsum", ["selmask", "Wocc"], "bws", [1], F16, equation="nk,nk->n"); n("Reshape", ["bws", "sh11"], "bws1", [1, 1], F16)
n("Less", ["iota1", "bhs1"], "rm_b", [1, 30], BOOL); n("Cast", ["rm_b"], "rf", [1, 30], F32, to=F32)   # rows 0..bh-1
n("Less", ["iota1", "bws1"], "cm_b", [1, 30], BOOL); n("Cast", ["cm_b"], "cf", [1, 30], F32, to=F32)   # cols 0..bw-1
n("Cast", ["selmask"], "sf", [1, 10], F32, to=F32)

# ---- output = solid block at origin = outer product (selmask)(rowmask)(colmask) -> output (free) ----
n("Einsum", ["sf", "rf", "cf"], "output", [1, 10, 30, 30], F32, equation="nk,nr,nc->nkrc")

g = H.make_graph(nodes, "t049", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", F32, [1, 10, 30, 30])], inits, value_info=vinfo)
mdl = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(mdl)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task049_minrect.onnx"; onnx.save(mdl, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task049.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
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
