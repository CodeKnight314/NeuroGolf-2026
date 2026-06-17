"""task029: input has a rectangle drawn in a marker color (a hollow box, marker only on the
frame, never inside or outside). Output = the box INTERIOR content, placed at origin.
Marker detect (266/266, unique): the nonzero color c whose fullest row count == #occupied cols
and fullest col count == #occupied rows, with bbox >= 3x3 (i.e. a solid frame). Extract the
interior input[r0+1:r1, c0+1:c1] to origin via shift-matrix crop (out-of-range rows/cols -> 0),
value+1 plane so out-of-grid re-onehots to all-zero. Verified 266/266 in exact-op numpy sim."""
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

# ---- constants (detection in f16: all values are small integers, exact in f16) ----
ini(np.arange(30).reshape(1, 1, 30).astype(np.float16), F16, "iota3")   # for iota*occ (broadcast over k)
ini(np.float16(1.0), F16, "one")
ini(np.float16(2.5), F16, "two5")
ini(np.float32(99.0), F32, "big")
ini(np.float32(2.0), F32, "two")
ini(np.array([0] + [1]*9, np.float16), F16, "colmask0")        # exclude color 0  -> (10,)
ini(np.arange(30).reshape(1, 30).astype(np.float32), F32, "aidx")     # output index a (1,30)
ini(np.arange(30).reshape(1, 1, 30).astype(np.float32), F32, "iotar") # input index r (1,1,30)
ini([2], I64, "ax2")
ini([1, 1], I64, "sh11")
ini([1, 30, 1], I64, "sh1301")

# ---- per-color row/col counts (cast to f16 for the small derived planes) ----
n("Einsum", ["input"], "rcF", [1, 10, 30], F32, equation="nkrw->nkr"); n("Cast", ["rcF"], "rc", [1, 10, 30], F16, to=F16)
n("Einsum", ["input"], "ccF", [1, 10, 30], F32, equation="nkrw->nkw"); n("Cast", ["ccF"], "cc", [1, 10, 30], F16, to=F16)
n("Min", ["rc", "one"], "ro", [1, 10, 30], F16)                        # row occupancy
n("Min", ["cc", "one"], "co", [1, 10, 30], F16)
n("ReduceSum", ["ro", "ax2"], "Hocc", [1, 10], F16, keepdims=0)        # # occupied rows = bbox H
n("ReduceSum", ["co", "ax2"], "Wocc", [1, 10], F16, keepdims=0)        # bbox W
n("ReduceMax", ["rc"], "maxrow", [1, 10], F16, axes=[2], keepdims=0)
n("ReduceMax", ["cc"], "maxcol", [1, 10], F16, axes=[2], keepdims=0)
n("Mul", ["iota3", "ro"], "iro", [1, 10, 30], F16)
n("Mul", ["iota3", "co"], "ico", [1, 10, 30], F16)
n("ReduceMax", ["iro"], "r1", [1, 10], F16, axes=[2], keepdims=0)      # last occupied row
n("ReduceMax", ["ico"], "c1", [1, 10], F16, axes=[2], keepdims=0)

# ---- marker = (maxrow==Wocc) & (maxcol==Hocc) & big & nonzero ----
n("Equal", ["maxrow", "Wocc"], "eW_b", [1, 10], BOOL); n("Cast", ["eW_b"], "eW", [1, 10], F16, to=F16)
n("Equal", ["maxcol", "Hocc"], "eH_b", [1, 10], BOOL); n("Cast", ["eH_b"], "eH", [1, 10], F16, to=F16)
n("Greater", ["Wocc", "two5"], "bW_b", [1, 10], BOOL); n("Cast", ["bW_b"], "bW", [1, 10], F16, to=F16)
n("Greater", ["Hocc", "two5"], "bH_b", [1, 10], BOOL); n("Cast", ["bH_b"], "bH", [1, 10], F16, to=F16)
n("Mul", ["eW", "eH"], "v1", [1, 10], F16)
n("Mul", ["bW", "bH"], "v2", [1, 10], F16)
n("Mul", ["v1", "v2"], "v3", [1, 10], F16)
n("Mul", ["v3", "colmask0"], "valid", [1, 10], F16)                    # exactly one color = 1

# ---- marker bbox scalars (cast to f32 for the selector index math) ----
n("Einsum", ["valid", "r1"], "r1mh", [1], F16, equation="nk,nk->n"); n("Cast", ["r1mh"], "r1m", [1], F32, to=F32)
n("Einsum", ["valid", "c1"], "c1mh", [1], F16, equation="nk,nk->n"); n("Cast", ["c1mh"], "c1m", [1], F32, to=F32)
n("Einsum", ["valid", "Hocc"], "Hmh", [1], F16, equation="nk,nk->n"); n("Cast", ["Hmh"], "Hm", [1], F32, to=F32)
n("Einsum", ["valid", "Wocc"], "Wmh", [1], F16, equation="nk,nk->n"); n("Cast", ["Wmh"], "Wm", [1], F32, to=F32)
# offset (first interior row) = r0+1 = (r1 - H + 1) + 1 = r1 - H + 2 ; interior size = H - 2
n("Sub", ["r1m", "Hm"], "or0", [1], F32); n("Add", ["or0", "two"], "offr", [1], F32)
n("Sub", ["c1m", "Wm"], "oc0", [1], F32); n("Add", ["oc0", "two"], "offc", [1], F32)
n("Sub", ["Hm", "two"], "Hi", [1], F32)
n("Sub", ["Wm", "two"], "Wi", [1], F32)

# ---- shift matrices: SR[a,r]=1 iff r == offr+a (and a<Hi else pushed out of range) ----
def shift(off, sz, nm):
    n("Reshape", [off, "sh11"], nm+"o", [1, 1], F32)
    n("GreaterOrEqual", ["aidx", sz], nm+"ge_b", [1, 30], BOOL); n("Cast", [nm+"ge_b"], nm+"ge", [1, 30], F32, to=F32)
    n("Mul", [nm+"ge", "big"], nm+"push", [1, 30], F32)
    n("Add", [nm+"o", "aidx"], nm+"oa", [1, 30], F32)
    n("Add", [nm+"oa", nm+"push"], nm+"t", [1, 30], F32)               # target index per a (1,30)
    n("Reshape", [nm+"t", "sh1301"], nm+"t3", [1, 30, 1], F32)
    n("Equal", [nm+"t3", "iotar"], nm+"_b", [1, 30, 30], BOOL); n("Cast", [nm+"_b"], nm, [1, 30, 30], F32, to=F32)
    return nm
shift("offr", "Hi", "SR")
shift("offc", "Wi", "SC")

# ---- extract interior of one-hot input straight to output (free): out[k,a,b]=input[k,t_a,t_b] ----
n("Einsum", ["input", "SR", "SC"], "output", [1, 10, 30, 30], F32, equation="nkrw,nar,nbw->nkab")

g = H.make_graph(nodes, "t029", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", F32, [1, 10, 30, 30])], inits, value_info=vinfo)
mdl = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(mdl)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task029_boxinterior.onnx"; onnx.save(mdl, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task029.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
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
