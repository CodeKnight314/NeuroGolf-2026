"""task310: a busy PERIODIC background with one rectangular FRAME drawn in a marker color
(an exact hollow rectangle). Output = crop to that frame's full bbox (frame border INCLUDED),
placed at origin. Output is always a small square (5x5..8x8).

Marker detect (266/266, UNIQUE) = the nonzero color c whose:
  - fullest row count == bbox width (Wocc),  AND
  - fullest col count == bbox height (Hocc),  AND
  - total cell count   == bbox perimeter (2*Hocc + 2*Wocc - 4),  AND
  - bbox >= 3x3.
The count==perimeter test is what rejects the periodic separator grids (whose full rows/cols
pass the maxrow/maxcol test but whose cell count vastly exceeds any perimeter). task29's
maxrow/maxcol-only test gives 4-5 false candidates here; adding count==perim makes it unique.

Construction = the task029 ONE-HOT DIRECT-EXTRACT primitive, cropping the FULL bbox (offset r0,
size Hocc) rather than the interior. output = Einsum('nkrw,nar,nbw->nkab', input, SR, SC) writes
the cropped one-hot window straight to "output" (free). Detection in f16 (small ints exact),
selector index math in f32 (the extract einsum runs on f32 input). Verified 266/266 exact-op sim."""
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

# ---- constants ----
ini(np.arange(30).reshape(1, 1, 30).astype(np.float16), F16, "iota3")   # iota*occ (broadcast over k)
ini(np.float16(1.0), F16, "one")          # occupancy clamp
ini(np.float16(2.0), F16, "twf")          # 2*Hocc, 2*Wocc
ini(np.float16(4.0), F16, "four")         # perimeter -4
ini(np.float16(2.5), F16, "two5")         # bbox>=3 test
ini((29 - np.arange(30)).reshape(1, 1, 30).astype(np.float16), F16, "iotarev")  # 29-iota, first-occ
ini(np.float16(29.0), F16, "c29")
ini(np.float32(99.0), F32, "big")
ini(np.array([0] + [1]*9, np.float16), F16, "colmask0")        # exclude color 0 -> (10,)
ini(np.arange(9).reshape(1, 9).astype(np.float32), F32, "aidx")       # output index a (1,9); cap=9 (>max frame 8)
ini(np.arange(30).reshape(1, 1, 30).astype(np.float32), F32, "iotar") # input index r (1,1,30)
ini([2], I64, "ax2")
ini([1, 1], I64, "sh11")
ini([1, 9, 1], I64, "sh191")
ini([0, 0, 0, 0, 0, 0, 21, 21], I64, "pads")                         # (1,10,9,9)->(1,10,30,30)

# ---- per-color row/col counts (f16; counts are small ints, exact) ----
n("Einsum", ["input"], "rcF", [1, 10, 30], F32, equation="nkrw->nkr"); n("Cast", ["rcF"], "rc", [1, 10, 30], F16, to=F16)
n("Einsum", ["input"], "ccF", [1, 10, 30], F32, equation="nkrw->nkw"); n("Cast", ["ccF"], "cc", [1, 10, 30], F16, to=F16)
n("Min", ["rc", "one"], "ro", [1, 10, 30], F16)                        # row occupancy
n("Min", ["cc", "one"], "co", [1, 10, 30], F16)
n("ReduceSum", ["rc", "ax2"], "cnt", [1, 10], F16, keepdims=0)         # total cell count
n("ReduceMax", ["rc"], "maxrow", [1, 10], F16, axes=[2], keepdims=0)
n("ReduceMax", ["cc"], "maxcol", [1, 10], F16, axes=[2], keepdims=0)
# bbox EXTENT (NOT #occ): last occ via iota*occ, first occ via masked-min iota+(1-occ)*99.
# Extent rejects gappy background colors (#occ < extent) that the #occ test wrongly admits.
n("Mul", ["iota3", "ro"], "iro", [1, 10, 30], F16); n("ReduceMax", ["iro"], "r1", [1, 10], F16, axes=[2], keepdims=0)
n("Mul", ["iota3", "co"], "ico", [1, 10, 30], F16); n("ReduceMax", ["ico"], "c1", [1, 10], F16, axes=[2], keepdims=0)
# first occ via reversed iota: r0 = 29 - max((29-iota)*occ)  -- 1 plane/axis (cheaper than masked-min)
n("Mul", ["iotarev", "ro"], "irv", [1, 10, 30], F16); n("ReduceMax", ["irv"], "r1v", [1, 10], F16, axes=[2], keepdims=0); n("Sub", ["c29", "r1v"], "r0", [1, 10], F16)
n("Mul", ["iotarev", "co"], "icv", [1, 10, 30], F16); n("ReduceMax", ["icv"], "c1v", [1, 10], F16, axes=[2], keepdims=0); n("Sub", ["c29", "c1v"], "c0", [1, 10], F16)
n("Sub", ["r1", "r0"], "EHm1", [1, 10], F16); n("Add", ["EHm1", "one"], "EH", [1, 10], F16)   # r1-r0+1
n("Sub", ["c1", "c0"], "EWm1", [1, 10], F16); n("Add", ["EWm1", "one"], "EW", [1, 10], F16)

# ---- perimeter = 2*EH + 2*EW - 4 ----
n("Mul", ["EH", "twf"], "Hx2", [1, 10], F16)
n("Mul", ["EW", "twf"], "Wx2", [1, 10], F16)
n("Add", ["Hx2", "Wx2"], "psum", [1, 10], F16)
n("Sub", ["psum", "four"], "perim", [1, 10], F16)

# ---- valid = (maxrow==EW)&(maxcol==EH)&(cnt==perim)&(EW>2.5)&(EH>2.5)&nonzero ----
n("Equal", ["maxrow", "EW"], "eW_b", [1, 10], BOOL); n("Cast", ["eW_b"], "eW", [1, 10], F16, to=F16)
n("Equal", ["maxcol", "EH"], "eH_b", [1, 10], BOOL); n("Cast", ["eH_b"], "eH", [1, 10], F16, to=F16)
n("Equal", ["cnt", "perim"], "eC_b", [1, 10], BOOL); n("Cast", ["eC_b"], "eC", [1, 10], F16, to=F16)
n("Greater", ["EW", "two5"], "bW_b", [1, 10], BOOL); n("Cast", ["bW_b"], "bW", [1, 10], F16, to=F16)
n("Greater", ["EH", "two5"], "bH_b", [1, 10], BOOL); n("Cast", ["bH_b"], "bH", [1, 10], F16, to=F16)
n("Mul", ["eW", "eH"], "v1", [1, 10], F16)
n("Mul", ["bW", "bH"], "v2", [1, 10], F16)
n("Mul", ["v1", "v2"], "v3", [1, 10], F16)
n("Mul", ["v3", "eC"], "v4", [1, 10], F16)
n("Mul", ["v4", "colmask0"], "valid", [1, 10], F16)                    # exactly one color = 1

# ---- marker bbox scalars (cast to f32 for selector index math); offset = r0 directly ----
n("Einsum", ["valid", "r0"], "r0mh", [1], F16, equation="nk,nk->n"); n("Cast", ["r0mh"], "offr", [1], F32, to=F32)
n("Einsum", ["valid", "c0"], "c0mh", [1], F16, equation="nk,nk->n"); n("Cast", ["c0mh"], "offc", [1], F32, to=F32)
n("Einsum", ["valid", "EH"], "EHmh", [1], F16, equation="nk,nk->n"); n("Cast", ["EHmh"], "Hm", [1], F32, to=F32)
n("Einsum", ["valid", "EW"], "EWmh", [1], F16, equation="nk,nk->n"); n("Cast", ["EWmh"], "Wm", [1], F32, to=F32)

# ---- shift matrices: SR[a,r]=1 iff r == off+a (and a<size else pushed out of range) ----
def shift(off, sz, nm):
    n("Reshape", [off, "sh11"], nm+"o", [1, 1], F32)
    n("GreaterOrEqual", ["aidx", sz], nm+"ge_b", [1, 9], BOOL); n("Cast", [nm+"ge_b"], nm+"ge", [1, 9], F32, to=F32)
    n("Mul", [nm+"ge", "big"], nm+"push", [1, 9], F32)
    n("Add", [nm+"o", "aidx"], nm+"oa", [1, 9], F32)
    n("Add", [nm+"oa", nm+"push"], nm+"t", [1, 9], F32)                # target index per output row a (1,9)
    n("Reshape", [nm+"t", "sh191"], nm+"t3", [1, 9, 1], F32)
    n("Equal", [nm+"t3", "iotar"], nm+"_b", [1, 9, 30], BOOL); n("Cast", [nm+"_b"], nm, [1, 9, 30], F32, to=F32)
    return nm
shift("offr", "Hm", "SR")
shift("offc", "Wm", "SC")

# ---- extract full bbox of one-hot input to a small (1,10,9,9) window, then Pad to output ----
n("Einsum", ["input", "SR", "SC"], "ext", [1, 10, 9, 9], F32, equation="nkrw,nar,nbw->nkab")
n("Pad", ["ext", "pads"], "output", [1, 10, 30, 30], F32, mode="constant")

g = H.make_graph(nodes, "t310", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", F32, [1, 10, 30, 30])], inits, value_info=vinfo)
mdl = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(mdl)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task310_periodicframe.onnx"; onnx.save(mdl, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task310.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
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
