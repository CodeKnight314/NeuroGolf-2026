"""task374: fixed 10x10. Exactly 3 color-5 bars (1-wide axis-aligned segments) on 0 bg.
Recolor each bar by its LENGTH RANK: longest -> 1, middle -> 4, shortest -> 2. Verified 267/267.

KEY (the measurement trick): a bar's length = run length, NOT row/col sum (a perpendicular bar
crossing the same row/col double-counts). Fix: split cells into vert (has up/down 5-neighbor) and
horiz (has left/right 5-neighbor) — mutually exclusive for straight bars — then
  colsum_v[j] = sum_i vert[i,j]  (vertical bar length, perpendicular horiz cells excluded)
  rowsum_h[i] = sum_j horiz[i,j] (horizontal bar length)
  Lfield = vert ? colsum_v : (horiz ? rowsum_h : 0).
maxL=ReduceMax(L); minL=ReduceMin(L + BIG*(1-five)); the 3 lengths are always distinct (verified).
Vout = 4*five - 3*[L==maxL] - 2*[L==minL]  (=1 longest, 2 shortest, 4 middle, 0 bg). Then
Vp1=Vout+1, Cast uint8, Pad 10->30 (value 0 -> out-of-grid all-zero), Equal vs [1..10] -> output."""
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

N = 10
DT = F16  # plane dtype
ini(np.eye(1,10,5,dtype=np.float32).reshape(10), F32, "sel5")        # one-hot channel 5
ini(np.eye(30, dtype=np.float32)[:N], F32, "E10")                   # crop 30->10 rows/cols
ini(np.array([[[[1.],[0.],[1.]]]], np.float16), DT, "Kv")          # vertical-neighbor kernel 3x1
ini(np.float16(0.5), DT, "hf"); ini(np.float16(1.0), DT, "one"); ini(np.float16(99.0), DT, "big")
ini(np.float16(2.0), DT, "two"); ini(np.float16(3.0), DT, "three"); ini(np.float16(4.0), DT, "four")
ini([1,1,N], I64, "sh11N"); ini([1,1,1,N], I64, "sh111N"); ini([1,1,N,1], I64, "sh11N1"); ini([1,1,1,1], I64, "sh1111")
ini([1,1,N,N], I64, "shNN")
ini(np.arange(1,11).reshape(1,10,1,1).astype(np.uint8), U8, "palp1")
ini([0,0,0,0, 0,0,30-N,30-N], I64, "pad30")

# color-5 plane cropped to 10x10 (cast to f16 before reshape to drop an f32 copy)
n("Einsum", ["input","sel5","E10","E10"], "five3", [1,N,N], F32, equation="nkij,k,pi,qj->npq")
n("Cast", ["five3"], "fivec", [1,N,N], DT, to=DT)
n("Reshape", ["fivec","shNN"], "five", [1,1,N,N], DT)

# vert / horiz cell masks. Every 5-cell has exactly one bar direction (min bar len 2, verified),
# so horiz = five - vert -> only ONE Conv needed.
n("Conv", ["five","Kv"], "vcnt", [1,1,N,N], DT, pads=[1,0,1,0])
n("Greater", ["vcnt","hf"], "vnb", [1,1,N,N], BOOL); n("Cast", ["vnb"], "vnf", [1,1,N,N], DT, to=DT)
n("Mul", ["five","vnf"], "vert", [1,1,N,N], DT)
n("Sub", ["five","vert"], "horiz", [1,1,N,N], DT)

# direction-masked length per cell
n("Einsum", ["vert"], "csum", [1,1,N], DT, equation="nchw->ncw"); n("Reshape", ["csum","sh111N"], "csb", [1,1,1,N], DT)
n("Einsum", ["horiz"], "rsum", [1,1,N], DT, equation="nchw->nch"); n("Reshape", ["rsum","sh11N1"], "rsb", [1,1,N,1], DT)
n("Mul", ["vert","csb"], "Lv", [1,1,N,N], DT)
n("Mul", ["horiz","rsb"], "Lh", [1,1,N,N], DT)
n("Add", ["Lv","Lh"], "L", [1,1,N,N], DT)

# max length over plane; min length over the small (1,1,10) length vectors (nonzero = bar lengths).
# penalize zero entries (no bar) by +BIG on the small (1,1,20) concat, then ReduceMin.
n("ReduceMax", ["L"], "maxL", [1,1,1,1], DT, axes=[2,3], keepdims=1)
n("Concat", ["csum","rsum"], "cat", [1,1,2*N], DT, axis=2)
n("Less", ["cat","hf"], "czb", [1,1,2*N], BOOL); n("Cast", ["czb"], "czf", [1,1,2*N], DT, to=DT)
n("Mul", ["czf","big"], "cpen", [1,1,2*N], DT); n("Add", ["cat","cpen"], "catpen", [1,1,2*N], DT)
n("ReduceMin", ["catpen"], "minL3", [1,1,1], DT, axes=[2], keepdims=1)
n("Reshape", ["minL3","sh1111"], "minL", [1,1,1,1], DT)

# Vout = 4*five - 3*[L==maxL] - 2*[L==minL]
n("Equal", ["L","maxL"], "isMx", [1,1,N,N], BOOL); n("Cast", ["isMx"], "mxf", [1,1,N,N], DT, to=DT)
n("Equal", ["L","minL"], "isMn", [1,1,N,N], BOOL); n("Cast", ["isMn"], "mnf", [1,1,N,N], DT, to=DT)
n("Mul", ["five","four"], "v0", [1,1,N,N], DT)
n("Mul", ["mxf","three"], "v1", [1,1,N,N], DT)
n("Mul", ["mnf","two"], "v2", [1,1,N,N], DT)
n("Sub", ["v0","v1"], "v3", [1,1,N,N], DT)
n("Sub", ["v3","v2"], "Vout", [1,1,N,N], DT)
n("Add", ["Vout","one"], "Vp1", [1,1,N,N], DT)
n("Cast", ["Vp1"], "Vu", [1,1,N,N], U8, to=U8)
n("Pad", ["Vu","pad30"], "padded", [1,1,30,30], U8)
n("Equal", ["padded","palp1"], "output", [1,10,30,30], BOOL)

g = H.make_graph(nodes, "t374", [H.make_tensor_value_info("input", F32, [1,10,30,30])],
                 [H.make_tensor_value_info("output", BOOL, [1,10,30,30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task374_barrank.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task374.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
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
