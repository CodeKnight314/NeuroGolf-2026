"""task188: input is a tile repeated exactly 2x, either side-by-side (horizontal) OR stacked
(vertical). Output = ONE tile. Verified 266/266 (4 ambiguous = both-tiled -> prefer horizontal).
Grids <= 8x8, output <= 4x4 (a REDUCTION whose OUTPUT SHAPE is data-dependent).

Construction (value space; detect direction by half-comparison via shift matrices):
- V/IG value & in-grid planes (1,N,N); detect W,H from in-grid mask.
- w=floor(W/2), s=W-w; shift V left by s (Scol=Equal(diff,s), Einsum). h_tiled = (sum|V-Vshift| over
  cols<w, in-grid == 0). Same for rows: hh=floor(H/2), t=H-hh, v_tiled.
- region = h_tiled ? (cols<w) : (rows<hh), intersect in-grid (prefer horizontal).
- Vp1=(V+1)*region (out-of-region/grid -> 0 -> all-zero). Cast uint8, Pad N->30, Equal vs [1..10]."""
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

N = 8
ini(np.arange(10).astype(np.float32), F32, "w10")
ini(np.ones(10, np.float32), F32, "ones10")
ini(np.eye(30, dtype=np.float32)[:N], F32, "E")
dm = (np.arange(N)[None,:] - np.arange(N)[:,None]).reshape(1,N,N)        # diff[a,b]=b-a
ini(dm.astype(np.float16), F16, "diff")
ini(np.arange(N).reshape(1,1,N).astype(np.float16), F16, "iotac")
ini(np.arange(N).reshape(1,N,1).astype(np.float16), F16, "iotar")
ini(np.float16(0.5), F16, "half"); ini(np.float16(1.0), F16, "one"); ini(np.float16(0.0), F16, "zero")
ini([2], I64, "ax2"); ini([1], I64, "ax1"); ini([1,2], I64, "ax12")
ini([1,1,N,N], I64, "shNN")
ini(np.arange(1,11).reshape(1,10,1,1).astype(np.uint8), U8, "palp1")
ini([0,0,0,0, 0,0,30-N,30-N], I64, "pad30")

n("Einsum", ["input","w10","E","E"], "Vf", [1,N,N], F32, equation="nkij,k,pi,qj->npq")
n("Einsum", ["input","ones10","E","E"], "IGf", [1,N,N], F32, equation="nkij,k,pi,qj->npq")
n("Cast", ["Vf"], "V", [1,N,N], F16, to=F16)
n("Cast", ["IGf"], "IG", [1,N,N], F16, to=F16)

# detect W, H
n("ReduceMax", ["IG"], "colpres", [1,1,N], F16, axes=[1], keepdims=1)
n("ReduceSum", ["colpres","ax2"], "W", [1,1,1], F16, keepdims=1)
n("ReduceMax", ["IG"], "rowpres", [1,N,1], F16, axes=[2], keepdims=1)
n("ReduceSum", ["rowpres","ax1"], "Hh", [1,1,1], F16, keepdims=1)
n("Mul", ["W","half"], "Wh", [1,1,1], F16); n("Floor", ["Wh"], "w", [1,1,1], F16); n("Sub", ["W","w"], "s", [1,1,1], F16)
n("Mul", ["Hh","half"], "Hph", [1,1,1], F16); n("Floor", ["Hph"], "hh", [1,1,1], F16); n("Sub", ["Hh","hh"], "t", [1,1,1], F16)

# horizontal half-compare: shift V left by s, diff over cols<w
n("Equal", ["diff","s"], "Scolb", [1,N,N], BOOL); n("Cast", ["Scolb"], "Scol", [1,N,N], F16, to=F16)
n("Einsum", ["V","Scol"], "Vcs", [1,N,N], F16, equation="nij,nkj->nik")   # Vcs[i,k]=V[i,k+s]
n("Sub", ["V","Vcs"], "dh", [1,N,N], F16); n("Abs", ["dh"], "adh", [1,N,N], F16)
n("Less", ["iotac","w"], "jmh_b", [1,1,N], BOOL); n("Cast", ["jmh_b"], "jmh", [1,1,N], F16, to=F16)
n("Mul", ["adh","jmh"], "adh1", [1,N,N], F16); n("Mul", ["adh1","IG"], "adh2", [1,N,N], F16)
n("ReduceSum", ["adh2","ax12"], "dhsum", [1,1,1], F16, keepdims=1)
n("Equal", ["dhsum","zero"], "htb", [1,1,1], BOOL); n("Cast", ["htb"], "ht", [1,1,1], F16, to=F16)

# vertical half-compare: shift V up by t, diff over rows<hh
n("Equal", ["diff","t"], "Srowb", [1,N,N], BOOL); n("Cast", ["Srowb"], "Srow", [1,N,N], F16, to=F16)
n("Einsum", ["Srow","V"], "Vrs", [1,N,N], F16, equation="nki,nij->nkj")   # Vrs[k,j]=V[k+t,j]
n("Sub", ["V","Vrs"], "dv", [1,N,N], F16); n("Abs", ["dv"], "adv", [1,N,N], F16)
n("Less", ["iotar","hh"], "imv_b", [1,N,1], BOOL); n("Cast", ["imv_b"], "imv", [1,N,1], F16, to=F16)
n("Mul", ["adv","imv"], "adv1", [1,N,N], F16); n("Mul", ["adv1","IG"], "adv2", [1,N,N], F16)
n("ReduceSum", ["adv2","ax12"], "dvsum", [1,1,1], F16, keepdims=1)
n("Equal", ["dvsum","zero"], "vtb", [1,1,1], BOOL); n("Cast", ["vtb"], "vt", [1,1,1], F16, to=F16)

# region = ht ? (cols<w) : (rows<hh), in-grid
n("Mul", ["ht","jmh"], "regH", [1,1,N], F16)               # (1,1,1)*(1,1,N)
n("Sub", ["one","ht"], "nht", [1,1,1], F16); n("Mul", ["nht","imv"], "regV", [1,N,1], F16)
n("Add", ["regH","regV"], "regraw", [1,N,N], F16)          # broadcast (1,1,N)+(1,N,1)
n("Mul", ["regraw","IG"], "region", [1,N,N], F16)
n("Add", ["V","one"], "Vp1a", [1,N,N], F16)
n("Mul", ["Vp1a","region"], "Vp1", [1,N,N], F16)
n("Reshape", ["Vp1","shNN"], "Vp1r", [1,1,N,N], F16)
n("Cast", ["Vp1r"], "Vu", [1,1,N,N], U8, to=U8)
n("Pad", ["Vu","pad30"], "padded", [1,1,30,30], U8)
n("Equal", ["padded","palp1"], "output", [1,10,30,30], BOOL)

g = H.make_graph(nodes, "t188", [H.make_tensor_value_info("input", F32, [1,10,30,30])],
                 [H.make_tensor_value_info("output", BOOL, [1,10,30,30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task188_detile.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task188.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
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
