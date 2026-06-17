"""task213: input has several 1-cell-thick BARS (a color confined to a single row = Horizontal, or
a single column = Vertical) plus other shapes. Output = a K x K square stacking the bar colors in
position order: H-orientation -> each color is a ROW (top-to-bottom); V-orientation -> each color is a
COLUMN (left-to-right). Orientation = whichever has more bars. K = #bars. Verified 265/265, K<=7.

Build: detect bar colors per orientation; rank each by position via a pairwise-less matrix (no sort op);
place color c at output index rank_c (one-hot); outH[c,i,j]=ccH[c,i]*(j<nH), outV[c,i,j]=ccV[c,j]*(i<nV);
blend by selH=(nH>=nV); Pad (1,10,8,8)->output. cap=8 (>max K 7)."""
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
ini(np.float32(1.0), F32, "one32")
ini(np.arange(30).astype(np.float32), F32, "iota30f32")                    # (30,) position index for einsum (f32, matches has plane)
ini(np.arange(8).reshape(1, 8).astype(np.float16), F16, "iotaK")           # (1,8) for masks
ini(np.arange(8).reshape(1, 1, 8).astype(np.float16), F16, "iotaKc")       # (1,1,8) for rank one-hot
ini(np.array([0] + [1]*9, np.float16), F16, "colmask0")                    # exclude ch0 (10,)
ini([1], I64, "ax1"); ini([2], I64, "ax2")
ini([1, 1, 10], I64, "s1_1_10"); ini([1, 10, 1], I64, "s1_10_1")
ini([1, 10, 1], I64, "s1_10_1b")
ini([1, 1, 8], I64, "s118"); ini([1, 1, 1], I64, "s111")
ini([0, 0, 0, 0, 0, 0, 22, 22], I64, "pads")                              # (1,10,8,8)->(1,10,30,30)

# ---- per-color row/col occupancy: ReduceMax over the one-hot input = 0/1 occupancy directly ----
n("ReduceMax", ["input"], "rowhasF", [1, 10, 30], F32, axes=[3], keepdims=0)   # keep the forced-f32 plane; no f16 copy
n("ReduceMax", ["input"], "colhasF", [1, 10, 30], F32, axes=[2], keepdims=0)
n("ReduceSum", ["rowhasF", "ax2"], "noccr", [1, 10], F32, keepdims=0)      # #occ rows per color (tiny f32)
n("ReduceSum", ["colhasF", "ax2"], "noccc", [1, 10], F32, keepdims=0)

# ---- bar masks: color confined to a single row (H) / single col (V), nonzero ----
n("Equal", ["noccr", "one32"], "eH_b", [1, 10], BOOL); n("Cast", ["eH_b"], "eH", [1, 10], F16, to=F16)
n("Equal", ["noccc", "one32"], "eV_b", [1, 10], BOOL); n("Cast", ["eV_b"], "eV", [1, 10], F16, to=F16)
n("Mul", ["eH", "colmask0"], "isH", [1, 10], F16)
n("Mul", ["eV", "colmask0"], "isV", [1, 10], F16)
n("ReduceSum", ["isH", "ax1"], "nH", [1], F16, keepdims=0)
n("ReduceSum", ["isV", "ax1"], "nV", [1], F16, keepdims=0)

# ---- bar positions (single occupied row/col): pos = sum_r(iota_r * has) via 2-operand einsum ----
# for a bar (noccr==1) the sum == the single occupied index; non-bar positions are weighted out by isbar
n("Einsum", ["rowhasF", "iota30f32"], "pH", [1, 10], F32, equation="ncr,r->nc")
n("Einsum", ["colhasF", "iota30f32"], "pV", [1, 10], F32, equation="ncr,r->nc")

# ---- rank via pairwise-less: rank_c = #bars c' with position[c'] < position[c] ----
def ranks(p, isb, pre):
    n("Reshape", [p, "s1_1_10"], pre+"pa", [1, 1, 10], F32)               # p[c'] over last axis (f32)
    n("Reshape", [p, "s1_10_1"], pre+"pb", [1, 10, 1], F32)               # p[c]  over middle axis (f32)
    n("Less", [pre+"pa", pre+"pb"], pre+"lt_b", [1, 10, 10], BOOL); n("Cast", [pre+"lt_b"], pre+"lt", [1, 10, 10], F16, to=F16)
    # rank_c = sum_c'(lt[c,c'] * isbar[c']) folded into ONE einsum (no weighted-lt (1,10,10) plane)
    n("Einsum", [pre+"lt", isb], pre+"rank", [1, 10], F16, equation="ncd,nd->nc")
    # cc[c,i] = isbar[c] * (rank_c == i)
    n("Reshape", [pre+"rank", "s1_10_1b"], pre+"rk3", [1, 10, 1], F16)
    n("Equal", [pre+"rk3", "iotaKc"], pre+"roh_b", [1, 10, 8], BOOL); n("Cast", [pre+"roh_b"], pre+"roh", [1, 10, 8], F16, to=F16)
    n("Reshape", [isb, "s1_10_1b"], pre+"isb3", [1, 10, 1], F16)
    n("Mul", [pre+"isb3", pre+"roh"], pre+"cc", [1, 10, 8], F16)
    return pre+"cc"
ranks("pH", "isH", "H")     # -> Hcc (1,10,8)
ranks("pV", "isV", "V")     # -> Vcc

# ---- masks (j<nH spreads each H color-row across cols; i<nV spreads each V color-col down rows) ----
n("Less", ["iotaK", "nH"], "jmaskH_b", [1, 8], BOOL); n("Cast", ["jmaskH_b"], "jmaskH", [1, 8], F16, to=F16)
n("Less", ["iotaK", "nV"], "imaskV_b", [1, 8], BOOL); n("Cast", ["imaskV_b"], "imaskV", [1, 8], F16, to=F16)
n("Reshape", ["jmaskH", "s118"], "jmaskHc", [1, 1, 8], F16)
n("Reshape", ["imaskV", "s118"], "imaskVc", [1, 1, 8], F16)

# ---- blend the SMALL (1,10,8) factors by selH=(nH>=nV), then ONE outer-product einsum ----
# H: out[c,i,j]=Hcc[c,i]*jmaskH[j]  ;  V: out[c,i,j]=imaskV[i]*Vcc[c,j]
# unified: out[c,i,j]=Ai[c,i]*Bj[c,j], Ai=sel?Hcc:imaskV, Bj=sel?jmaskH:Vcc
n("GreaterOrEqual", ["nH", "nV"], "selH_b", [1], BOOL); n("Cast", ["selH_b"], "selHh", [1], F16, to=F16)
n("Reshape", ["selHh", "s111"], "selH3", [1, 1, 1], F16)
n("Sub", ["one", "selH3"], "nsel3", [1, 1, 1], F16)
n("Mul", ["selH3", "Hcc"], "AiH", [1, 10, 8], F16); n("Mul", ["nsel3", "imaskVc"], "AiV", [1, 1, 8], F16); n("Add", ["AiH", "AiV"], "Ai", [1, 10, 8], F16)
n("Mul", ["selH3", "jmaskHc"], "BjH", [1, 1, 8], F16); n("Mul", ["nsel3", "Vcc"], "BjV", [1, 10, 8], F16); n("Add", ["BjH", "BjV"], "Bj", [1, 10, 8], F16)
# ext one-hot at 8x8 in f16 (Ai,Bj already f16; products are 0/1 = exact in f16) -> free Pad to output
n("Einsum", ["Ai", "Bj"], "ext", [1, 10, 8, 8], F16, equation="nci,ncj->ncij")
n("Pad", ["ext", "pads"], "output", [1, 10, 30, 30], F16, mode="constant")

g = H.make_graph(nodes, "t213", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", F16, [1, 10, 30, 30])], inits, value_info=vinfo)
mdl = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(mdl)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task213_barstack.onnx"; onnx.save(mdl, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task213.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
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
