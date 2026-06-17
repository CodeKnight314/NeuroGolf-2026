"""task387: 4 dots form a 2-color rectangle (opposite corners same color). Each dot -> 3x3 block
(center=own color, ring=OTHER color). Each rectangle edge -> a 5-connector between the two blocks:
color 5 at cells whose distance to the nearest dot (along the line) is EVEN and >=2. Same-size,
grids 14..18 -> build at N=18. Verified 266/266 numpy.

Construction (value-space N=18, the lean v2):
- Vp1 = einsum value+1 plane (in-grid bg=1, color k->k+1, out-of-grid=0).
- Vc = color at dots only; S = sum of the two colors = ReduceSum(Vc)/2 (4 dots = 2 of each).
- mp = MaxPool3x3(Vc) = neighbor dot color (0 off-block) -> ONE op gives both block footprint
  (mp>0) and the neighbor color. ring color = S - mp (the OTHER color); center = mp (own).
- bc = Where(isDot, mp, S-mp); Vblk = Where(mp>0, bc, 0); Vmid = Where(conn5, 5, Vblk).
- connectors via 1-D parity (f32 to dodge the local fp16 Min gap): on the dot bbox rows/cols,
  between c1+2..c2-2, 5 where min(dist-to-dot) even.
- Vfin = (Vmid+1)*ingrid; uint8 Pad; Equal vs uint8 palette 1..10 -> output."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64, U8 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64, TP.UINT8
N = 18
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64, U8: np.uint8}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs

E = np.eye(30, dtype=np.float32)[:N]
ini(E, F32, "E")
ini(np.arange(1, 11).reshape(1, 10).astype(np.float32), F32, "wp1")
ini(np.float16(0.5), F16, "half16"); ini(np.float16(1.0), F16, "one16"); ini(np.float16(1.5), F16, "onehalf16")
ini(np.float16(5.0), F16, "five16"); ini(np.float16(0.0), F16, "zero16"); ini(np.float16(0.5), F16, "shalfmul")
ini(np.float16(N - 1), F16, "Nm1")
ini(np.arange(N).reshape(1, 1, N, 1).astype(np.float16), F16, "iotaR")
ini((N - 1 - np.arange(N)).reshape(1, 1, N, 1).astype(np.float16), F16, "riotaR")
ini(np.arange(N).reshape(1, 1, 1, N).astype(np.float16), F16, "iotaC")
ini((N - 1 - np.arange(N)).reshape(1, 1, 1, N).astype(np.float16), F16, "riotaC")
ini(np.arange(N).reshape(1, 1, N, 1).astype(np.float32), F32, "iotaRf")
ini(np.arange(N).reshape(1, 1, 1, N).astype(np.float32), F32, "iotaCf")
ini(np.float32(0.5), F32, "p5_32"); ini(np.float32(2.0), F32, "two32"); ini(np.float32(0.0), F32, "zero32")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.uint8), U8, "pal_u8")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")
ini([1, 2, 3], I64, "ax123")

# ---- value+1 plane, in-grid mask, dot mask, dot-color plane ----
n("Einsum", ["input", "wp1", "E", "E"], "Vp1f", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("Cast", ["Vp1f"], "Vp1", [1, 1, N, N], F16, to=F16)
n("Greater", ["Vp1", "half16"], "IG", [1, 1, N, N], BOOL); n("Cast", ["IG"], "IGf", [1, 1, N, N], F16, to=F16)
n("Greater", ["Vp1", "onehalf16"], "nz", [1, 1, N, N], BOOL); n("Cast", ["nz"], "nzf", [1, 1, N, N], F16, to=F16)
n("Sub", ["Vp1", "one16"], "VpM1", [1, 1, N, N], F16)
n("Mul", ["VpM1", "nzf"], "Vc", [1, 1, N, N], F16)               # color at dots, 0 elsewhere

# ---- S = (sum of two colors) = ReduceSum(Vc)/2 ; mp = neighbor dot color via 3x3 MaxPool ----
n("ReduceSum", ["Vc", "ax123"], "Ssum", [1, 1, 1, 1], F16, keepdims=1)
n("Mul", ["Ssum", "shalfmul"], "Shalf", [1, 1, 1, 1], F16)
n("MaxPool", ["Vc"], "mp", [1, 1, N, N], F16, kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1])
n("Sub", ["Shalf", "mp"], "other", [1, 1, N, N], F16)            # the OTHER color = ring color
n("Where", ["nz", "mp", "other"], "bc", [1, 1, N, N], F16)       # center=own, ring=other
n("Greater", ["mp", "half16"], "blk", [1, 1, N, N], BOOL)        # block footprint (dot or ring)
n("Where", ["blk", "bc", "zero16"], "Vblk", [1, 1, N, N], F16)

# ---- dot bbox (rectangle corners) ----
n("ReduceMax", ["nzf"], "rowhas", [1, 1, N, 1], F16, axes=[3], keepdims=1)
n("ReduceMax", ["nzf"], "colhas", [1, 1, 1, N], F16, axes=[2], keepdims=1)
n("Mul", ["iotaR", "rowhas"], "rmx", [1, 1, N, 1], F16); n("ReduceMax", ["rmx"], "r2", [1, 1, 1, 1], F16, axes=[2], keepdims=1)
n("Mul", ["riotaR", "rowhas"], "rmn", [1, 1, N, 1], F16); n("ReduceMax", ["rmn"], "r1r", [1, 1, 1, 1], F16, axes=[2], keepdims=1)
n("Sub", ["Nm1", "r1r"], "r1", [1, 1, 1, 1], F16)
n("Mul", ["iotaC", "colhas"], "cmx", [1, 1, 1, N], F16); n("ReduceMax", ["cmx"], "c2", [1, 1, 1, 1], F16, axes=[3], keepdims=1)
n("Mul", ["riotaC", "colhas"], "cmn", [1, 1, 1, N], F16); n("ReduceMax", ["cmn"], "c1c", [1, 1, 1, 1], F16, axes=[3], keepdims=1)
n("Sub", ["Nm1", "c1c"], "c1", [1, 1, 1, 1], F16)
n("Equal", ["iotaR", "r1"], "isr1", [1, 1, N, 1], BOOL); n("Equal", ["iotaR", "r2"], "isr2", [1, 1, N, 1], BOOL)
n("Or", ["isr1", "isr2"], "isDotRow", [1, 1, N, 1], BOOL)
n("Equal", ["iotaC", "c1"], "isc1", [1, 1, 1, N], BOOL); n("Equal", ["iotaC", "c2"], "isc2", [1, 1, 1, N], BOOL)
n("Or", ["isc1", "isc2"], "isDotCol", [1, 1, 1, N], BOOL)

# ---- connectors (f32 1-D parity; Min in f32 to avoid fp16 Min gap) ----
n("Cast", ["c1"], "c1f", [1, 1, 1, 1], F32, to=F32); n("Cast", ["c2"], "c2f", [1, 1, 1, 1], F32, to=F32)
n("Cast", ["r1"], "r1f", [1, 1, 1, 1], F32, to=F32); n("Cast", ["r2"], "r2f", [1, 1, 1, 1], F32, to=F32)
def parity(iotaf, lo, hi, pre, shp):
    n("Sub", [iotaf, lo], pre + "a", shp, F32); n("Sub", [hi, iotaf], pre + "b", shp, F32)
    n("Min", [pre + "a", pre + "b"], pre + "mn", shp, F32)
    n("Mul", [pre + "mn", "p5_32"], pre + "hm", shp, F32); n("Floor", [pre + "hm"], pre + "fl", shp, F32)
    n("Mul", [pre + "fl", "two32"], pre + "fl2", shp, F32); n("Sub", [pre + "mn", pre + "fl2"], pre + "par", shp, F32)
    n("Equal", [pre + "par", "zero32"], pre + "even", shp, BOOL)
    n("GreaterOrEqual", [pre + "a", "two32"], pre + "za", shp, BOOL)
    n("GreaterOrEqual", [pre + "b", "two32"], pre + "zb", shp, BOOL)
    n("And", [pre + "za", pre + "zb"], pre + "zone", shp, BOOL)
    n("And", [pre + "even", pre + "zone"], pre + "ok", shp, BOOL)
    return pre + "ok"
hc = parity("iotaCf", "c1f", "c2f", "H", [1, 1, 1, N])
vr = parity("iotaRf", "r1f", "r2f", "V", [1, 1, N, 1])
n("And", ["isDotRow", hc], "h5", [1, 1, N, N], BOOL)
n("And", ["isDotCol", vr], "v5", [1, 1, N, N], BOOL)
n("Or", ["h5", "v5"], "conn5", [1, 1, N, N], BOOL)

# ---- compose: connectors over blocks, +1, mask to in-grid ----
n("Where", ["conn5", "five16", "Vblk"], "Vmid", [1, 1, N, N], F16)
n("Add", ["Vmid", "one16"], "Vmidp1", [1, 1, N, N], F16)
n("Mul", ["Vmidp1", "IGf"], "Vfin", [1, 1, N, N], F16)
n("Cast", ["Vfin"], "Vu8", [1, 1, N, N], U8, to=U8)
n("Pad", ["Vu8", "pad30"], "padded", [1, 1, 30, 30], U8, mode="constant")
n("Equal", ["padded", "pal_u8"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t387", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task387_rect.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task387.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
def oh(g):
    g = np.array(g); a = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(g.shape[0]):
        for c in range(g.shape[1]): a[0, g[r, c], r, c] = 1.0
    return a
ok = 0; bad = []
for i, e in enumerate(ex):
    out = sess.run(None, {"input": oh(e["input"])})[0][0] > 0.0
    exp = np.array(e["output"]); eh = np.zeros((10, 30, 30), bool)
    for r in range(exp.shape[0]):
        for c in range(exp.shape[1]): eh[exp[r, c], r, c] = True
    if np.array_equal(out, eh): ok += 1
    elif len(bad) < 5: bad.append((i, exp.shape))
print(f"ORT exact: {ok}/{len(ex)}  fails {bad}")
res = scorer.evaluate(m, d, run_examples=True)
print(f"cost={res['cost']} params={res['params']} memory={res['memory']} points={res['points']:.3f} ready={res['ready']}")
