"""task222: input = noise + ONE solid monochromatic rectangle (min-side>=2, always >=3 in one
dim). Output keeps only that rectangle, zeros all else. Detect on the VALUE plane (1 channel):
a cell is kept iff it lies in a uniform-nonzero 2x3 OR 3x2 window. Uniform window = max==min &
max>0 (via MaxPool(V) and MaxPool(-V)); dilate detected window top-lefts back to cells with a
ones ConvTranspose. Grids <=16 -> build at N=16. See notes/task222.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64, U8 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64, TP.UINT8
N = 16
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
ini(np.arange(0, 10).reshape(1, 10).astype(np.float32), F32, "wval")      # value weights
ini(np.ones((1, 10), np.float32), F32, "w_all")                          # ingrid occupancy
ini(np.ones((1, 1, 2, 3), np.float16), F16, "k23")                       # ConvTranspose dilation kernels
ini(np.ones((1, 1, 3, 2), np.float16), F16, "k32")
ini(np.float16(0.5), F16, "half16"); ini(np.float32(0.5), F32, "half")
ini(np.float16(99.0), F16, "sent99"); ini(np.float16(0.0), F16, "zero16")  # 99 = off-grid sentinel (u8-safe)
ini(np.uint8(99), U8, "p99u")                                              # Pad fill (matches sentinel)
ini(np.arange(0, 10).reshape(1, 10, 1, 1).astype(np.uint8), U8, "palu8")   # u8 palette for re-one-hot
ini([1, 1, N, 1], I64, "shRN1"); ini([1, 1, 1, N], I64, "shR1N")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

# ---- value plane V (1,1,N,N) then f16 (colors 0..9 exact in f16; detection is all compares) ----
n("Einsum", ["input", "wval", "E", "E"], "V", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("Cast", ["V"], "Vf", [1, 1, N, N], F16, to=F16)

# ---- uniform 2x3 windows: AveragePool==MaxPool (mean==max iff all equal) & max>0 ----
n("MaxPool", ["Vf"], "max23", [1, 1, N - 1, N - 2], F16, kernel_shape=[2, 3], strides=[1, 1])
n("AveragePool", ["Vf"], "avg23", [1, 1, N - 1, N - 2], F16, kernel_shape=[2, 3], strides=[1, 1])
n("Equal", ["avg23", "max23"], "ueq23", [1, 1, N - 1, N - 2], BOOL)
n("Greater", ["max23", "half16"], "upos23", [1, 1, N - 1, N - 2], BOOL)
n("And", ["ueq23", "upos23"], "uni23", [1, 1, N - 1, N - 2], BOOL)
n("Cast", ["uni23"], "uni23f", [1, 1, N - 1, N - 2], F16, to=F16)
n("ConvTranspose", ["uni23f", "k23"], "cov23", [1, 1, N, N], F16)        # dilate to covered cells
n("Greater", ["cov23", "half16"], "cov23b", [1, 1, N, N], BOOL)

# ---- uniform 3x2 windows ----
n("MaxPool", ["Vf"], "max32", [1, 1, N - 2, N - 1], F16, kernel_shape=[3, 2], strides=[1, 1])
n("AveragePool", ["Vf"], "avg32", [1, 1, N - 2, N - 1], F16, kernel_shape=[3, 2], strides=[1, 1])
n("Equal", ["avg32", "max32"], "ueq32", [1, 1, N - 2, N - 1], BOOL)
n("Greater", ["max32", "half16"], "upos32", [1, 1, N - 2, N - 1], BOOL)
n("And", ["ueq32", "upos32"], "uni32", [1, 1, N - 2, N - 1], BOOL)
n("Cast", ["uni32"], "uni32f", [1, 1, N - 2, N - 1], F16, to=F16)
n("ConvTranspose", ["uni32f", "k32"], "cov32", [1, 1, N, N], F16)
n("Greater", ["cov32", "half16"], "cov32b", [1, 1, N, N], BOOL)

n("Or", ["cov23b", "cov32b"], "kept", [1, 1, N, N], BOOL)

# ---- ingrid extent (out-of-grid must be all-zero) via single-axis occupancy ----
n("Einsum", ["input", "w_all", "E"], "rowall", [1, 1, N], F32, equation="nkij,ck,pi->ncp")
n("Einsum", ["input", "w_all", "E"], "colall", [1, 1, N], F32, equation="nkij,ck,qj->ncq")
n("Greater", ["rowall", "half"], "rallb", [1, 1, N], BOOL)
n("Greater", ["colall", "half"], "callb", [1, 1, N], BOOL)
n("Reshape", ["rallb", "shRN1"], "rall4", [1, 1, N, 1], BOOL)
n("Reshape", ["callb", "shR1N"], "call4", [1, 1, 1, N], BOOL)
n("And", ["rall4", "call4"], "ingrid", [1, 1, N, N], BOOL)

# ---- paint: kept -> color, in-grid non-kept -> 0, out-of-grid -> 99; cast u8; Pad-to-30; re-one-hot ----
# uint8 1-channel tail (256/900B) instead of the 10-channel (1,10,16,16) bool one-hot (2560B):
# Pad the masked value plane to 30x30 (const 99) and Equal vs the u8 palette straight into "output".
n("Where", ["kept", "Vf", "zero16"], "mk", [1, 1, N, N], F16)
n("Where", ["ingrid", "mk", "sent99"], "masked", [1, 1, N, N], F16)
n("Cast", ["masked"], "maskedu", [1, 1, N, N], U8, to=U8)                 # 0..9 and 99 exact in u8
n("Pad", ["maskedu", "pad30", "p99u"], "masked30", [1, 1, 30, 30], U8)    # pad 99 -> off-grid all-zero
n("Equal", ["masked30", "palu8"], "output", [1, 10, 30, 30], BOOL)        # free re-one-hot into output

g = H.make_graph(nodes, "t222", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task222_solidrect.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task222.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
    elif len(bad) < 5: bad.append(i)
print(f"ORT exact: {ok}/{len(ex)}  fails {bad}")
res = scorer.evaluate(m, d, run_examples=True)
print(f"cost={res['cost']} params={res['params']} memory={res['memory']} points={res['points']:.3f} ready={res['ready']}")
