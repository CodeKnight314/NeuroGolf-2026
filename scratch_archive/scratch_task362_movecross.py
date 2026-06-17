"""task362: a full cross (one complete row + one complete column of color C) on a background, plus
a small cluster of color-5 "noise" cells in one quadrant. Output = the cross translated AWAY from
the noise by n cells in each axis (n = number of noise cells), noise removed, nothing else. Verified
267/267 numpy (no off-grid, always exactly colors {0,5,C}). Fixed 10x10 -> N=10 (banked cost 11939).

disp per axis = n * sign(cross_index - noise_centroid_index); since n>0, sign(R-mean_r) =
sign(sum_noise (R - r)) = sign(R*n - sum r_noise) — no division. New cross is just two relocated
lines: output = C where (row==R+dr) OR (col==C+dc). Single color plane. See notes/task362.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
N = 10
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs

E = np.eye(30, dtype=np.float32)[:N]
ini(E, F32, "E")
ini(np.arange(0, 10).reshape(1, 10).astype(np.float32), F32, "wval")
wC = np.arange(10).astype(np.float32); wC[0] = 0; wC[5] = 0
ini(wC.reshape(1, 10, 1, 1), F32, "wC4")
ini(np.arange(N).reshape(1, 1, N, 1).astype(np.float16), F16, "iotaR")
ini(np.arange(N).reshape(1, 1, 1, N).astype(np.float16), F16, "iotaC")
ini([1], I64, "ax1"); ini([3], I64, "axc"); ini([2], I64, "axr"); ini([2, 3], I64, "axall")
ini(np.float32(5.0), F32, "five32"); ini(np.float16(0.0), F16, "zero16")
ini(np.float16(1.0), F16, "one16"); ini(np.float16(-1.0), F16, "neg1")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float16), F16, "palp1")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

# value plane; cross color C; cross/noise masks
n("Einsum", ["input", "wval", "E", "E"], "V", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("ReduceMax", ["input"], "present", [1, 10, 1, 1], F32, axes=[2, 3], keepdims=1)
n("Mul", ["present", "wC4"], "pw", [1, 10, 1, 1], F32)
n("ReduceSum", ["pw", "ax1"], "Cval", [1, 1, 1, 1], F32, keepdims=1)
n("Cast", ["Cval"], "Cval16", [1, 1, 1, 1], F16, to=F16)
n("Equal", ["V", "Cval"], "Cmask", [1, 1, N, N], BOOL); n("Cast", ["Cmask"], "Cmf", [1, 1, N, N], F16, to=F16)
n("Equal", ["V", "five32"], "Five", [1, 1, N, N], BOOL); n("Cast", ["Five"], "Ff", [1, 1, N, N], F16, to=F16)

# cross row R / col C0 via ArgMax of C-occupancy along each axis
n("ReduceSum", ["Cmf", "axc"], "Crow", [1, 1, N, 1], F16, keepdims=1)
n("ReduceSum", ["Cmf", "axr"], "Ccol", [1, 1, 1, N], F16, keepdims=1)
n("ArgMax", ["Crow"], "Ri", [1, 1, 1, 1], I64, axis=2, keepdims=1); n("Cast", ["Ri"], "Rf", [1, 1, 1, 1], F16, to=F16)
n("ArgMax", ["Ccol"], "Ci", [1, 1, 1, 1], I64, axis=3, keepdims=1); n("Cast", ["Ci"], "C0", [1, 1, 1, 1], F16, to=F16)

# noise count n and signed displacement away from noise
n("ReduceSum", ["Ff", "axall"], "nf", [1, 1, 1, 1], F16, keepdims=1)
n("Mul", ["Ff", "iotaR"], "FiR", [1, 1, N, N], F16); n("ReduceSum", ["FiR", "axall"], "SiR", [1, 1, 1, 1], F16, keepdims=1)
n("Mul", ["Ff", "iotaC"], "FiC", [1, 1, N, N], F16); n("ReduceSum", ["FiC", "axall"], "SiC", [1, 1, 1, 1], F16, keepdims=1)
n("Mul", ["Rf", "nf"], "Rn", [1, 1, 1, 1], F16); n("Sub", ["Rn", "SiR"], "Sr", [1, 1, 1, 1], F16)
n("Mul", ["C0", "nf"], "Cn", [1, 1, 1, 1], F16); n("Sub", ["Cn", "SiC"], "Sc", [1, 1, 1, 1], F16)
n("Greater", ["Sr", "zero16"], "grR", [1, 1, 1, 1], BOOL); n("Where", ["grR", "one16", "neg1"], "drs", [1, 1, 1, 1], F16)
n("Greater", ["Sc", "zero16"], "grC", [1, 1, 1, 1], BOOL); n("Where", ["grC", "one16", "neg1"], "dcs", [1, 1, 1, 1], F16)
n("Mul", ["nf", "drs"], "dr", [1, 1, 1, 1], F16); n("Add", ["Rf", "dr"], "newR", [1, 1, 1, 1], F16)
n("Mul", ["nf", "dcs"], "dc", [1, 1, 1, 1], F16); n("Add", ["C0", "dc"], "newC", [1, 1, 1, 1], F16)

# render moved cross (single color C); value+1, pad, equal palette
n("Equal", ["iotaR", "newR"], "rowm", [1, 1, N, 1], BOOL)
n("Equal", ["iotaC", "newC"], "colm", [1, 1, 1, N], BOOL)
n("Or", ["rowm", "colm"], "crossm", [1, 1, N, N], BOOL); n("Cast", ["crossm"], "crossf", [1, 1, N, N], F16, to=F16)
n("Mul", ["crossf", "Cval16"], "outV", [1, 1, N, N], F16)
n("Add", ["outV", "one16"], "Vp1", [1, 1, N, N], F16)
n("Pad", ["Vp1", "pad30"], "padded", [1, 1, 30, 30], F16)
n("Equal", ["padded", "palp1"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t362", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task362_movecross.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task362.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
