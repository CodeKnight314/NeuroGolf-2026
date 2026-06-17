"""task012: input is sparse unit-plus motifs (center color A surrounded by 4 arms of color B).
Output stamps a fixed 5x5 pattern at each center: color A on BOTH diagonals (9 cells), color B on
the + cross arms (8 cells, excluding center which is A). A is the rarer/center color, B the arms.
Verified 265/265 numpy; center = nonzero cell with exactly 4 nonzero neighbors (robust, 265/265);
A/B stamps never collide (0/265) so an additive value plane is exact. Fixed 12x12 -> N=12 (banked
net cost 12631 wasted the 30x30 frame).

5x5 stamp (A on diagonals, B on cross):
  A . B . A
  . A B A .
  B B A B B
  . A B A .
  A . B . A
Both stamp kernels are centrally symmetric, so ONNX Conv (cross-correlation) == the convolution
that places the kernel at each center -> Astamp = Conv(centers, kernelA), Bstamp = Conv(centers,
kernelB). A_val = max value over center cells; B_val = (sum of the two colors) - A_val. See
notes/task012.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
N = 12
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs

# stamp kernels (5x5), centrally symmetric
kA = np.zeros((5, 5), np.float32)
for (dr, dc) in [(-2,-2),(-2,2),(-1,-1),(-1,1),(0,0),(1,-1),(1,1),(2,-2),(2,2)]: kA[2+dr, 2+dc] = 1
kB = np.zeros((5, 5), np.float32)
for (dr, dc) in [(-2,0),(-1,0),(0,-2),(0,-1),(0,1),(0,2),(1,0),(2,0)]: kB[2+dr, 2+dc] = 1

E = np.eye(30, dtype=np.float32)[:N]
ini(E, F32, "E")
ini(np.arange(0, 10).reshape(1, 10).astype(np.float32), F32, "wval")
ini(np.arange(10).reshape(1, 10, 1, 1).astype(np.float32), F32, "ar10")
ini([1], I64, "ax1")
ini(kA.reshape(1, 1, 5, 5), F16, "kA"); ini(kB.reshape(1, 1, 5, 5), F16, "kB")
ini(np.array([[0,1,0],[1,0,1],[0,1,0]]).reshape(1, 1, 3, 3).astype(np.float16), F16, "nbr")
ini(np.float16(0.5), F16, "half16"); ini(np.float16(4.0), F16, "four16"); ini(np.float16(1.0), F16, "one16")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float16), F16, "palp1")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

# value plane + nonzero mask
n("Einsum", ["input", "wval", "E", "E"], "V", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("Cast", ["V"], "Vh", [1, 1, N, N], F16, to=F16)
n("Greater", ["Vh", "half16"], "nz", [1, 1, N, N], BOOL)
n("Cast", ["nz"], "nzf", [1, 1, N, N], F16, to=F16)

# centers = nonzero cells with exactly 4 nonzero neighbors
n("Conv", ["nzf", "nbr"], "ncount", [1, 1, N, N], F16, pads=[1, 1, 1, 1])
n("Equal", ["ncount", "four16"], "is4", [1, 1, N, N], BOOL)
n("And", ["nz", "is4"], "Amask", [1, 1, N, N], BOOL)
n("Cast", ["Amask"], "Acf", [1, 1, N, N], F16, to=F16)

# stamp A on diagonals, B on cross (symmetric kernels -> Conv == convolution)
n("Conv", ["Acf", "kA"], "Astamp", [1, 1, N, N], F16, pads=[2, 2, 2, 2])
n("Conv", ["Acf", "kB"], "Bstamp", [1, 1, N, N], F16, pads=[2, 2, 2, 2])
n("Greater", ["Astamp", "half16"], "AsM", [1, 1, N, N], BOOL); n("Cast", ["AsM"], "AsF", [1, 1, N, N], F16, to=F16)
n("Greater", ["Bstamp", "half16"], "BsM", [1, 1, N, N], BOOL); n("Cast", ["BsM"], "BsF", [1, 1, N, N], F16, to=F16)

# A_val = max value over centers ; B_val = (A+B colorsum) - A_val
n("Mul", ["Vh", "Acf"], "VA", [1, 1, N, N], F16)
n("ReduceMax", ["VA"], "Aval", [1, 1, 1, 1], F16, axes=[2, 3], keepdims=1)
n("ReduceMax", ["input"], "present", [1, 10, 1, 1], F32, axes=[2, 3], keepdims=1)
n("Mul", ["present", "ar10"], "prk", [1, 10, 1, 1], F32)
n("ReduceSum", ["prk", "ax1"], "csum", [1, 1, 1, 1], F32, keepdims=1)
n("Cast", ["csum"], "csum16", [1, 1, 1, 1], F16, to=F16)
n("Sub", ["csum16", "Aval"], "Bval", [1, 1, 1, 1], F16)

# value+1 collapse, pad, equal palette
n("Mul", ["AsF", "Aval"], "pa", [1, 1, N, N], F16)
n("Mul", ["BsF", "Bval"], "pb", [1, 1, N, N], F16)
n("Add", ["pa", "pb"], "outV", [1, 1, N, N], F16)
n("Add", ["outV", "one16"], "Vp1", [1, 1, N, N], F16)
n("Pad", ["Vp1", "pad30"], "padded", [1, 1, 30, 30], F16)
n("Equal", ["padded", "palp1"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t012", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task012_motifstamp.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task012.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
