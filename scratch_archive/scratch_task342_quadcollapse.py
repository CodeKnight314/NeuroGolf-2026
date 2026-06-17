"""task342: a solid 2x2 block of color 8 (position varies) with exactly 4 scattered single pixels,
one in each diagonal quadrant relative to the block. Output = a 2x2 block at the SAME location as
the 8-block, each corner colored by that quadrant's pixel: TL<-UL pixel, TR<-UR, BL<-DL, BR<-DR.
Everything else cleared. Verified 266/266 numpy. Fixed 10x10 -> N=10 (banked net cost 11613 wasted
the 30x30 frame).

Construction: V-plane crop; 8-block top-left (R,C) via ArgMax of the per-row / per-col 8-occupancy
(ArgMax = first 1). Quadrant colors via two masked planes + 1-D reduces: leftV[r]=max over cols<C
of V, rightV[r]=max over cols>C+1; then UL=max over rows<R of leftV, DL=rows>R+1, UR/DR from
rightV. Place at the 2x2 via outer products of Equal(iota,R/R+1) and Equal(iota,C/C+1). Value+1
collapse, Pad, Equal palette. See notes/task342.md."""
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
ini(np.arange(N).reshape(1, 1, N, 1).astype(np.float16), F16, "iotaR")
ini(np.arange(N).reshape(1, 1, 1, N).astype(np.float16), F16, "iotaC")
ini(np.float16(8.0), F16, "eight16"); ini(np.float16(1.0), F16, "one16")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float16), F16, "palp1")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

# value plane
n("Einsum", ["input", "wval", "E", "E"], "V", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("Cast", ["V"], "Vh", [1, 1, N, N], F16, to=F16)

# 8-block top-left corner (R,C): ArgMax of per-row / per-col 8-occupancy (first 1)
n("Equal", ["Vh", "eight16"], "eight", [1, 1, N, N], BOOL); n("Cast", ["eight"], "eightf", [1, 1, N, N], F16, to=F16)
n("ReduceMax", ["eightf"], "erow", [1, 1, N, 1], F16, axes=[3], keepdims=1)
n("ReduceMax", ["eightf"], "ecol", [1, 1, 1, N], F16, axes=[2], keepdims=1)
n("ArgMax", ["erow"], "Ri", [1, 1, 1, 1], I64, axis=2, keepdims=1); n("Cast", ["Ri"], "Rf", [1, 1, 1, 1], F16, to=F16)
n("ArgMax", ["ecol"], "Ci", [1, 1, 1, 1], I64, axis=3, keepdims=1); n("Cast", ["Ci"], "Cf", [1, 1, 1, 1], F16, to=F16)
n("Add", ["Rf", "one16"], "R1", [1, 1, 1, 1], F16); n("Add", ["Cf", "one16"], "C1", [1, 1, 1, 1], F16)

# left/right column-group masks; per-row max over each group (excludes the 8-block cols C,C+1)
n("Less", ["iotaC", "Cf"], "cL", [1, 1, 1, N], BOOL); n("Cast", ["cL"], "cLf", [1, 1, 1, N], F16, to=F16)
n("Greater", ["iotaC", "C1"], "cR", [1, 1, 1, N], BOOL); n("Cast", ["cR"], "cRf", [1, 1, 1, N], F16, to=F16)
n("Mul", ["Vh", "cLf"], "VcL", [1, 1, N, N], F16); n("ReduceMax", ["VcL"], "leftV", [1, 1, N, 1], F16, axes=[3], keepdims=1)
n("Mul", ["Vh", "cRf"], "VcR", [1, 1, N, N], F16); n("ReduceMax", ["VcR"], "rightV", [1, 1, N, 1], F16, axes=[3], keepdims=1)

# top/bottom row-group masks; quadrant colors
n("Less", ["iotaR", "Rf"], "rT", [1, 1, N, 1], BOOL); n("Cast", ["rT"], "rTf", [1, 1, N, 1], F16, to=F16)
n("Greater", ["iotaR", "R1"], "rB", [1, 1, N, 1], BOOL); n("Cast", ["rB"], "rBf", [1, 1, N, 1], F16, to=F16)
n("Mul", ["leftV", "rTf"], "ulm", [1, 1, N, 1], F16); n("ReduceMax", ["ulm"], "UL", [1, 1, 1, 1], F16, axes=[2], keepdims=1)
n("Mul", ["leftV", "rBf"], "dlm", [1, 1, N, 1], F16); n("ReduceMax", ["dlm"], "DL", [1, 1, 1, 1], F16, axes=[2], keepdims=1)
n("Mul", ["rightV", "rTf"], "urm", [1, 1, N, 1], F16); n("ReduceMax", ["urm"], "UR", [1, 1, 1, 1], F16, axes=[2], keepdims=1)
n("Mul", ["rightV", "rBf"], "drm", [1, 1, N, 1], F16); n("ReduceMax", ["drm"], "DR", [1, 1, 1, 1], F16, axes=[2], keepdims=1)

# place colors at the 2x2 (R,C) via outer products of Equal(iota, corner)
n("Equal", ["iotaR", "Rf"], "rE0", [1, 1, N, 1], BOOL); n("Cast", ["rE0"], "rE0f", [1, 1, N, 1], F16, to=F16)
n("Equal", ["iotaR", "R1"], "rE1", [1, 1, N, 1], BOOL); n("Cast", ["rE1"], "rE1f", [1, 1, N, 1], F16, to=F16)
n("Equal", ["iotaC", "Cf"], "cE0", [1, 1, 1, N], BOOL); n("Cast", ["cE0"], "cE0f", [1, 1, 1, N], F16, to=F16)
n("Equal", ["iotaC", "C1"], "cE1", [1, 1, 1, N], BOOL); n("Cast", ["cE1"], "cE1f", [1, 1, 1, N], F16, to=F16)
n("Mul", ["UL", "cE0f"], "tA", [1, 1, 1, N], F16); n("Mul", ["UR", "cE1f"], "tB", [1, 1, 1, N], F16)
n("Add", ["tA", "tB"], "topRow", [1, 1, 1, N], F16)
n("Mul", ["DL", "cE0f"], "bA", [1, 1, 1, N], F16); n("Mul", ["DR", "cE1f"], "bB", [1, 1, 1, N], F16)
n("Add", ["bA", "bB"], "botRow", [1, 1, 1, N], F16)
n("Mul", ["rE0f", "topRow"], "outT", [1, 1, N, N], F16); n("Mul", ["rE1f", "botRow"], "outB", [1, 1, N, N], F16)
n("Add", ["outT", "outB"], "outV", [1, 1, N, N], F16)

# value+1 collapse, pad, equal palette
n("Add", ["outV", "one16"], "Vp1", [1, 1, N, N], F16)
n("Pad", ["Vp1", "pad30"], "padded", [1, 1, 30, 30], F16)
n("Equal", ["padded", "palp1"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t342", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task342_quadcollapse.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task342.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
