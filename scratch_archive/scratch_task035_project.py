"""task035: a solid colour-8 rectangle block; single-cell colour markers sit outside
it, each aligned (same row or col) with the block. Each marker projects its colour
onto the block-perimeter cell its ray hits. Markers/bg/rest unchanged. 10x10.
See notes/task035.md."""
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

ini(np.arange(0, 10), F32, "wv")
ini(np.eye(30)[:N], F32, "Esel")
ini(np.arange(0, 10).reshape(1, 10, 1, 1), F16, "pal")
for nm, v in [("c8", 8.), ("half", .5), ("big", 100.)]:
    ini(np.float16(v), F16, nm)
ini(np.arange(N).reshape(N, 1), F16, "iotaR")     # (N,1)
ini(np.arange(N).reshape(1, N), F16, "iotaC")     # (1,N)
ini([N, N], I64, "shNN"); ini([1, 1, N, N], I64, "sh11NN")
ini([0], I64, "ax0"); ini([1], I64, "ax1")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

n("Einsum", ["input", "wv", "Esel", "Esel"], "Ve", [1, N, N], F32, equation="nkij,k,pi,qj->npq")
n("Cast", ["Ve"], "Vef", [1, N, N], F16, to=F16)
n("Reshape", ["Vef", "shNN"], "V", [N, N], F16)

# block (colour 8) bbox
n("Equal", ["V", "c8"], "blk", [N, N], BOOL)
n("Cast", ["blk"], "blkf", [N, N], F16, to=F16)
n("ReduceMax", ["blkf"], "rowhas", [N, 1], F16, axes=[1], keepdims=1)
n("ReduceMax", ["blkf"], "colhas", [1, N], F16, axes=[0], keepdims=1)
n("Mul", ["iotaR", "rowhas"], "rterm", [N, 1], F16)
n("Greater", ["rowhas", "half"], "rhasb", [N, 1], BOOL)
n("Where", ["rhasb", "rterm", "big"], "rtop", [N, 1], F16)
n("ReduceMin", ["rtop"], "bt", [1, 1], F16, axes=[0, 1], keepdims=1)
n("ReduceMax", ["rterm"], "bb", [1, 1], F16, axes=[0, 1], keepdims=1)
n("Mul", ["iotaC", "colhas"], "cterm", [1, N], F16)
n("Greater", ["colhas", "half"], "chasb", [1, N], BOOL)
n("Where", ["chasb", "cterm", "big"], "clft", [1, N], F16)
n("ReduceMin", ["clft"], "bl", [1, 1], F16, axes=[0, 1], keepdims=1)
n("ReduceMax", ["cterm"], "br", [1, 1], F16, axes=[0, 1], keepdims=1)

# markers (non-bg, non-block) coloured value plane
n("Greater", ["V", "half"], "nz", [N, N], BOOL)
n("Not", ["blk"], "nblk", [N, N], BOOL)
n("And", ["nz", "nblk"], "mark", [N, N], BOOL)
n("Cast", ["mark"], "markf", [N, N], F16, to=F16)
n("Mul", ["V", "markf"], "markV", [N, N], F16)

# four directional projections -> per-row / per-col marker colour
n("Less", ["iotaC", "bl"], "lmask", [1, N], BOOL); n("Cast", ["lmask"], "lmaskf", [1, N], F16, to=F16)
n("Mul", ["markV", "lmaskf"], "lV", [N, N], F16); n("ReduceSum", ["lV", "ax1"], "lproj", [N, 1], F16, keepdims=1)
n("Greater", ["iotaC", "br"], "rmask", [1, N], BOOL); n("Cast", ["rmask"], "rmaskf", [1, N], F16, to=F16)
n("Mul", ["markV", "rmaskf"], "rV", [N, N], F16); n("ReduceSum", ["rV", "ax1"], "rproj", [N, 1], F16, keepdims=1)
n("Less", ["iotaR", "bt"], "tmask", [N, 1], BOOL); n("Cast", ["tmask"], "tmaskf", [N, 1], F16, to=F16)
n("Mul", ["markV", "tmaskf"], "tV", [N, N], F16); n("ReduceSum", ["tV", "ax0"], "tproj", [1, N], F16, keepdims=1)
n("Greater", ["iotaR", "bb"], "bmask", [N, 1], BOOL); n("Cast", ["bmask"], "bmaskf", [N, 1], F16, to=F16)
n("Mul", ["markV", "bmaskf"], "bV", [N, N], F16); n("ReduceSum", ["bV", "ax0"], "bproj", [1, N], F16, keepdims=1)

# place each projection onto its block edge -> overlay
n("Equal", ["iotaC", "bl"], "colL", [1, N], BOOL); n("Cast", ["colL"], "colLf", [1, N], F16, to=F16)
n("Mul", ["lproj", "colLf"], "cL", [N, N], F16)
n("Equal", ["iotaC", "br"], "colR", [1, N], BOOL); n("Cast", ["colR"], "colRf", [1, N], F16, to=F16)
n("Mul", ["rproj", "colRf"], "cR", [N, N], F16)
n("Equal", ["iotaR", "bt"], "rowT", [N, 1], BOOL); n("Cast", ["rowT"], "rowTf", [N, 1], F16, to=F16)
n("Mul", ["tproj", "rowTf"], "cT", [N, N], F16)
n("Equal", ["iotaR", "bb"], "rowB", [N, 1], BOOL); n("Cast", ["rowB"], "rowBf", [N, 1], F16, to=F16)
n("Mul", ["bproj", "rowBf"], "cB", [N, N], F16)
n("Add", ["cL", "cR"], "o1", [N, N], F16); n("Add", ["cT", "cB"], "o2", [N, N], F16)
n("Add", ["o1", "o2"], "overlay", [N, N], F16)
n("Greater", ["overlay", "half"], "ovb", [N, N], BOOL)
n("Where", ["ovb", "overlay", "V"], "outV", [N, N], F16)

n("Reshape", ["outV", "sh11NN"], "outV4", [1, 1, N, N], F16)
n("Equal", ["outV4", "pal"], "oh", [1, 10, N, N], BOOL)
n("Pad", ["oh", "pad30"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t035", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task035_project.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task035.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
    elif len(bad) < 6: bad.append(i)
print(f"ORT exact: {ok}/{len(ex)}  fails {bad}")
res = scorer.evaluate(m, d, run_examples=True)
print(f"cost={res['cost']} points={res['points']:.3f} ready={res['ready']}")
