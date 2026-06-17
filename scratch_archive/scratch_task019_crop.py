"""task019: output = input tiled 2x2 (block replication out[r,c]=in[r%H,c%W]), then every EMPTY
in-grid cell with a diagonally-adjacent NONZERO cell (in the tiled grid; dilation crosses seams)
becomes color 8. Input never has 8. Output is 2H x 2W; max input 6x6 -> output <=12x12, so build
at N=12 (the banked net wasted the full 30x30 frame). See notes/task019.md."""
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

E = np.eye(30, dtype=np.float32)[:N]
ini(E, F32, "E")
ini(np.arange(1, 11).reshape(1, 10).astype(np.float32), F32, "wp1")   # value+1 (in-grid bg=1)
ini(np.ones((1, 10), np.float32), F32, "w_all")
ini(np.arange(N).astype(np.float32), F32, "iota")                    # (12,)
ini(np.float32(0.5), F32, "half"); ini(np.float32(1.0), F32, "one"); ini(np.float32(9.0), F32, "nine")
ini(np.float32(1.5), F32, "onehalf")
ini(np.array([[[[1, 0, 1], [0, 0, 0], [1, 0, 1]]]], np.float16), F16, "kdiag")
ini(np.float16(0.5), F16, "half16")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float32), F32, "pal")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")
ini([1, 2], I64, "ax12")

# value+1 plane (1,1,N,N): in-grid bg=1, color k -> k+1, out-of-grid=0
n("Einsum", ["input", "wp1", "E", "E"], "V0", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")

# grid H, W from all-channel occupancy
n("Einsum", ["input", "w_all", "E"], "rowall", [1, 1, N], F32, equation="nkij,ck,pi->ncp")
n("Einsum", ["input", "w_all", "E"], "colall", [1, 1, N], F32, equation="nkij,ck,qj->ncq")
n("Greater", ["rowall", "half"], "rb", [1, 1, N], BOOL)
n("Greater", ["colall", "half"], "cb", [1, 1, N], BOOL)
n("Cast", ["rb"], "rbf", [1, 1, N], F32, to=F32)
n("Cast", ["cb"], "cbf", [1, 1, N], F32, to=F32)
n("ReduceSum", ["rbf", "ax12"], "Hf", [1], F32, keepdims=0)
n("ReduceSum", ["cbf", "ax12"], "Wf", [1], F32, keepdims=0)

# tiling indices: idx[r] = r - H*(r>=H) = r%H for r<2H, points to out-of-grid (0) for r>=2H
n("GreaterOrEqual", ["iota", "Hf"], "rge", [N], BOOL)
n("Cast", ["rge"], "rgef", [N], F32, to=F32)
n("Mul", ["Hf", "rgef"], "rsub", [N], F32)
n("Sub", ["iota", "rsub"], "rIdxf", [N], F32)
n("Cast", ["rIdxf"], "rIdx", [N], I64, to=I64)
n("GreaterOrEqual", ["iota", "Wf"], "cge", [N], BOOL)
n("Cast", ["cge"], "cgef", [N], F32, to=F32)
n("Mul", ["Wf", "cgef"], "csub", [N], F32)
n("Sub", ["iota", "csub"], "cIdxf", [N], F32)
n("Cast", ["cIdxf"], "cIdx", [N], I64, to=I64)

# tile via Gather on rows then cols
n("Gather", ["V0", "rIdx"], "Vr", [1, 1, N, N], F32, axis=2)
n("Gather", ["Vr", "cIdx"], "Vt", [1, 1, N, N], F32, axis=3)

# diagonal-8 dilation: empty in-grid cell (Vt==1) with a diagonal nonzero (Vt>1.5) neighbor -> 8
n("Greater", ["Vt", "onehalf"], "cmask", [1, 1, N, N], BOOL)
n("Cast", ["cmask"], "cmaskf", [1, 1, N, N], F16, to=F16)
n("Conv", ["cmaskf", "kdiag"], "diag", [1, 1, N, N], F16, pads=[1, 1, 1, 1])
n("Greater", ["diag", "half16"], "hasdiag", [1, 1, N, N], BOOL)
n("Equal", ["Vt", "one"], "empty", [1, 1, N, N], BOOL)
n("And", ["empty", "hasdiag"], "is8", [1, 1, N, N], BOOL)
n("Where", ["is8", "nine", "Vt"], "Vfin", [1, 1, N, N], F32)

# re-one-hot against value+1 palette (1..10); out-of-grid Vt=0 matches nothing -> all-zero
n("Equal", ["Vfin", "pal"], "oh", [1, 10, N, N], BOOL)
n("Pad", ["oh", "pad30"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t019", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task019_crop.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task019.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
