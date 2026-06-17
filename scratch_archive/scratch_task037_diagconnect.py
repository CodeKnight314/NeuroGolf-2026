"""task037: every color appears as EXACTLY 2 cells, diagonally aligned (|dr|==|dc|). Draw the
diagonal segment connecting them (endpoints kept); background unchanged. Segments never cross
(verified 266/266 with simultaneous per-channel drawing). Grids <=10x10 -> build at N=10.

Per-channel, but collapsed to a single value plane before the Pad-to-30 (so the pad costs 1800B,
not 18000B). For each color channel k: bbox via single-axis occupancy einsums; ismain (segment on
main vs anti diagonal) = (rmin-cmin == rmax-cmax) — pure bbox arithmetic, no corner plane;
coord = ismain ? r-c : r+c ; target = ismain ? rmin-cmin : rmin+cmax ; segment = in_bbox &
(coord==target), zeroed for absent colors. outval = sum_k k*segment_k (no crossings -> <=1 term).
See notes/task037.md."""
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
ini(np.ones((1, 10), np.float32), F32, "w_all")
ini(np.arange(N).reshape(1, 1, N, 1).astype(np.float16), F16, "iotaR")
ini(np.arange(N).reshape(1, 1, 1, N).astype(np.float16), F16, "iotaC")
ini(np.arange(0, 10).astype(np.float16), F16, "arangeV")
ini(np.float32(0.5), F32, "half"); ini(np.float16(0.5), F16, "half16"); ini(np.float16(1.0), F16, "one16")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float16), F16, "palp1")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")
ini([1, 10, N, 1], I64, "shR"); ini([1, 10, 1, N], I64, "shC"); ini([1, 1, N, N], I64, "sh_out")
ini(np.arange(30).astype(np.float32), F32, "iota30"); ini([1, 10, 1, 1], I64, "sh_k")

# per-channel row/col occupancy via single-axis einsums (no (1,10,10,10) one-hot materialized)
n("Einsum", ["input", "E"], "roF", [1, 10, N], F32, equation="nkij,pi->nkp")
n("Einsum", ["input", "E"], "coF", [1, 10, N], F32, equation="nkij,qj->nkq")
n("Reshape", ["roF", "shR"], "ro", [1, 10, N, 1], F32)
n("Reshape", ["coF", "shC"], "co", [1, 10, 1, N], F32)
n("Greater", ["ro", "half"], "rb", [1, 10, N, 1], BOOL); n("Cast", ["rb"], "rbf", [1, 10, N, 1], F16, to=F16)
n("Greater", ["co", "half"], "cb", [1, 10, 1, N], BOOL); n("Cast", ["cb"], "cbf", [1, 10, 1, N], F16, to=F16)

# per-channel bbox + present
n("ReduceMax", ["rbf"], "present", [1, 10, 1, 1], F16, axes=[2, 3], keepdims=1)
n("ArgMax", ["rbf"], "rmin_i", [1, 10, 1, 1], I64, axis=2, keepdims=1); n("Cast", ["rmin_i"], "rmin", [1, 10, 1, 1], F16, to=F16)
n("Mul", ["iotaR", "rbf"], "rim", [1, 10, N, 1], F16); n("ReduceMax", ["rim"], "rmax", [1, 10, 1, 1], F16, axes=[2, 3], keepdims=1)
n("ArgMax", ["cbf"], "cmin_i", [1, 10, 1, 1], I64, axis=3, keepdims=1); n("Cast", ["cmin_i"], "cmin", [1, 10, 1, 1], F16, to=F16)
n("Mul", ["iotaC", "cbf"], "cim", [1, 10, 1, N], F16); n("ReduceMax", ["cim"], "cmax", [1, 10, 1, 1], F16, axes=[2, 3], keepdims=1)

# ismain via sum of r*c over the 2 cells: main-diagonal cells give rmin*cmin+rmax*cmax,
# anti-diagonal cells give rmin*cmax+rmax*cmin (smaller); the bbox alone can't tell them apart.
n("Sub", ["rmin", "cmin"], "rmcm", [1, 10, 1, 1], F16)
n("Add", ["rmin", "cmax"], "rpcm", [1, 10, 1, 1], F16)
n("Einsum", ["input", "iota30", "iota30"], "src", [1, 10], F32, equation="nkij,i,j->nk")
n("Reshape", ["src", "sh_k"], "src4", [1, 10, 1, 1], F32); n("Cast", ["src4"], "src16", [1, 10, 1, 1], F16, to=F16)
n("Mul", ["rmin", "cmin"], "p1", [1, 10, 1, 1], F16); n("Mul", ["rmax", "cmax"], "p2", [1, 10, 1, 1], F16)
n("Add", ["p1", "p2"], "mainval", [1, 10, 1, 1], F16)
n("Equal", ["src16", "mainval"], "ismain", [1, 10, 1, 1], BOOL)

# coord = ismain ? (r-c) : (r+c) ; target = ismain ? (rmin-cmin) : (rmin+cmax)
n("Sub", ["iotaR", "iotaC"], "rc", [1, 1, N, N], F16)
n("Add", ["iotaR", "iotaC"], "rpc", [1, 1, N, N], F16)
n("Where", ["ismain", "rc", "rpc"], "coord", [1, 10, N, N], F16)
n("Where", ["ismain", "rmcm", "rpcm"], "target", [1, 10, 1, 1], F16)
n("Equal", ["coord", "target"], "online", [1, 10, N, N], BOOL)

# segment = on-diagonal & row in [rmin,rmax] (column bound is implied on a slope-1 line) & present
n("GreaterOrEqual", ["iotaR", "rmin"], "geR", [1, 10, N, 1], BOOL)
n("LessOrEqual", ["iotaR", "rmax"], "leR", [1, 10, N, 1], BOOL)
n("And", ["geR", "leR"], "inR", [1, 10, N, 1], BOOL)
n("And", ["online", "inR"], "seg", [1, 10, N, N], BOOL)
n("Greater", ["present", "half16"], "present_b", [1, 10, 1, 1], BOOL)
n("And", ["seg", "present_b"], "segm", [1, 10, N, N], BOOL)
n("Cast", ["segm"], "segmf", [1, 10, N, N], F16, to=F16)

# collapse to value plane via k-weighted sum (no crossings -> <=1 term per cell)
n("Einsum", ["segmf", "arangeV"], "outvalF", [1, N, N], F16, equation="nkpq,k->npq")
n("Reshape", ["outvalF", "sh_out"], "outval", [1, 1, N, N], F16)
n("Einsum", ["input", "w_all", "E", "E"], "ingrid", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("Cast", ["ingrid"], "ingridh", [1, 1, N, N], F16, to=F16)
n("Add", ["outval", "one16"], "ov1", [1, 1, N, N], F16)
n("Mul", ["ov1", "ingridh"], "outp1", [1, 1, N, N], F16)
n("Pad", ["outp1", "pad30"], "padded", [1, 1, 30, 30], F16)
n("Equal", ["padded", "palp1"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t037", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task037_diagconnect.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task037.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
