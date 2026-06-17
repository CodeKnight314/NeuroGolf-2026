"""task168: each L-corner (cell with exactly 2 perpendicular same-colour neighbours)
shoots a diagonal ray in its OPENING direction (= sum of the two arm vectors),
skipping the first adjacent cell, filling to the grid edge in that colour.
Rays are disjoint (verified) -> smear each direction with ONE Conv (kernel = 1s along
the anti-diagonal at offsets 2..9) and composite with Add. 10x10. See notes/task168.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
N = 10
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64}
_cache = {}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs
def _const(vals, nm):                          # cache an int64 1-D const
    key = tuple(vals)
    if key not in _cache:
        _cache[key] = ini(list(vals), I64, nm + "_" + "_".join(map(str, vals)))
    return _cache[key]
def shift(src, a, b, k, out):                  # result[r,c]=src[r-k*a,c-k*b], zero-fill, (N,N) f16
    begin0, end0 = (k if a > 0 else 0), (k if a < 0 else 0)
    begin1, end1 = (k if b > 0 else 0), (k if b < 0 else 0)
    pads = _const([begin0, begin1, end0, end1], "pad")
    n("Pad", [src, pads], out + "_p", [N + begin0 + end0, N + begin1 + end1], F16)
    s0, s1 = (k if a < 0 else 0), (k if b < 0 else 0)
    st = _const([s0, s1], "st"); en = _const([s0 + N, s1 + N], "en"); ax = _const([0, 1], "ax")
    n("Slice", [out + "_p", st, en, ax], out, [N, N], F16)
    return out

# diagonal smear kernels: out[r,c] = sum_{k=2..9} Ccol[r-k*a, c-k*b]
def smear_kernel(a, b):
    K = np.zeros((1, 1, 19, 19), np.float32)
    for k in range(2, N):
        K[0, 0, 9 - k * a, 9 - k * b] = 1.0
    return K

ini(np.arange(0, 10), F32, "wv")                          # value weights -> V = colour
ini(np.eye(30)[:N], F32, "Esel")                          # (N,30) crop selector
ini(np.arange(0, 10).reshape(1, 10, 1, 1), F16, "pal")    # re-one-hot (channel k = colour k)
ini(np.float16(0.5), F16, "half")
ini([1, 1, N, N], I64, "sh11NN"); ini([N, N], I64, "shNN")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")
DIRS = {"ur": (-1, 1), "ul": (-1, -1), "dr": (1, 1), "dl": (1, -1)}
for nm, (a, b) in DIRS.items():
    ini(smear_kernel(a, b), F16, "K" + nm)

# value plane (colour) cropped to NxN
n("Einsum", ["input", "wv", "Esel", "Esel"], "Ve", [1, N, N], F32, equation="nkij,k,pi,qj->npq")
n("Cast", ["Ve"], "Vef", [1, N, N], F16, to=F16)
n("Reshape", ["Vef", "shNN"], "V", [N, N], F16)
n("Greater", ["V", "half"], "pos", [N, N], BOOL)

# neighbour-same masks
for nbn, (a, b) in [("up", (-1, 0)), ("dn", (1, 0)), ("lt", (0, -1)), ("rt", (0, 1))]:
    shift("V", -a, -b, 1, "V" + nbn)                       # neighbour value plane (V[r+a,c+b])
    n("Equal", ["V", "V" + nbn], "eq" + nbn, [N, N], BOOL)
    n("And", ["eq" + nbn, "pos"], "s_" + nbn, [N, N], BOOL)
    n("Not", ["s_" + nbn], "n_" + nbn, [N, N], BOOL)

# corner masks (one per opening diagonal) + colour-carrying plane + Conv smear
CORNERS = {"ur": ("s_up", "s_rt", "n_dn", "n_lt"), "ul": ("s_up", "s_lt", "n_dn", "n_rt"),
           "dr": ("s_dn", "s_rt", "n_up", "n_lt"), "dl": ("s_dn", "s_lt", "n_up", "n_rt")}
rays = []
for nm, (p, q, r2, s) in CORNERS.items():
    n("And", [p, q], "c1_" + nm, [N, N], BOOL)
    n("And", [r2, s], "c2_" + nm, [N, N], BOOL)
    n("And", ["c1_" + nm, "c2_" + nm], "cor_" + nm, [N, N], BOOL)
    n("Cast", ["cor_" + nm], "corf_" + nm, [N, N], F16, to=F16)
    n("Mul", ["V", "corf_" + nm], "ccol_" + nm, [N, N], F16)        # corner colour at corners
    n("Reshape", ["ccol_" + nm, "sh11NN"], "ccol4_" + nm, [1, 1, N, N], F16)
    n("Conv", ["ccol4_" + nm, "K" + nm], "ray_" + nm, [1, 1, N, N], F16, pads=[9, 9, 9, 9])
    rays.append("ray_" + nm)

# composite: V + all 4 rays (disjoint -> Add is exact)
n("Reshape", ["V", "sh11NN"], "V4", [1, 1, N, N], F16)
acc = "V4"
for i, rr in enumerate(rays):
    nxt = "acc%d" % i if i < len(rays) - 1 else "outV"
    n("Add", [acc, rr], nxt, [1, 1, N, N], F16); acc = nxt

# re-one-hot at NxN, pad to 30
n("Equal", ["outV", "pal"], "oh", [1, 10, N, N], BOOL)
n("Pad", ["oh", "pad30"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t168", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task168_corners.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task168.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
