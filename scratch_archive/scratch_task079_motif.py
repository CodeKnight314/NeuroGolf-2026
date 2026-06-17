"""task079: 14x14 holds scattered isolated 3x3 monochrome stamps; output 3x3 =
the stamp pattern (in its colour) that occurs MOST often.
Per-colour isolated-cluster conv (+1 centre 3x3, -9 ring, grouped over the 9 colour
planes so each ring only counts same-colour cells) gives one peak per stamp; count
peaks per colour -> ArgMax winner; crop its top-most/left-most stamp from the V plane.
Built in f16 with an Einsum-crop to 14x14 (no 30x30 plane) and a V-domain 3x3 crop
(no fat 10-channel Gather). See notes/task079.md."""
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

kern1 = np.full((1, 5, 5), -9.0, np.float32); kern1[0, 1:4, 1:4] = 1.0   # isolated-cluster detector
kern9 = np.broadcast_to(kern1, (9, 1, 5, 5))                             # grouped: one per colour plane
ini(np.arange(1, 11), F32, "wv")
ini(np.eye(30)[:14], F32, "Esel")                                  # (14,30) crop selector
ini(kern9, F16, "kern9")
ini(np.arange(1, 11).reshape(1, 10, 1, 1), F16, "pal")             # re-one-hot palette (colour+1)
ini(np.arange(2, 11).reshape(1, 9, 1, 1), F16, "pal9")             # colour+1 for colours 1..9 (chan axis)
for nm, v in [("half", .5), ("oh", 1.5)]:
    ini(np.float16(v), F16, nm)
ini([0, 1, 2], I64, "i012")
ini([1, 1, 14, 14], I64, "sh1114"); ini([1, 12], I64, "sh112"); ini([1], I64, "one1")
ini([2, 3], I64, "rsaxes")
ini([0, 0, 0, 0, 0, 0, 27, 27], I64, "pad27")

# value plane cropped to 14x14 (colour+1), no 30x30 intermediate
n("Einsum", ["input", "wv", "Esel", "Esel"], "Ve", [1, 14, 14], F32, equation="nkij,k,pi,qj->npq")
n("Cast", ["Ve"], "Vef", [1, 14, 14], F16, to=F16)
n("Reshape", ["Vef", "sh1114"], "V", [1, 1, 14, 14], F16)

# per-colour planes -> grouped isolated-cluster conv -> one peak per stamp per colour
n("Equal", ["V", "pal9"], "Mc", [1, 9, 14, 14], BOOL)
n("Cast", ["Mc"], "Mcf", [1, 9, 14, 14], F16, to=F16)
n("Conv", ["Mcf", "kern9"], "conv9", [1, 9, 12, 12], F16, group=9, pads=[1, 1, 1, 1])
n("Greater", ["conv9", "half"], "peaks9", [1, 9, 12, 12], BOOL)
n("Cast", ["peaks9"], "p9f", [1, 9, 12, 12], F16, to=F16)

# count peaks per colour -> winning colour channel
n("ReduceSum", ["p9f", "rsaxes"], "counts", [1, 9, 1, 1], F16, keepdims=1)
n("ArgMax", ["counts"], "wc", [1, 1, 1, 1], I64, axis=1, keepdims=1)
n("Reshape", ["wc", "one1"], "wcidx", [1], I64)
n("Gather", ["p9f", "wcidx"], "pw", [1, 1, 12, 12], F16, axis=1)

# top-most / left-most peak of the winning colour
n("ReduceMax", ["pw"], "rmax", [1, 1, 12, 1], F16, axes=[3], keepdims=1)
n("Reshape", ["rmax", "sh112"], "rsq", [1, 12], F16)
n("ArgMax", ["rsq"], "r0", [1], I64, axis=1, keepdims=0)
n("Gather", ["pw", "r0"], "grow", [1, 1, 1, 12], F16, axis=2)
n("Reshape", ["grow", "sh112"], "gsq", [1, 12], F16)
n("ArgMax", ["gsq"], "c0", [1], I64, axis=1, keepdims=0)
n("Add", ["r0", "i012"], "r3", [3], I64)
n("Add", ["c0", "i012"], "c3", [3], I64)

# crop the 3x3 stamp from the V plane, re-one-hot, pad to 30
n("Gather", ["V", "r3"], "Vr", [1, 1, 3, 14], F16, axis=2)
n("Gather", ["Vr", "c3"], "Vc", [1, 1, 3, 3], F16, axis=3)
n("Equal", ["Vc", "pal"], "out33", [1, 10, 3, 3], BOOL)
n("Pad", ["out33", "pad27"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t079", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task079_motif.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task079.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
