"""task033: 17x17 grid = 3x3 array of 5x5 cells split by colour-S separator lines.
Template T = OR-fold (union) of all 9 cells. Output fills every cell to T:
original mark colour kept, empty template positions painted S. Separators stay S.
Build V-domain, crop to 17x17 via Einsum (no 30x30 f32 plane), fold on packed 15x15.
See notes/task033.md."""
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

keep = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16]            # non-separator indices
rowidx = [0, 1, 2, 3, 4, 0, 5, 6, 7, 8, 9, 0, 10, 11, 12, 13, 14]     # packed(15)->17 expand
sepmask = np.zeros((17, 17), bool)
sepmask[5, :] = 1; sepmask[11, :] = 1; sepmask[:, 5] = 1; sepmask[:, 11] = 1

ini(np.arange(1, 11), F32, "wv")                                     # value weights (colour+1)
ini(np.eye(30)[:17], F32, "Esel")                                    # (17,30) row/col selector
ini(np.arange(1, 11).reshape(1, 10, 1, 1), F16, "pal")               # re-one-hot palette
for nm, v in [("c1", 1.), ("half", .5), ("oh", 1.5)]:
    ini(np.float16(v), F16, nm)
ini(keep, I64, "keep"); ini(rowidx, I64, "ridx"); ini([5], I64, "i5")
ini(sepmask, BOOL, "sepm")
ini([17, 17], I64, "sh1717"); ini([3, 5, 3, 5], I64, "sh3535"); ini([15, 15], I64, "sh1515")
ini([1, 1, 17, 17], I64, "sh1117"); ini([0, 0, 0, 0, 0, 0, 13, 13], I64, "pad30")

# --- value plane cropped to 17x17 directly (no 30x30 f32 intermediate) ---
n("Einsum", ["input", "wv", "Esel", "Esel"], "Ve", [1, 17, 17], F32, equation="nkij,k,pi,qj->npq")
n("Cast", ["Ve"], "Vef", [1, 17, 17], F16, to=F16)
n("Reshape", ["Vef", "sh1717"], "V", [17, 17], F16)

# separator colour value (V-domain = S+1), taken at separator intersection (5,5)
n("Gather", ["V", "i5"], "Vr5", [1, 17], F16, axis=0)
n("Gather", ["Vr5", "i5"], "Sv", [1, 1], F16, axis=1)

# pack out the separators -> 15x15
n("Gather", ["V", "keep"], "Vpr", [15, 17], F16, axis=0)
n("Gather", ["Vpr", "keep"], "Vp", [15, 15], F16, axis=1)
n("Greater", ["Vp", "oh"], "MARKp", [15, 15], BOOL)                   # non-bg cell marks
n("Cast", ["MARKp"], "MARKpf", [15, 15], F16, to=F16)

# OR-fold the 3x3 cells -> 5x5 template, broadcast back to 15x15
n("Reshape", ["MARKpf", "sh3535"], "B", [3, 5, 3, 5], F16)
n("ReduceMax", ["B"], "Tmax", [1, 5, 1, 5], F16, axes=[0, 2], keepdims=1)
n("Expand", ["Tmax", "sh3535"], "Tex", [3, 5, 3, 5], F16)
n("Reshape", ["Tex", "sh1515"], "TILEf", [15, 15], F16)
n("Greater", ["TILEf", "half"], "TILEp", [15, 15], BOOL)

# fill: mark? Vp : (template? S : bg=1)
n("Where", ["TILEp", "Sv", "c1"], "inner", [15, 15], F16)
n("Where", ["MARKp", "Vp", "inner"], "pout", [15, 15], F16)

# expand packed 15x15 back to 17x17, re-insert separator lines as S
n("Gather", ["pout", "ridx"], "g1", [17, 15], F16, axis=0)
n("Gather", ["g1", "ridx"], "g2", [17, 17], F16, axis=1)
n("Where", ["sepm", "Sv", "g2"], "final17", [17, 17], F16)

# pad to 30x30 and re-one-hot
n("Reshape", ["final17", "sh1117"], "f4", [1, 1, 17, 17], F16)
n("Pad", ["f4", "pad30"], "f30", [1, 1, 30, 30], F16)
n("Equal", ["f30", "pal"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t033", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task033_unionfold.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task033.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
print(f"cost={res['cost']} points={res['points']:.3f} ready={res['ready']}")
