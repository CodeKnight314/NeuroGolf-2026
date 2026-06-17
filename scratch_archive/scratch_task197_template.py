"""task197: one fully-populated REFERENCE row defines a 2-colour structural template
(positions of colour A vs colour B). Every other populated row supplies a new (A,B)
pair via its leading cells; its full-width output = template recoloured with that pair.
out[r,c] = template[c]*A_r + (1-template[c])*B_r. Empty rows -> 0 (A_r=B_r=0).
Variable size up to 14x10; cropped 15x12. See notes/task197.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
NR, NC = 15, 12
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs

ini(np.arange(0, 10), F32, "wv")          # value weights
ini(np.ones(10), F32, "wones")            # presence weights
ini(np.eye(10)[0], F32, "w0")             # channel-0 selector (value-0 cells)
ini(np.eye(30)[:NR], F32, "Er"); ini(np.eye(30)[:NC], F32, "Ec")
ini(np.arange(0, 10).reshape(1, 10, 1, 1), F16, "pal")
ini(np.float32(0.5), F32, "half32"); ini(np.float16(-1.0), F16, "neg1"); ini(np.float16(1.0), F16, "one16")
ini(np.arange(NC).reshape(1, NC).astype(np.int64), I64, "iotaC")
ini([NR, NC], I64, "shRC"); ini([1, 1, NR, NC], I64, "sh11RC")
ini([0], I64, "z0"); ini([1], I64, "z1"); ini([1], I64, "axc"); ini([0], I64, "axr")
ini([0, 0, 0, 0, 0, 0, 30 - NR, 30 - NC], I64, "pad30")

# value, presence, value-0 planes cropped to NRxNC
n("Einsum", ["input", "wv", "Er", "Ec"], "Ve", [1, NR, NC], F32, equation="nkij,k,pi,qj->npq")
n("Einsum", ["input", "wones", "Er", "Ec"], "Ge", [1, NR, NC], F32, equation="nkij,k,pi,qj->npq")
n("Einsum", ["input", "w0", "Er", "Ec"], "Z0e", [1, NR, NC], F32, equation="nkij,k,pi,qj->npq")
n("Cast", ["Ve"], "Vef", [1, NR, NC], F16, to=F16)
n("Reshape", ["Vef", "shRC"], "V", [NR, NC], F16)
n("Reshape", ["Ge", "shRC"], "G", [NR, NC], F32)
n("Reshape", ["Z0e", "shRC"], "Z0", [NR, NC], F32)
n("Greater", ["G", "half32"], "ingrid", [NR, NC], BOOL)

# reference row = the in-grid row with ZERO value-0 cells (fully populated)
n("ReduceSum", ["Z0", "axc"], "zpr", [NR, 1], F32, keepdims=1)     # value-0 count per row
n("ReduceSum", ["G", "axc"], "rfill", [NR, 1], F32, keepdims=1)    # in-grid cell count per row
n("Less", ["zpr", "half32"], "nozero", [NR, 1], BOOL)
n("Greater", ["rfill", "half32"], "ingridrow", [NR, 1], BOOL)
n("And", ["nozero", "ingridrow"], "refsel", [NR, 1], BOOL)
n("Cast", ["refsel"], "refself", [NR, 1], F16, to=F16)
n("Mul", ["refself", "V"], "refmul", [NR, NC], F16)
n("ReduceSum", ["refmul", "axr"], "refrow", [1, NC], F16, keepdims=1)

# A = refrow[0]; template = (refrow == A); notT = 1 - template
n("Slice", ["refrow", "z0", "z1", "axc"], "A", [1, 1], F16)
n("Equal", ["refrow", "A"], "templ", [1, NC], BOOL)
n("Cast", ["templ"], "templf", [1, NC], F16, to=F16)
n("Sub", ["one16", "templf"], "notT", [1, NC], F16)

# first B column fb; A_r = V[:,0]; B_r = V[:,fb]
n("ArgMax", ["notT"], "fb", [1, 1], I64, axis=1, keepdims=1)
n("Equal", ["iotaC", "fb"], "fbmask", [1, NC], BOOL)
n("Cast", ["fbmask"], "fbmaskf", [1, NC], F16, to=F16)
n("Slice", ["V", "z0", "z1", "axc"], "Ar", [NR, 1], F16)
n("Mul", ["V", "fbmaskf"], "vfb", [NR, NC], F16)
n("ReduceSum", ["vfb", "axc"], "Br", [NR, 1], F16, keepdims=1)

# out_val = template*A_r + notT*B_r ; mask to in-grid; re-one-hot
n("Mul", ["templf", "Ar"], "t1", [NR, NC], F16)
n("Mul", ["notT", "Br"], "t2", [NR, NC], F16)
n("Add", ["t1", "t2"], "outv", [NR, NC], F16)
n("Where", ["ingrid", "outv", "neg1"], "masked", [NR, NC], F16)
n("Reshape", ["masked", "sh11RC"], "masked4", [1, 1, NR, NC], F16)
n("Equal", ["masked4", "pal"], "oh", [1, 10, NR, NC], BOOL)
n("Pad", ["oh", "pad30"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t197", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task197_template.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task197.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
