"""task297: row0 = W-colour header, row1 = solid colour-5 bar; BELOW the bar each
row (2+k) is filled uniformly with header[k mod W] (vertical periodic tiling of the
header sequence). Variable size up to 14x6. Rows below the bar are blank in the
input but still in-grid (value-0 cells carry channel-0). Cropped 14 rows x 7 cols.
See notes/task297.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
NR, NC = 14, 7
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs

ini(np.arange(0, 10), F32, "wv")            # value weights
ini(np.ones(10), F32, "wones")              # presence weights (in-grid count)
ini(np.eye(30)[:NR], F32, "Er")             # row crop (NR,30)
ini(np.eye(30)[:NC], F32, "Ec")             # col crop (NC,30)
ini(np.arange(0, 10).reshape(1, 10, 1, 1), F16, "pal")
ini(np.float16(-1.0), F16, "neg1"); ini(np.float32(0.5), F32, "half32"); ini(np.float16(0.5), F16, "halfh")
ini(np.arange(NR).astype(np.int64), I64, "iotaR")   # (NR,)
ini([2], I64, "two"); ini([1], I64, "one"); ini([0], I64, "axz")
ini([NR, NC], I64, "shRC"); ini([1, 1, NR, NC], I64, "sh11RC")
ini([NC], I64, "shC"); ini([NR, 1], I64, "shR1")
ini([0], I64, "z0"); ini([1], I64, "z1")
ini([0, 0, 0, 0, 0, 0, 30 - NR, 30 - NC], I64, "pad30")

# value plane V (NR x NC) and in-grid presence plane, cropped via Einsum
n("Einsum", ["input", "wv", "Er", "Ec"], "Ve", [1, NR, NC], F32, equation="nkij,k,pi,qj->npq")
n("Einsum", ["input", "wones", "Er", "Ec"], "Ge", [1, NR, NC], F32, equation="nkij,k,pi,qj->npq")
n("Cast", ["Ve"], "Vef", [1, NR, NC], F16, to=F16)
n("Reshape", ["Vef", "shRC"], "V", [NR, NC], F16)
n("Greater", ["Ge", "half32"], "ingrid3", [1, NR, NC], BOOL)
n("Reshape", ["ingrid3", "shRC"], "ingrid", [NR, NC], BOOL)

# header (row 0) values, and W = count of nonzero header cells
n("Slice", ["V", "z0", "z1", "z0"], "hdr2d", [1, NC], F16)   # V[0:1, :]
n("Reshape", ["hdr2d", "shC"], "hdr", [NC], F16)
n("Greater", ["hdr", "halfh"], "hdrnz", [NC], BOOL)
n("Cast", ["hdrnz"], "hdrnzf", [NC], F32, to=F32)
n("ReduceSum", ["hdrnzf", "axz"], "Wf", [1], F32, keepdims=1)
n("Cast", ["Wf"], "W", [1], I64, to=I64)

# per-row tile index: (r-2) mod W ; gather header colour
n("Sub", ["iotaR", "two"], "km", [NR], I64)
n("Mod", ["km", "W"], "idx", [NR], I64)
n("Gather", ["hdr", "idx"], "gat", [NR], F16, axis=0)
n("Reshape", ["gat", "shR1"], "gcol", [NR, 1], F16)

# rows 0,1 keep original (header + bar); rows >=2 use the tiled colour
n("LessOrEqual", ["iotaR", "one"], "rmask", [NR], BOOL)
n("Reshape", ["rmask", "shR1"], "rmask1", [NR, 1], BOOL)
n("Where", ["rmask1", "V", "gcol"], "combined", [NR, NC], F16)
n("Where", ["ingrid", "combined", "neg1"], "masked", [NR, NC], F16)
n("Reshape", ["masked", "sh11RC"], "masked4", [1, 1, NR, NC], F16)
n("Equal", ["masked4", "pal"], "oh", [1, 10, NR, NC], BOOL)
n("Pad", ["oh", "pad30"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t297", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task297_tilehdr.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task297.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
