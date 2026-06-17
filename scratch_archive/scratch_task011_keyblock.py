"""task011: 11x11 = 3x3 array of 3x3 blocks split by color-5 separators (rows/cols 3,7). Every block
holds one each of {2,3,4,6}; 8 of the 9 blocks also contain a single 8. The unique block with NO 8
is the KEY: the output is that key block UPSCALED 3x (each cell -> a solid 3x3 block) with the
separators re-added. Equivalently output block (i,j) is solid-filled with keyblock[i,j]. Verified
267/267 numpy (exactly one no-8 block always). Fixed 11x11 (banked cost 19405).

Construction (all block-structured Einsums with constant selector matrices):
- BR (3,11): BR[a,r]=1 iff r in block-row a's rows {4a,4a+1,4a+2}. RA (3,3,11): RA[a,i,r]=1 iff
  r==4a+i (exact cell selector).
- block8 = Einsum('nmrc,ar,bc->nmab', (V==8), BR, BR); keysel = (block8==0) (the no-8 block).
- keyblock[i,j] = Einsum('nmab,nmrc,air,bjc->nmij', keysel, V, RA, RA) = V at the key block's local
  (i,j) (RA picks exact rows/cols, keysel picks the block).
- out = Einsum('nmij,ir,jc->nmrc', keyblock, BR, BR) (fills each block solid) + 5*sepmask. value+1,
  Pad, Equal palette. See notes/task011.md."""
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

BR = np.zeros((3, 11), np.float16)
for a in range(3):
    for i in range(3): BR[a, 4 * a + i] = 1
RA = np.zeros((3, 3, 11), np.float16)
for a in range(3):
    for i in range(3): RA[a, i, 4 * a + i] = 1
sep5 = np.zeros((1, 1, 11, 11), np.float16)
sep5[0, 0, [3, 7], :] = 5; sep5[0, 0, :, [3, 7]] = 5

ini(np.eye(30, dtype=np.float32)[:11], F32, "E11")
ini(np.arange(0, 10).reshape(1, 10).astype(np.float32), F32, "ar10")
ini(BR, F16, "BR"); ini(RA, F16, "RA"); ini(sep5, F16, "sep5")
ini(np.float16(8.0), F16, "eight16"); ini(np.float16(0.0), F16, "zero16"); ini(np.float16(1.0), F16, "one16")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float16), F16, "palp1")
ini([0, 0, 0, 0, 0, 0, 30 - 11, 30 - 11], I64, "pad30")

# value plane (11x11)
n("Einsum", ["input", "ar10", "E11", "E11"], "V", [1, 1, 11, 11], F32, equation="nkij,ck,pi,qj->ncpq")
n("Cast", ["V"], "Vh", [1, 1, 11, 11], F16, to=F16)
n("Equal", ["Vh", "eight16"], "m8", [1, 1, 11, 11], BOOL); n("Cast", ["m8"], "m8f", [1, 1, 11, 11], F16, to=F16)

# per-block 8-count -> key block (no 8)
n("Einsum", ["m8f", "BR", "BR"], "block8", [1, 1, 3, 3], F16, equation="nmrc,ar,bc->nmab")
n("Equal", ["block8", "zero16"], "keysel", [1, 1, 3, 3], BOOL); n("Cast", ["keysel"], "keyf", [1, 1, 3, 3], F16, to=F16)

# extract key block content (3x3), then upscale each cell to a solid block + separators
n("Einsum", ["keyf", "Vh", "RA", "RA"], "keyblock", [1, 1, 3, 3], F16, equation="nmab,nmrc,air,bjc->nmij")
n("Einsum", ["keyblock", "BR", "BR"], "out11", [1, 1, 11, 11], F16, equation="nmij,ir,jc->nmrc")
n("Add", ["out11", "sep5"], "out11s", [1, 1, 11, 11], F16)
n("Add", ["out11s", "one16"], "Vp1", [1, 1, 11, 11], F16)
n("Pad", ["Vp1", "pad30"], "padded", [1, 1, 30, 30], F16)
n("Equal", ["padded", "palp1"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t011", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task011_keyblock.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task011.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
