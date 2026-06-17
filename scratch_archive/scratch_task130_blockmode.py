"""task130: fixed 9x9 -> 3x3. The 9x9 is a 3x3 array of 3x3 blocks; each block is a near-uniform
color with at most one noise cell. Output[a,b] = the DOMINANT (most-frequent) color of block(a,b).
RULE (verified 265/265, 0 ties). Banked cost 4140 (full value-plane net); rebuilt in ONE-HOT space
so the 1800B value-Pad is never paid.

Construction (work directly in the one-hot (1,10,30,30) input):
- BR (3,30): BR[a,i]=1 iff i in block-row a (rows 0-8 -> 3 blocks; i>=9 -> 0).
- blockcount = Einsum('nkij,ai,bj->nkab', input, BR, BR) -> (1,10,3,3): per-channel per-block cell
  count. maxcount = ReduceMax over channels. domonehot = Equal(blockcount, maxcount) -> the
  one-hot dominant color per block (unique max -> exactly one channel set).
- output = Pad(domonehot, [..,27,27]) directly -> (1,10,30,30) (free: writes to 'output';
  out-of-grid cells pad to all-zero, exactly the spec). See notes/task130.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64, U8 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64, TP.UINT8
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64, U8: np.uint8}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs

BR = np.zeros((3, 30), np.float32)
for a in range(3):
    for i in range(3): BR[a, 3 * a + i] = 1
ini(BR, F32, "BR")
ini([0, 0, 0, 0, 0, 0, 30 - 3, 30 - 3], I64, "pad30")

n("Einsum", ["input", "BR", "BR"], "blockcount", [1, 10, 3, 3], F32, equation="nkij,ai,bj->nkab")
n("ReduceMax", ["blockcount"], "maxcount", [1, 1, 3, 3], F32, axes=[1], keepdims=1)
n("Equal", ["blockcount", "maxcount"], "domb", [1, 10, 3, 3], BOOL)
n("Cast", ["domb"], "domu8", [1, 10, 3, 3], U8, to=U8)
n("Pad", ["domu8", "pad30"], "output", [1, 10, 30, 30], U8)

g = H.make_graph(nodes, "t130", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", U8, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task130_blockmode.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task130.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
