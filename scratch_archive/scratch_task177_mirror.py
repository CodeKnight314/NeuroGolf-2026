"""task177: one shape (nonzero cells) on a 0 background. Output = the shape's bbox content
MIRRORED horizontally (flipped left-right). Verified 265/265. Output maxdim 8.

Build = the crop primitive with a REVERSED column selector: output[k,a,b] = input[k, r0+a, c1-b].
Detection is just the nonzero bbox (Einsum over channels 1..9 -> per-row/col occupancy), much cheaper
than per-color detection. Bounded output (cap=9) -> small selectors + Pad."""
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

ini(np.array([0] + [1]*9, np.float32), F32, "mask19")              # nonzero channels 1..9 (10,)
ini(np.float32(1.0), F32, "one")
ini(np.float32(99.0), F32, "big")
ini(np.float32(29.0), F32, "c29")
ini(np.arange(30).reshape(1, 30).astype(np.float32), F32, "iota1")          # (1,30)
ini((29 - np.arange(30)).reshape(1, 30).astype(np.float32), F32, "iotarev") # (1,30) 29-iota
ini(np.arange(9).reshape(1, 9).astype(np.float32), F32, "aidx")             # output index (1,9); cap=9>max 8
ini(np.arange(30).reshape(1, 1, 30).astype(np.float32), F32, "iotar")       # input index (1,1,30)
ini([1, 1], I64, "sh11")
ini([1, 9, 1], I64, "sh191")
ini([0, 0, 0, 0, 0, 0, 21, 21], I64, "pads")                               # (1,10,9,9)->(1,10,30,30)

# ---- nonzero bbox (occupancy over channels 1..9) ----
n("Einsum", ["input", "mask19"], "rsum", [1, 30], F32, equation="nkrw,k->nr")
n("Einsum", ["input", "mask19"], "csum", [1, 30], F32, equation="nkrw,k->nw")
n("Min", ["rsum", "one"], "rocc", [1, 30], F32)
n("Min", ["csum", "one"], "cocc", [1, 30], F32)
n("Mul", ["iota1", "rocc"], "ir", [1, 30], F32); n("ReduceMax", ["ir"], "r1", [1], F32, axes=[1], keepdims=0)
n("Mul", ["iota1", "cocc"], "ic", [1, 30], F32); n("ReduceMax", ["ic"], "c1", [1], F32, axes=[1], keepdims=0)
n("Mul", ["iotarev", "rocc"], "irv", [1, 30], F32); n("ReduceMax", ["irv"], "r1v", [1], F32, axes=[1], keepdims=0); n("Sub", ["c29", "r1v"], "r0", [1], F32)
n("Mul", ["iotarev", "cocc"], "icv", [1, 30], F32); n("ReduceMax", ["icv"], "c1v", [1], F32, axes=[1], keepdims=0); n("Sub", ["c29", "c1v"], "c0", [1], F32)
n("Sub", ["r1", "r0"], "bhm1", [1], F32); n("Add", ["bhm1", "one"], "bh", [1], F32)   # bbox height
n("Sub", ["c1", "c0"], "bwm1", [1], F32); n("Add", ["bwm1", "one"], "bw", [1], F32)   # bbox width

# ---- selectors: SR rows normal (r0+a), SC cols REVERSED (c1-b); both push out-of-range a/b>=size ----
def shift(o_name, sz, nm, reverse):
    n("Reshape", [o_name, "sh11"], nm+"o", [1, 1], F32)
    n("GreaterOrEqual", ["aidx", sz], nm+"ge_b", [1, 9], BOOL); n("Cast", [nm+"ge_b"], nm+"ge", [1, 9], F32, to=F32)
    n("Mul", [nm+"ge", "big"], nm+"push", [1, 9], F32)
    if reverse:
        n("Sub", [nm+"o", "aidx"], nm+"oa", [1, 9], F32)   # c1 - b
    else:
        n("Add", [nm+"o", "aidx"], nm+"oa", [1, 9], F32)   # r0 + a
    n("Add", [nm+"oa", nm+"push"], nm+"t", [1, 9], F32)
    n("Reshape", [nm+"t", "sh191"], nm+"t3", [1, 9, 1], F32)
    n("Equal", [nm+"t3", "iotar"], nm+"_b", [1, 9, 30], BOOL); n("Cast", [nm+"_b"], nm, [1, 9, 30], F32, to=F32)
    return nm
shift("r0", "bh", "SR", False)
shift("c1", "bw", "SC", True)

# ---- extract mirrored bbox to a small window, then Pad to output ----
n("Einsum", ["input", "SR", "SC"], "ext", [1, 10, 9, 9], F32, equation="nkrw,nar,nbw->nkab")
n("Pad", ["ext", "pads"], "output", [1, 10, 30, 30], F32, mode="constant")

g = H.make_graph(nodes, "t177", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", F32, [1, 10, 30, 30])], inits, value_info=vinfo)
mdl = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(mdl)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task177_mirror.onnx"; onnx.save(mdl, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task177.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
def oh(g):
    g = np.array(g); a = np.zeros((1,10,30,30), np.float32)
    for r in range(g.shape[0]):
        for c in range(g.shape[1]): a[0, g[r,c], r, c] = 1.0
    return a
ok=0; bad=[]
for i,e in enumerate(ex):
    out = sess.run(None, {"input": oh(e["input"])})[0][0] > 0.0
    exp = np.array(e["output"]); eh = np.zeros((10,30,30), bool)
    for r in range(exp.shape[0]):
        for c in range(exp.shape[1]): eh[exp[r,c], r, c] = True
    if np.array_equal(out, eh): ok += 1
    elif len(bad) < 6: bad.append((i, exp.shape))
print(f"ORT exact: {ok}/{len(ex)}  fails {bad}")
res = scorer.evaluate(mdl, d, run_examples=True)
print(f"cost={res['cost']} params={res['params']} memory={res['memory']} points={res['points']:.3f} ready={res['ready']}")
