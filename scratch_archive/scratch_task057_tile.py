"""task057: fixed 8x8 -> 3x6. A single 3x3 shape sits at a variable position; output = that shape
tiled horizontally TWICE (3x6 = [shape | shape]). RULE (verified 265/265, bbox always 3x3). Banked
cost 9656; rebuilt in one-hot (no value plane / value-Pad).

Construction (one-hot; the horizontal tiling is baked into the column selection matrix):
- find (r0,c0)=bbox top-left via channel-contracting Einsum 'nkij,k->ni' + ReduceMin (see task039).
- SR[a,i]=Equal(i,r0+a) a in 0..2. SC[b,j]=Equal(j, c0+off[b]) with off=[0,1,2,0,1,2] (tile x2).
- extract = Einsum('nkij,ai,bj->nkab', input, SR, SC) -> one-hot (1,10,3,6). output = Pad(...) free."""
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

ini(np.array([0] + [1] * 9, np.float32), F32, "w19")
ini(np.arange(30).reshape(1, 30).astype(np.float32), F32, "iota")
ini(np.array([[0.], [1.], [2.]], np.float32), F32, "aoff")              # rows 0,1,2
ini(np.array([[0.], [1.], [2.], [0.], [1.], [2.]], np.float32), F32, "boff")  # cols tile x2
ini(np.float32(0.0), F32, "z32"); ini(np.float32(1.0), F32, "o32"); ini(np.float32(99.0), F32, "big")
ini([0, 0, 0, 0, 0, 0, 30 - 3, 30 - 6], I64, "pad30")

def minidx(sumname, tag):
    n("Greater", [sumname, "z32"], f"{tag}has", [1, 30], BOOL); n("Cast", [f"{tag}has"], f"{tag}hf", [1, 30], F32, to=F32)
    n("Mul", [f"{tag}hf", "iota"], f"{tag}on", [1, 30], F32)
    n("Sub", ["o32", f"{tag}hf"], f"{tag}no", [1, 30], F32); n("Mul", [f"{tag}no", "big"], f"{tag}bg", [1, 30], F32)
    n("Add", [f"{tag}on", f"{tag}bg"], f"{tag}mk", [1, 30], F32)
    n("ReduceMin", [f"{tag}mk"], f"{tag}0", [1, 1], F32, axes=[1], keepdims=1)
    return f"{tag}0"

n("Einsum", ["input", "w19"], "rowsum", [1, 30], F32, equation="nkij,k->ni")
n("Einsum", ["input", "w19"], "colsum", [1, 30], F32, equation="nkij,k->nj")
r0 = minidx("rowsum", "r"); c0 = minidx("colsum", "c")
n("Add", ["aoff", r0], "r0a", [3, 1], F32); n("Add", ["boff", c0], "c0b", [6, 1], F32)
n("Equal", ["iota", "r0a"], "SR", [3, 30], BOOL); n("Cast", ["SR"], "SRf", [3, 30], F32, to=F32)
n("Equal", ["iota", "c0b"], "SC", [6, 30], BOOL); n("Cast", ["SC"], "SCf", [6, 30], F32, to=F32)
n("Einsum", ["input", "SRf", "SCf"], "extract", [1, 10, 3, 6], F32, equation="nkij,ai,bj->nkab")
n("Cast", ["extract"], "ext8", [1, 10, 3, 6], U8, to=U8)
n("Pad", ["ext8", "pad30"], "output", [1, 10, 30, 30], U8)

g = H.make_graph(nodes, "t057", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", U8, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task057_tile.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task057.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
