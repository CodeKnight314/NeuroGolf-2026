"""task195: variable input -> 9x9. The input's color-5 cells form a 9x9 core = a 3x3 arrangement
of 3x3 blocks; let P[a,b]=1 iff block(a,b) is occupied. Output = Kron(P,P) rendered in color 5.
RULE (verified 265/265, bbox always 9x9, color always 5). Banked cost 13242; rebuilt combining
bbox-find + block-occupancy pool + self-fractal Kron.

Construction:
- (r0,c0)=core top-left via channel-contracting Einsum 'nkij,k->ni' + ReduceMin (see task039).
- band selectors BR[a,i]=(r0+3a<=i<=r0+3a+2), BC[b,j] likewise. P_count = Einsum('nkij,k,ai,bj->nab',
  input,w19,BR,BC) -> (1,3,3) colored-cell count per block (NO core materialization). P=(count>0).
- K = Einsum('ncab,ncij->ncaibj',P,P) reshape (1,1,9,9) = Kron(P,P) (task304). value-plane V=5*K,
  +1, Pad to 30, Equal(palette) -> output (cheaper than a 10-channel one-hot for a single color)."""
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

ini(np.array([0] + [1] * 9, np.float32), F32, "w19")
ini(np.arange(30).reshape(1, 30).astype(np.float32), F32, "iota")
ini(np.array([[0.], [3.], [6.]], np.float32), F32, "aoff3")
ini(np.float32(0.0), F32, "z32"); ini(np.float32(1.0), F32, "o32"); ini(np.float32(99.0), F32, "big"); ini(np.float32(2.0), F32, "two32")
ini(np.float16(5.0), F16, "five16"); ini(np.float16(1.0), F16, "one16")
ini([1, 1, 9, 9], I64, "sh99")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float16), F16, "palp1")
ini([0, 0, 0, 0, 0, 0, 30 - 9, 30 - 9], I64, "pad30")

def minidx(sumname, tag):
    n("Greater", [sumname, "z32"], f"{tag}has", [1, 30], BOOL); n("Cast", [f"{tag}has"], f"{tag}hf", [1, 30], F32, to=F32)
    n("ArgMax", [f"{tag}hf"], f"{tag}i", [1, 1], I64, axis=1, keepdims=1)   # first 1 = min colored index
    n("Cast", [f"{tag}i"], f"{tag}0", [1, 1], F32, to=F32)
    return f"{tag}0"

n("Einsum", ["input", "w19"], "rowsum", [1, 30], F32, equation="nkij,k->ni")
n("Einsum", ["input", "w19"], "colsum", [1, 30], F32, equation="nkij,k->nj")
r0 = minidx("rowsum", "r"); c0 = minidx("colsum", "c")

# band block-selectors BR[a,i]=(r0+3a <= i <= r0+3a+2)
def band(off0, tag):
    n("Add", ["aoff3", off0], f"{tag}lo", [3, 1], F32); n("Add", [f"{tag}lo", "two32"], f"{tag}hi", [3, 1], F32)
    n("GreaterOrEqual", ["iota", f"{tag}lo"], f"{tag}ge", [3, 30], BOOL)
    n("LessOrEqual", ["iota", f"{tag}hi"], f"{tag}le", [3, 30], BOOL)
    n("And", [f"{tag}ge", f"{tag}le"], f"{tag}b", [3, 30], BOOL); n("Cast", [f"{tag}b"], f"{tag}f", [3, 30], F32, to=F32)
    return f"{tag}f"
BR = band(r0, "BR"); BC = band(c0, "BC")

n("Einsum", ["input", "w19", BR, BC], "pcount", [1, 3, 3], F32, equation="nkij,k,ai,bj->nab")
n("Greater", ["pcount", "z32"], "Pb", [1, 3, 3], BOOL); n("Cast", ["Pb"], "Pf", [1, 3, 3], F16, to=F16)
ini([1, 1, 3, 3], I64, "P33sh")
n("Reshape", ["Pf", "P33sh"], "P", [1, 1, 3, 3], F16)
n("Einsum", ["P", "P"], "K6", [1, 1, 3, 3, 3, 3], F16, equation="ncab,ncij->ncaibj")
n("Reshape", ["K6", "sh99"], "K", [1, 1, 9, 9], F16)
n("Mul", ["K", "five16"], "V9", [1, 1, 9, 9], F16)
n("Add", ["V9", "one16"], "Vp1", [1, 1, 9, 9], F16)
n("Pad", ["Vp1", "pad30"], "padded", [1, 1, 30, 30], F16)
n("Equal", ["padded", "palp1"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t195", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task195_v2.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task195.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
