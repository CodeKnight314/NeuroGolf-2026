"""task245: two shapes, color 2 (mover) and color 3 (anchor, usually 4 corner pixels). Translate
the color-2 shape so its bbox CENTER coincides with the color-3 bbox center; anchor kept, bg
cleared. Offsets dr=((a1+a2)-(r1+r2))/2, dc=((b1+b2)-(c1+c2))/2 are always integer. Verified
267/267. Only colors {2,3}. Grids <=10x10 -> build at N=10 (banked net wasted the 30x30 frame).

Same shift-matrix machinery as task008: value+1 plane, constant diff[i,j]=j-i matrix, mover
translated by Srow=Equal(diff,-dr)/Scol=Equal(diff,dc) einsums, output collapse
outp1 = Vp1 + 2*(shifted - mover). See notes/task245.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
N = 10
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs

E = np.eye(30, dtype=np.float32)[:N]
ini(E, F32, "E")
ini(np.arange(1, 11).reshape(1, 10).astype(np.float32), F32, "wp1")
ini((np.arange(N)[None, :] - np.arange(N)[:, None]).astype(np.float16), F16, "diff")
ini(np.arange(N).reshape(1, 1, N, 1).astype(np.float16), F16, "iotaR")
ini(np.arange(N).reshape(1, 1, 1, N).astype(np.float16), F16, "iotaC")
ini(np.float32(2.5), F32, "two5"); ini(np.float32(3.5), F32, "thr5")
ini(np.float16(0.5), F16, "half16"); ini(np.float16(2.0), F16, "two16")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float16), F16, "palp1")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")
ini([1, 1], I64, "sh11")

# value+1 crop plane; mover=color2 (Vp1==3), anchor=color3 (Vp1==4)
n("Einsum", ["input", "wp1", "E", "E"], "Vp1", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("Greater", ["Vp1", "two5"], "g2", [1, 1, N, N], BOOL)
n("Less", ["Vp1", "thr5"], "l3", [1, 1, N, N], BOOL)
n("And", ["g2", "l3"], "M2", [1, 1, N, N], BOOL)             # Vp1==3 -> mover
n("Greater", ["Vp1", "thr5"], "A3", [1, 1, N, N], BOOL)      # Vp1>=4 -> anchor
n("Cast", ["M2"], "M2f", [1, 1, N, N], F16, to=F16)
n("Cast", ["A3"], "A3f", [1, 1, N, N], F16, to=F16)

# bbox corners (f16 scalars)
n("ReduceMax", ["M2f"], "mrow", [1, 1, N, 1], F16, axes=[3], keepdims=1)
n("ReduceMax", ["M2f"], "mcol", [1, 1, 1, N], F16, axes=[2], keepdims=1)
n("ReduceMax", ["A3f"], "arow", [1, 1, N, 1], F16, axes=[3], keepdims=1)
n("ReduceMax", ["A3f"], "acol", [1, 1, 1, N], F16, axes=[2], keepdims=1)
n("ArgMax", ["mrow"], "mr0_i", [1, 1, 1, 1], I64, axis=2, keepdims=1); n("Cast", ["mr0_i"], "mr0", [1, 1, 1, 1], F16, to=F16)
n("Mul", ["iotaR", "mrow"], "mrm", [1, 1, N, 1], F16); n("ReduceMax", ["mrm"], "mr1", [1, 1, 1, 1], F16, axes=[2, 3], keepdims=1)
n("ArgMax", ["mcol"], "mc0_i", [1, 1, 1, 1], I64, axis=3, keepdims=1); n("Cast", ["mc0_i"], "mc0", [1, 1, 1, 1], F16, to=F16)
n("Mul", ["iotaC", "mcol"], "mcm", [1, 1, 1, N], F16); n("ReduceMax", ["mcm"], "mc1", [1, 1, 1, 1], F16, axes=[2, 3], keepdims=1)
n("ArgMax", ["arow"], "ar0_i", [1, 1, 1, 1], I64, axis=2, keepdims=1); n("Cast", ["ar0_i"], "ar0", [1, 1, 1, 1], F16, to=F16)
n("Mul", ["iotaR", "arow"], "arm", [1, 1, N, 1], F16); n("ReduceMax", ["arm"], "ar1", [1, 1, 1, 1], F16, axes=[2, 3], keepdims=1)
n("ArgMax", ["acol"], "ac0_i", [1, 1, 1, 1], I64, axis=3, keepdims=1); n("Cast", ["ac0_i"], "ac0", [1, 1, 1, 1], F16, to=F16)
n("Mul", ["iotaC", "acol"], "acm", [1, 1, 1, N], F16); n("ReduceMax", ["acm"], "ac1", [1, 1, 1, 1], F16, axes=[2, 3], keepdims=1)

# center-align displacement: dr=((ar0+ar1)-(mr0+mr1))/2, dc=((ac0+ac1)-(mc0+mc1))/2
n("Add", ["ar0", "ar1"], "asr", [1, 1, 1, 1], F16); n("Add", ["mr0", "mr1"], "msr", [1, 1, 1, 1], F16)
n("Sub", ["asr", "msr"], "sr", [1, 1, 1, 1], F16); n("Mul", ["sr", "half16"], "dr4", [1, 1, 1, 1], F16)
n("Add", ["ac0", "ac1"], "asc", [1, 1, 1, 1], F16); n("Add", ["mc0", "mc1"], "msc", [1, 1, 1, 1], F16)
n("Sub", ["asc", "msc"], "sc", [1, 1, 1, 1], F16); n("Mul", ["sc", "half16"], "dc4", [1, 1, 1, 1], F16)
n("Reshape", ["dr4", "sh11"], "dr2", [1, 1], F16); n("Reshape", ["dc4", "sh11"], "dc2", [1, 1], F16)
n("Neg", ["dr2"], "ndr", [1, 1], F16)

# shift matrices + translate mover
n("Equal", ["diff", "ndr"], "Srow_b", [N, N], BOOL); n("Cast", ["Srow_b"], "Srow", [N, N], F16, to=F16)
n("Equal", ["diff", "dc2"], "Scol_b", [N, N], BOOL); n("Cast", ["Scol_b"], "Scol", [N, N], F16, to=F16)
n("Einsum", ["Srow", "M2f"], "trow", [1, 1, N, N], F16, equation="rk,nckq->ncrq")
n("Einsum", ["trow", "Scol"], "shifted", [1, 1, N, N], F16, equation="ncrk,kq->ncrq")

# output collapse
n("Cast", ["Vp1"], "Vp1h", [1, 1, N, N], F16, to=F16)
n("Sub", ["shifted", "M2f"], "sm", [1, 1, N, N], F16)
n("Mul", ["sm", "two16"], "sm2", [1, 1, N, N], F16)
n("Add", ["Vp1h", "sm2"], "outp1", [1, 1, N, N], F16)
n("Pad", ["outp1", "pad30"], "padded", [1, 1, 30, 30], F16)
n("Equal", ["padded", "palp1"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t245", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task245_center.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task245.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
