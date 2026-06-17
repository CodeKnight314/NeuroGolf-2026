"""task031: output = the nonzero shape cropped to its bounding box, placed at the top-left of the
output grid (output is exactly H'xW' = bbox size). Multi-color, internal holes kept. Verified
266/266. Input grids <=12x12 -> build at N=12.

Reuses the task008/245 shift-matrix translate: shift the whole value+1 plane by (-rmin,-cmin) so
the bbox lands at the origin, then mask the output to the bbox extent (r<H' & c<W'); outside ->
out-of-grid (all-zero). See notes/task031.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
N = 12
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
ini(np.float32(1.5), F32, "one5")
ini(np.float16(1.0), F16, "one16")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float16), F16, "palp1")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")
ini([1, 1], I64, "sh11")

# value+1 crop; shape mask = nonzero color (Vp1 >= 2)
n("Einsum", ["input", "wp1", "E", "E"], "Vp1", [1, 1, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("Greater", ["Vp1", "one5"], "shape", [1, 1, N, N], BOOL)
n("Cast", ["shape"], "shapef", [1, 1, N, N], F16, to=F16)

# bbox of shape
n("ReduceMax", ["shapef"], "srow", [1, 1, N, 1], F16, axes=[3], keepdims=1)
n("ReduceMax", ["shapef"], "scol", [1, 1, 1, N], F16, axes=[2], keepdims=1)
n("ArgMax", ["srow"], "rmin_i", [1, 1, 1, 1], I64, axis=2, keepdims=1); n("Cast", ["rmin_i"], "rmin", [1, 1, 1, 1], F16, to=F16)
n("Mul", ["iotaR", "srow"], "srm", [1, 1, N, 1], F16); n("ReduceMax", ["srm"], "rmax", [1, 1, 1, 1], F16, axes=[2, 3], keepdims=1)
n("ArgMax", ["scol"], "cmin_i", [1, 1, 1, 1], I64, axis=3, keepdims=1); n("Cast", ["cmin_i"], "cmin", [1, 1, 1, 1], F16, to=F16)
n("Mul", ["iotaC", "scol"], "scm", [1, 1, 1, N], F16); n("ReduceMax", ["scm"], "cmax", [1, 1, 1, 1], F16, axes=[2, 3], keepdims=1)

# output extents H'=rmax-rmin+1, W'=cmax-cmin+1
n("Sub", ["rmax", "rmin"], "hh0", [1, 1, 1, 1], F16); n("Add", ["hh0", "one16"], "Hp", [1, 1, 1, 1], F16)
n("Sub", ["cmax", "cmin"], "ww0", [1, 1, 1, 1], F16); n("Add", ["ww0", "one16"], "Wp", [1, 1, 1, 1], F16)

# shift the whole plane to top-left: shifted[r,c]=Vp1[r+rmin, c+cmin]
n("Reshape", ["rmin", "sh11"], "rmin2", [1, 1], F16)
n("Reshape", ["cmin", "sh11"], "cmin2", [1, 1], F16); n("Neg", ["cmin2"], "ncmin", [1, 1], F16)
n("Equal", ["diff", "rmin2"], "Srow_b", [N, N], BOOL); n("Cast", ["Srow_b"], "Srow", [N, N], F16, to=F16)
n("Equal", ["diff", "ncmin"], "Scol_b", [N, N], BOOL); n("Cast", ["Scol_b"], "Scol", [N, N], F16, to=F16)
n("Cast", ["Vp1"], "Vp1h", [1, 1, N, N], F16, to=F16)
n("Einsum", ["Srow", "Vp1h"], "trow", [1, 1, N, N], F16, equation="rk,nckq->ncrq")
n("Einsum", ["trow", "Scol"], "shifted", [1, 1, N, N], F16, equation="ncrk,kq->ncrq")

# mask to output extent (r<H' & c<W'); outside -> 0 (out-of-grid)
n("Less", ["iotaR", "Hp"], "rok", [1, 1, N, 1], BOOL)
n("Less", ["iotaC", "Wp"], "cok", [1, 1, 1, N], BOOL)
n("And", ["rok", "cok"], "ingrid", [1, 1, N, N], BOOL)
n("Cast", ["ingrid"], "ingridf", [1, 1, N, N], F16, to=F16)
n("Mul", ["shifted", "ingridf"], "outp1", [1, 1, N, N], F16)
n("Pad", ["outp1", "pad30"], "padded", [1, 1, 30, 30], F16)
n("Equal", ["padded", "palp1"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t031", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task031_bboxcrop.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task031.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
