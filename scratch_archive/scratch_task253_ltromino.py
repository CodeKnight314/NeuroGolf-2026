"""task253: 13x13 input has 4 L-tromino shapes (2x2 minus one corner), each a distinct color.
Output 4x4 = the 4 shapes assembled into a ring so each shape's MISSING corner faces the center
(central 2x2 = hole). output[r,c] = Q[r//2,c//2] * ringmask, ringmask = 4x4 ones with center 2x2=0,
Q[qr,qc] = color of the shape whose missing corner is (1-qr,1-qc). Verified 265/265 (input-position
rule fails 1/265 -> purely shape-orientation).

A shape's quadrant: qr=1 iff mass(2-cell) row is the LOWER bbox row, i.e. centroid below bbox
center: 2*sum_r(r*cnt) > 3*(r0+r1). Bbox is exactly 2 tall so r1=r0+1 => r0+r1 = 2*r1-1, so
qr = 2*sumr > 6*r1-3 (only need r1=max nonzero row, no min/masking). sumr via direct Einsum."""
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

ini(np.eye(30, dtype=np.float32)[:13], F32, "E13")
ini(np.arange(30).astype(np.float32), F32, "iotaRow")          # row/col weight (F32, matches input)
ini(np.arange(13).reshape(1,1,13).astype(np.float16), F16, "iota13")
ini(np.arange(10).reshape(1,10).astype(np.float16), F16, "colorval")
ini(np.arange(2).reshape(1,1,2).astype(np.float16), F16, "iota2")
U42 = np.zeros((4,2), np.float16)
for R in range(4): U42[R, R//2] = 1.0
ini(U42, F16, "U42")
ring = np.ones((1,4,4), np.float16); ring[0,1:3,1:3] = 0.0; ini(ring, F16, "ring")
ini(np.arange(10).reshape(1,10,1,1).astype(np.float16), F16, "palf")
ini(np.float32(0.5), F32, "halff32")
for nm,v in [("two",2.0),("three",3.0),("six",6.0)]:
    ini(np.float16(v), F16, nm)
ini([1,10,1], I64, "sh1101"); ini([1,1,4,4], I64, "sh1144")
ini([0,0,0,0, 0,0,26,26], I64, "pad30")

# per-color row/col presence (from F32 counts, no f16 count plane); direct weighted sums
n("Einsum", ["input","E13"], "rcf", [1,10,13], F32, equation="ncrw,pr->ncp")
n("Einsum", ["input","E13"], "ccf", [1,10,13], F32, equation="ncrw,qw->ncq")
n("Greater", ["rcf","halff32"], "prc_b", [1,10,13], BOOL); n("Cast", ["prc_b"], "prc", [1,10,13], F16, to=F16)
n("Greater", ["ccf","halff32"], "pcc_b", [1,10,13], BOOL); n("Cast", ["pcc_b"], "pcc", [1,10,13], F16, to=F16)
n("Einsum", ["input","iotaRow"], "sumrf", [1,10], F32, equation="ncrw,r->nc"); n("Cast", ["sumrf"], "sumr", [1,10], F16, to=F16)
n("Einsum", ["input","iotaRow"], "sumcf", [1,10], F32, equation="ncrw,w->nc"); n("Cast", ["sumcf"], "sumc", [1,10], F16, to=F16)

def quad_axis(pres, sumv, r1n, qn):
    # r1 = max nonzero idx; q = 2*sumv > 6*r1 - 3
    n("Mul", ["iota13", pres], r1n+"m", [1,10,13], F16); n("ReduceMax", [r1n+"m"], r1n, [1,10], F16, axes=[2], keepdims=0)
    n("Mul", [sumv,"two"], qn+"lhs", [1,10], F16)
    n("Mul", [r1n,"six"], qn+"6", [1,10], F16); n("Sub", [qn+"6","three"], qn+"rhs", [1,10], F16)
    n("Greater", [qn+"lhs", qn+"rhs"], qn+"_b", [1,10], BOOL); n("Cast", [qn+"_b"], qn, [1,10], F16, to=F16)

quad_axis("prc","sumr","r1","qr")
quad_axis("pcc","sumc","c1","qc")

# present color + weight
n("ReduceMax", ["prc"], "pres", [1,10], F16, axes=[2], keepdims=0)
n("Mul", ["colorval","pres"], "colw", [1,10], F16)

# onehot quadrant axes
n("Reshape", ["qr","sh1101"], "qr3", [1,10,1], F16); n("Equal", ["qr3","iota2"], "qroh_b", [1,10,2], BOOL); n("Cast", ["qroh_b"], "qroh", [1,10,2], F16, to=F16)
n("Reshape", ["qc","sh1101"], "qc3", [1,10,1], F16); n("Equal", ["qc3","iota2"], "qcoh_b", [1,10,2], BOOL); n("Cast", ["qcoh_b"], "qcoh", [1,10,2], F16, to=F16)

# Q map -> upsample -> ring
n("Einsum", ["colw","qroh","qcoh"], "Q", [1,2,2], F16, equation="nc,ncr,ncs->nrs")
n("Einsum", ["U42","Q","U42"], "Qup", [1,4,4], F16, equation="Rr,nrs,Cs->nRC")
n("Mul", ["Qup","ring"], "Vout", [1,4,4], F16)

# re-onehot + Pad
n("Reshape", ["Vout","sh1144"], "Voutr", [1,1,4,4], F16)
n("Equal", ["Voutr","palf"], "Voh_b", [1,10,4,4], BOOL)
n("Pad", ["Voh_b","pad30"], "output", [1,10,30,30], BOOL)

g = H.make_graph(nodes, "t253", [H.make_tensor_value_info("input", F32, [1,10,30,30])],
                 [H.make_tensor_value_info("output", BOOL, [1,10,30,30])], inits, value_info=vinfo)
mdl = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(mdl)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task253_ltromino.onnx"; onnx.save(mdl, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task253.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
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
    elif len(bad) < 6: bad.append(i)
print(f"ORT exact: {ok}/{len(ex)}  fails {bad}")
res = scorer.evaluate(mdl, d, run_examples=True)
print(f"cost={res['cost']} params={res['params']} memory={res['memory']} points={res['points']:.3f} ready={res['ready']}")
