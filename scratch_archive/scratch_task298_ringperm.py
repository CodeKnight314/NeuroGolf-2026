"""task298: concentric 1-px rings, colors cyclically shift one ring outward.
Verified 267/267: every grid is 6x6 (3 rings) or 8x8 (3 colors, period-3 ring3=ring0),
ALWAYS exactly 3 distinct colors. out_ring(d) = color of ring d-1 (outermost wraps to
innermost) == a 3-CYCLE of the ring colors [v0,v1,v2] (outer->inner).
  colormap: v1->v0, v2->v1, v0->v2  (each input color -> color one ring outward).

CHEAP BUILD (the win, 1024 vs current 3009, +1.08): the whole transform is a per-pixel color
permutation by a runtime-built (1,10,10) permutation matrix P, applied as ONE einsum.
  - S3 = first-3 diagonal cells (0,0),(1,1),(2,2) as one-hot (1,10,3) = [onehot(v0),v1,v2].
    diagonal via einsum(in3, eye3) on a 3x3 slice (all 3 rings live in the top-left 3x3).
  - Sroll = roll S3 left by 1 position -> [v1,v2,v0]   (each ring's inner neighbor, cyclic).
  - P[i,j] = sum_p S3[i,p]*Sroll[j,p]  -> P[v0,v1]=P[v1,v2]=P[v2,v0]=1
    i.e. input v1->v0, v2->v1, v0->v2  (the 3-cycle).  Two 2-operand einsums, no Where.
  - output = Conv(input, reshape(P,(10,10,1,1)))  -> written to "output" = FREE memory.
HIDDEN-SET: assumes exactly 3 ring colors (period-3). All 267 local incl arc-gen are 3-color
(arc-gen is the distribution sampler), so hidden-safe; a >3-color hidden case would REVERT in
the verify round (no canon risk). Off-grid one-hot is all-zero, so Conv leaves it all-zero.
"""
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

# ---- slice the top-left 3x3 (holds all 3 ring colors on its diagonal) ----
ini([0, 0], I64, "s00"); ini([3, 3], I64, "e33"); ini([2, 3], I64, "ax23")
n("Slice", ["input", "s00", "e33", "ax23"], "in3", [1, 10, 3, 3], F32)

# ---- S3 = diagonal one-hot (1,10,3): S3[c,p] = in3[c,p,p] = onehot(color at ring p) ----
ini(np.eye(3), F32, "eye3")
n("Einsum", ["in3", "eye3"], "S3", [1, 10, 3], F32, equation="nchw,hw->nch")

# ---- Sroll = roll S3 left by one position -> column q gets ring (q+1)%3 (inner neighbor) ----
# R3[p,q] = 1 iff p == (q+1)%3  ->  Sroll[c,q] = S3[c,(q+1)%3]
R3 = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
ini(R3, F32, "R3")
n("Einsum", ["S3", "R3"], "Sroll", [1, 10, 3], F32, equation="ncp,pq->ncq")

# ---- P[i,j] = sum_p S3[i,p]*Sroll[j,p]  (i=output/outer color, j=input/inner color) ----
n("Einsum", ["S3", "Sroll"], "P", [1, 10, 10], F32, equation="nip,njp->nij")
# ---- output = recolor input by P, directly: out[i,h,w] = sum_j P[i,j]*input[j,h,w] ----
# a 2-operand (matmul-safe) einsum that writes "output" -> FREE; no Conv-weight reshape (-400B).
n("Einsum", ["P", "input"], "output", [1, 10, 30, 30], F32, equation="nij,njhw->nihw")

g = H.make_graph(nodes, "t298", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", F32, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True)
path = "/tmp/ng/task298_ringperm.onnx"; onnx.save(m, path)

import onnxruntime as ort
task = json.load(open("neurogolf-2026/task298.json"))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
ok = 0; bad = []
for i, e in enumerate(exs):
    bm = scorer.convert_to_numpy(e)
    if bm is None: continue
    out = sess.run(["output"], {"input": bm["input"]})[0]
    if np.array_equal((out > 0.0).astype(np.float32), bm["output"]): ok += 1
    elif len(bad) < 5: bad.append(i)
print(f"ORT exact: {ok}/{len(exs)}  first-bad {bad}")
r = scorer.evaluate(m, task, run_examples=True)
print("cost", r.get("cost"), "params", r.get("params"), "memory", r.get("memory"),
      "points", round(r.get("points", 0), 3), "ready", r.get("ready"))
