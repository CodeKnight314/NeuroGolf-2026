"""task351: FIXED 16x16, 4-fold symmetric (H+V mirror). A 5x5 block of color-3 OCCLUDES part of
the grid. Output (FIXED 5x5) = the occluded content recovered from symmetry: for each occluded cell,
the first non-3 value among its H-mirror (r,15-c), V-mirror (15-r,c), 180-rot (15-r,15-c).
Rule VERIFIED 265/265 (numpy).

CHEAP build: fold the mirror-flips into SELECTION MATRICES so we never flip the 16x16 grid.
  Bh   = rowsel  @ V @ colselH   (H-mirror block)
  Bv   = rowselV @ V @ colsel    (V-mirror block)
  Brot = rowselV @ V @ colselH   (180-rot block)
where rowsel[i,r]=(r==r0+i), rowselV[i,r]=(r==15-r0-i), colsel[c,j]=(c==c0+j), colselH[c,j]=(c==15-c0-j).
(r0,c0) = top-left of the 3-block (from the 3-mask row/col occupancy). Combine by first-non-3 priority.
Output re-onehot via uint8 Pad-99 + Equal(arange(0,10))."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64, U8 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64, TP.UINT8
G = 16
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64, U8: np.uint8}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs

# ---- crop value plane V (1,1,16,16) ----
ini(np.eye(G, 30, dtype=np.float32), F32, "E16")
ini(np.arange(10).astype(np.float32), F32, "pal")
ini(np.array([1.0]), F32, "onex")
n("Einsum", ["E16", "input", "E16", "pal", "onex"], "Vf32", [1, 1, G, G], F32, equation="ih,bchw,jw,c,x->bxij")
n("Cast", ["Vf32"], "Vf", [1, 1, G, G], F16, to=F16)

# ---- 3-mask and block top-left (r0,c0) ----
ini(np.float16(3.0), F16, "c3")
ini(np.float16(99.0), F16, "BIG")
ini(np.arange(G).reshape(1, 1, G, 1).astype(np.float16), F16, "iH")    # row index (1,1,16,1)
ini(np.arange(G).reshape(1, 1, 1, G).astype(np.float16), F16, "iW")    # col index (1,1,1,16)
ini(np.float16(1.0), F16, "one")
n("Equal", ["Vf", "c3"], "thrB", [1, 1, G, G], BOOL); n("Cast", ["thrB"], "thr", [1, 1, G, G], F16, to=F16)
n("ReduceMax", ["thr"], "rowHas", [1, 1, G, 1], F16, axes=[3], keepdims=1)
n("ReduceMax", ["thr"], "colHas", [1, 1, 1, G], F16, axes=[2], keepdims=1)
# r0 = min row index with a 3 ; c0 likewise
n("Sub", ["one", "rowHas"], "nrow", [1, 1, G, 1], F16); n("Mul", ["BIG", "nrow"], "rowpen", [1, 1, G, 1], F16)
n("Mul", ["iH", "rowHas"], "riH", [1, 1, G, 1], F16); n("Add", ["riH", "rowpen"], "rmask", [1, 1, G, 1], F16)
n("ReduceMin", ["rmask"], "r0", [1, 1, 1, 1], F16, axes=[2], keepdims=1)
n("Sub", ["one", "colHas"], "ncol", [1, 1, 1, G], F16); n("Mul", ["BIG", "ncol"], "colpen", [1, 1, 1, G], F16)
n("Mul", ["iW", "colHas"], "ciW", [1, 1, 1, G], F16); n("Add", ["ciW", "colpen"], "cmask", [1, 1, 1, G], F16)
n("ReduceMin", ["cmask"], "c0", [1, 1, 1, 1], F16, axes=[3], keepdims=1)

# ---- selection matrices (built from r0,c0) ----
ini(np.array([1, 1], dtype=np.int64), I64, "sh11")
ini(np.float16(15.0), F16, "c15")
ini(np.arange(G).reshape(1, G).astype(np.float16), F16, "iRrow")   # (1,16) for r index
ini(np.arange(G).reshape(G, 1).astype(np.float16), F16, "iCcol")   # (16,1) for c index
ini(np.arange(5).reshape(5, 1).astype(np.float16), F16, "i5r")     # (5,1)
ini(np.arange(5).reshape(1, 5).astype(np.float16), F16, "i5c")     # (1,5)
n("Reshape", ["r0", "sh11"], "r0s", [1, 1], F16); n("Reshape", ["c0", "sh11"], "c0s", [1, 1], F16)
n("Sub", ["c15", "r0s"], "rrev", [1, 1], F16); n("Sub", ["c15", "c0s"], "crev", [1, 1], F16)
# rowsel[i,r]=(r==r0+i): (iRrow - r0s) == i5r
n("Sub", ["iRrow", "r0s"], "ra", [1, G], F16); n("Equal", ["ra", "i5r"], "rowselB", [5, G], BOOL)
n("Cast", ["rowselB"], "rowsel", [5, G], F16, to=F16)
# rowselV[i,r]=(r==15-r0-i): (rrev - iRrow) == i5r
n("Sub", ["rrev", "iRrow"], "rb", [1, G], F16); n("Equal", ["rb", "i5r"], "rowselVB", [5, G], BOOL)
n("Cast", ["rowselVB"], "rowselV", [5, G], F16, to=F16)
# colsel[c,j]=(c==c0+j): (iCcol - c0s) == i5c
n("Sub", ["iCcol", "c0s"], "ca", [G, 1], F16); n("Equal", ["ca", "i5c"], "colselB", [G, 5], BOOL)
n("Cast", ["colselB"], "colsel", [G, 5], F16, to=F16)
# colselH[c,j]=(c==15-c0-j): (crev - iCcol) == i5c
n("Sub", ["crev", "iCcol"], "cb", [G, 1], F16); n("Equal", ["cb", "i5c"], "colselHB", [G, 5], BOOL)
n("Cast", ["colselHB"], "colselH", [G, 5], F16, to=F16)

# ---- extract the 3 mirror blocks ----
ini(np.array([G, G], dtype=np.int64), I64, "shGG")
n("Reshape", ["Vf", "shGG"], "Vm", [G, G], F16)
n("MatMul", ["rowsel", "Vm"], "RVh", [5, G], F16); n("MatMul", ["rowselV", "Vm"], "RVv", [5, G], F16)
n("MatMul", ["RVh", "colselH"], "Bh", [5, 5], F16)     # H-mirror
n("MatMul", ["RVv", "colsel"], "Bv", [5, 5], F16)      # V-mirror
n("MatMul", ["RVv", "colselH"], "Brot", [5, 5], F16)   # 180-rot

# ---- combine: first non-3 (Bh > Bv > Brot) ----
n("Equal", ["Bh", "c3"], "Bh3b", [5, 5], BOOL); n("Cast", ["Bh3b"], "Bh3", [5, 5], F16, to=F16)
n("Equal", ["Bv", "c3"], "Bv3b", [5, 5], BOOL); n("Cast", ["Bv3b"], "Bv3", [5, 5], F16, to=F16)
n("Sub", ["one", "Bh3"], "nBh3", [5, 5], F16); n("Sub", ["one", "Bv3"], "nBv3", [5, 5], F16)
n("Mul", ["Bh", "nBh3"], "t1", [5, 5], F16)
n("Mul", ["Bv", "Bh3"], "bv_a", [5, 5], F16); n("Mul", ["bv_a", "nBv3"], "t2", [5, 5], F16)
n("Mul", ["Brot", "Bh3"], "br_a", [5, 5], F16); n("Mul", ["br_a", "Bv3"], "t3", [5, 5], F16)
n("Sum", ["t1", "t2", "t3"], "out5", [5, 5], F16)

# ---- re-onehot via uint8 Pad-99 ----
ini(np.array([1, 1, 5, 5], dtype=np.int64), I64, "sh1155")
ini(np.uint8(99), U8, "p99")
ini(np.arange(10).reshape(1, 10, 1, 1).astype(np.uint8), U8, "pal10")
ini([0, 0, 0, 0, 0, 0, 25, 25], I64, "padTo30")
n("Reshape", ["out5", "sh1155"], "out55", [1, 1, 5, 5], F16)
n("Cast", ["out55"], "outU", [1, 1, 5, 5], U8, to=U8)
n("Pad", ["outU", "padTo30", "p99"], "padded", [1, 1, 30, 30], U8, mode="constant")
n("Equal", ["padded", "pal10"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t351", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True)
path = "/tmp/ng/task351_symrecover.onnx"; onnx.save(m, path)

import onnxruntime as ort
task = json.load(open("neurogolf-2026/task351.json"))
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
