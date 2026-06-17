"""task068: FIXED 10x10, full palette {0-9}, samesize. MISSING from canon (virgin). 266/266.
Exactly one color appears exactly ONCE in the grid (the "unique" color). Output = a 3x3 ring of 2s
centered on that unique cell, with the center kept as the unique color (if the unique color IS 2, the
whole 3x3 is 2). Everything else 0. The center is never on the border (ring never clips). Rule
VERIFIED 266/266 in numpy.

BUILD (fixed 10x10):
- onehot = Slice(input, rows0:10, cols0:10) -> (1,10,10,10) f16.
- counts = ReduceSum(onehot over H,W) -> (1,10,1,1). isUnique = Equal(counts,1) & not-ch0.
- ucell = sum_c onehot[:,c]*isUnique[c] -> (1,1,10,10) single 1 at the unique cell.
- ring = MaxPool(ucell, 3x3, pad1) -> 3x3 block. uval = sum_c colorIdx[c]*isUnique[c] (scalar).
- outval = 2*(ring-ucell) + uval*ucell. uint8 Pad-99 re-onehot Equal(arange(0,10))."""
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
CH = [1, 10, 1, 1]; P = [1, 1, 10, 10]

# ---- per-channel counts from the FREE input (off-grid is all-zero) -> unique color value ----
ini([2, 3], I64, "rax23")
n("ReduceSum", ["input", "rax23"], "counts32", CH, F32, keepdims=1)
n("Cast", ["counts32"], "counts", CH, F16, to=F16)
ini(np.float16(1.0), F16, "one")
n("Equal", ["counts", "one"], "isU0", CH, BOOL)
n("Cast", ["isU0"], "isU0f", CH, F16, to=F16)
ini(np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 1]).reshape(1, 10, 1, 1).astype(np.float16), F16, "nz")
n("Mul", ["isU0f", "nz"], "isU", CH, F16)            # (1,10,1,1) 1 only on the unique nonzero channel
ini([1], I64, "ax1")
ini(np.arange(10).reshape(1, 10, 1, 1).astype(np.float16), F16, "colorIdx")
n("Mul", ["isU", "colorIdx"], "uvalC", CH, F16)
n("ReduceSum", ["uvalC", "ax1"], "uval", [1, 1, 1, 1], F16, keepdims=1)   # scalar unique-color value

# ---- cheap value-plane crop (1,1,10,10); the unique cell = Equal(V, uval) ----
ini(np.eye(10, 30, dtype=np.float32), F32, "E10")
ini(np.arange(10).astype(np.float32), F32, "pal")
ini(np.array([1.0]), F32, "onex")
n("Einsum", ["E10", "input", "E10", "pal", "onex"], "V32", P, F32, equation="ih,nchw,jw,c,x->nxij")
n("Cast", ["V32"], "V", P, F16, to=F16)
n("Equal", ["V", "uval"], "ucellb", P, BOOL)
n("Cast", ["ucellb"], "ucell", P, F16, to=F16)        # single 1 at the unique cell

# ---- 3x3 ring via MaxPool, then color it ----
n("MaxPool", ["ucell"], "ring", P, F16, kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1])
ini(np.float16(2.0), F16, "two")
n("Sub", ["ring", "ucell"], "ringonly", P, F16)       # the 8 surrounding cells
n("Mul", ["ringonly", "two"], "v2", P, F16)
n("Mul", ["ucell", "uval"], "vc", P, F16)             # center = unique color
n("Add", ["v2", "vc"], "outval", P, F16)
n("Cast", ["outval"], "outU", P, U8, to=U8)

# ---- uint8 Pad-99 re-onehot ----
ini(np.uint8(99), U8, "p99")
ini(np.arange(0, 10).reshape(1, 10, 1, 1).astype(np.uint8), U8, "pal10")
ini([0, 0, 0, 0, 0, 0, 20, 20], I64, "padTo30")
n("Pad", ["outU", "padTo30", "p99"], "padded", [1, 1, 30, 30], U8, mode="constant")
n("Equal", ["padded", "pal10"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t68", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True)
path = "/tmp/ng/task068_uniqring.onnx"; onnx.save(m, path)

import onnxruntime as ort
task = json.load(open("neurogolf-2026/task068.json"))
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
