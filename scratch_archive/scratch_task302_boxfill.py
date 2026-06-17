"""task302: FIXED 12x12, input palette {0,5}. Hollow 5-bordered SQUARE boxes; each box's interior
(s x s, s in {1,2,3}) is filled with color 5+s: 1x1->6, 2x2->7, 3x3->8. Rule VERIFIED 266/266.

CHEAP build: hole = enclosed-0 (5 in all 4 directions, 2 CumSum + 2 ReduceSum, NO flood). Then by
3x3 box-sum cnt of the hole mask:
  s=3 -> some cell has cnt>=5 ; dilate that by MaxPool & hole = the 3x3 interior (fill8).
  s=2 -> cnt>=2 (and not fill8)  (fill7).   s=1 isolated -> cnt==1 (stays at the base 6).
  outval = 5*five + 6*hole + 1*fill7 + 2*fill8  (disjoint; s1=6, s2=7, s3=8). uint8 Pad-99 re-onehot."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64, U8 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64, TP.UINT8
N = 12
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64, U8: np.uint8}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs
Q = [1, 1, N, N]; RW = [1, 1, N, 1]; CW = [1, 1, 1, N]

# ---- constants ----
ini(np.array(2, dtype=np.int64), I64, "ax2"); ini(np.array(3, dtype=np.int64), I64, "ax3")
ini([2], I64, "rax2"); ini([3], I64, "rax3")
ini([0, 5, 0, 0], I64, "s5"); ini([1, 6, N, N], I64, "e5"); ini([0, 1, 2, 3], I64, "axS")
for nm, v in [("one", 1.0), ("half", 0.5), ("f1p5", 1.5), ("f4p5", 4.5), ("c5", 5.0), ("c6", 6.0), ("c2", 2.0)]:
    ini(np.float16(v), F16, nm)
ini(np.ones((1, 1, 3, 3), dtype=np.float16), F16, "k33")     # 3x3 box-sum kernel
ini(np.uint8(99), U8, "p99")
ini(np.arange(10).reshape(1, 10, 1, 1).astype(np.uint8), U8, "pal10")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "padTo30")

# ---- five / bg ----
n("Slice", ["input", "s5", "e5", "axS"], "five32", Q, F32)
n("Cast", ["five32"], "five", Q, F16, to=F16)

# ---- enclosure (5 in all 4 directions) -> hole ----
n("CumSum", ["five", "ax3"], "cumW", Q, F16, exclusive=0)
n("ReduceSum", ["five", "rax3"], "totW", RW, F16, keepdims=1)
n("Greater", ["cumW", "half"], "hasL", Q, BOOL); n("Less", ["cumW", "totW"], "hasR", Q, BOOL)
n("CumSum", ["five", "ax2"], "cumH", Q, F16, exclusive=0)
n("ReduceSum", ["five", "rax2"], "totH", CW, F16, keepdims=1)
n("Greater", ["cumH", "half"], "hasU", Q, BOOL); n("Less", ["cumH", "totH"], "hasD", Q, BOOL)
n("And", ["hasL", "hasR"], "rowIn", Q, BOOL); n("And", ["hasU", "hasD"], "colIn", Q, BOOL)
n("And", ["rowIn", "colIn"], "enclb", Q, BOOL)
n("Less", ["five", "half"], "bgb", Q, BOOL); n("And", ["enclb", "bgb"], "holeb", Q, BOOL)
n("Cast", ["holeb"], "hole", Q, F16, to=F16)

# ---- box-sum cnt; fill8 (s=3) via cnt>=5 dilation; fill7 (s=2) via cnt>=2 minus fill8 ----
n("Conv", ["hole", "k33"], "cnt", Q, F16, kernel_shape=[3, 3], pads=[1, 1, 1, 1])
n("Greater", ["cnt", "f4p5"], "c5b", Q, BOOL); n("Cast", ["c5b"], "c5f", Q, F16, to=F16)
n("MaxPool", ["c5f"], "dil8", Q, F16, kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1])
n("Mul", ["dil8", "hole"], "fill8", Q, F16)
n("Greater", ["cnt", "f1p5"], "c2b", Q, BOOL); n("Cast", ["c2b"], "c2f", Q, F16, to=F16)
n("Sub", ["one", "fill8"], "nf8", Q, F16)
n("Mul", ["hole", "c2f"], "h2", Q, F16); n("Mul", ["h2", "nf8"], "fill7", Q, F16)

# ---- value = 5*five + 6*hole + 1*fill7 + 2*fill8 ----
n("Mul", ["five", "c5"], "v5", Q, F16); n("Mul", ["hole", "c6"], "v6", Q, F16)
n("Sum", ["v5", "v6", "fill7", "fill8", "fill8"], "outval", Q, F16)
n("Cast", ["outval"], "outU", Q, U8, to=U8)

# ---- re-onehot: Pad(99), Equal(arange(0,10)) ----
n("Pad", ["outU", "padTo30", "p99"], "padded", [1, 1, 30, 30], U8, mode="constant")
n("Equal", ["padded", "pal10"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t302", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True)
path = "/tmp/ng/task302_boxfill.onnx"; onnx.save(m, path)

import onnxruntime as ort
task = json.load(open("neurogolf-2026/task302.json"))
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
