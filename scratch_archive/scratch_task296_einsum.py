"""task296 rebuild: per-cell MAX color over 4 corner 3x3 quadrants of a fixed 5x7 input
-> 3x3 output (padded top-left to 30x30). 268 examples.

OLD net (cost 2264, opset10): Slice input into 4 [1,10,3,3] f32 quadrants (4*360=1440B = 64%
of cost), ArgMax each -> color, Cast f32, Max the 4, Cast int32, Equal(arange) re-onehot,
Cast f16, Pad -> output.

The 4 fat f32 quadrant slices dominate because each carries all 10 channels. Collapse them:
ONE V1-domain value plane via Einsum('nchw,c,Hh,Ww->nHW', input, arange10, eye7, eye7) -> [1,7,7]
f32 (196B) where each cell holds its color (sum_c c*onehot == ArgMax for one-hot input). Then
slice the 4 corner 3x3 quadrants from THAT small plane (4*36=144B), Max, re-onehot, u8 frame.
Shared eye7[7,30] (210 params) crops rows/cols 0..6; rows 5,6 unused (input is 5 tall). opset14.
"""
import onnx, numpy as np, sys, os, json
from onnx import TensorProto as TP, helper, numpy_helper as nh

OUT = "/tmp/ng/task296_einsum.onnx"; os.makedirs("/tmp/ng", exist_ok=True)
g_init, g_node, g_vi = [], [], []

def ini(arr, dtype, name):
    t = nh.from_array(np.asarray(arr, dtype), name); g_init.append(t); return name

def n(op, ins, shape, tp, out, **attrs):
    g_node.append(helper.make_node(op, ins, [out], **attrs))
    if out != "output":
        g_vi.append(helper.make_tensor_value_info(out, tp, shape))
    return out

# --- value plane: collapse 10 channels to color + crop to 7x7 in one Einsum ---
ini(np.arange(10), np.float32, "arange10")                     # [10] color weights
eye7 = np.zeros((7, 30), np.float32); eye7[np.arange(7), np.arange(7)] = 1.0
ini(eye7, np.float32, "eye7")                                  # [7,30] crop rows/cols 0..6
n("Einsum", ["input", "arange10", "eye7", "eye7"], [1, 7, 7], TP.FLOAT, "val",
  equation="nchw,c,Hh,Ww->nHW")

# --- 4 corner 3x3 quadrants of the 5x7 region (on val[1,7,7], axes H=1,W=2) ---
ini([1, 2], np.int64, "ax12"); ini([1, 1], np.int64, "st11")
for nm, s, e in [("tl", [0, 0], [3, 3]), ("tr", [0, 4], [3, 7]),
                 ("bl", [2, 0], [5, 3]), ("br", [2, 4], [5, 7])]:
    ini(s, np.int64, nm + "_s"); ini(e, np.int64, nm + "_e")
    n("Slice", ["val", nm + "_s", nm + "_e", "ax12", "st11"], [1, 3, 3], TP.FLOAT, nm)

n("Max", ["tl", "tr", "bl", "br"], [1, 3, 3], TP.FLOAT, "maxv")

# --- re-onehot the max color, u8 output frame ---
ini([1, 1, 3, 3], np.int64, "sh1133")
n("Reshape", ["maxv", "sh1133"], [1, 1, 3, 3], TP.FLOAT, "max4")
n("Cast", ["max4"], [1, 1, 3, 3], TP.INT32, "max_i", to=TP.INT32)
ini(np.arange(10).reshape(1, 10, 1, 1), np.int32, "arange_i")
n("Equal", ["max_i", "arange_i"], [1, 10, 3, 3], TP.BOOL, "eq_bool")
n("Cast", ["eq_bool"], [1, 10, 3, 3], TP.UINT8, "eq_u8", to=TP.UINT8)
ini([0, 0, 0, 0, 0, 0, 27, 27], np.int64, "pads")
ini(np.uint8(0), np.uint8, "cval")
n("Pad", ["eq_u8", "pads", "cval"], [1, 10, 30, 30], TP.UINT8, "output", mode="constant")

graph = helper.make_graph(g_node, "task296",
    [helper.make_tensor_value_info("input", TP.FLOAT, [1, 10, 30, 30])],
    [helper.make_tensor_value_info("output", TP.UINT8, [1, 10, 30, 30])],
    g_init, value_info=g_vi)
m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m); onnx.save(m, OUT); print("saved", OUT)

# --- verify over ALL examples ---
task = json.load(open("neurogolf-2026/task296.json"))
import onnxruntime as ort
sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
def onehot(grid):
    a = np.array(grid, np.int64); H, W = a.shape
    t = np.zeros((1, 10, 30, 30), np.float32)
    for c in range(10): t[0, c, :H, :W] = (a == c)
    return t
ok = tot = 0; firstbad = None
for split in ("train", "test", "arc-gen"):
    for ex in task.get(split, []):
        tot += 1
        out = sess.run(None, {"input": onehot(ex["input"])})[0]
        exp = np.array(ex["output"], np.int64); H, W = exp.shape
        eo = np.zeros((1, 10, 30, 30), bool)
        for c in range(10): eo[0, c, :H, :W] = (exp == c)
        if np.array_equal(out > 0.0, eo): ok += 1
        elif firstbad is None: firstbad = f"{split}#{tot}"
print(f"exact {ok}/{tot} firstbad={firstbad}")
sys.path.insert(0, "lab"); import scorer
r = scorer.evaluate(onnx.load(OUT), task, run_examples=True)
print("cost", r.get("cost"), "pts", r.get("points"), "ready", r.get("ready"), "err", r.get("error"))
