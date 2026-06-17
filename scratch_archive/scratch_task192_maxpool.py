"""task192 morphology golf (15048 -> ~9170, target +0.5). 265/265 byte-identical.

Banked net: ReduceSum(input)->t14 f32 occupancy(3600) -> Greater -> in_grid;
Conv(input,2x2 nz)->t16 f32(3364); Greater->sq_good; Cast f16 -> ConvTranspose dilate
(t18 1682 + t19 1800 f16) -> Greater keep; Where(in_grid,0,99)=bgval(t26 900) ;
Where(keep,M,bgval)=VP(t27 900). The two f32 input-readers (t14,t16) are the floor;
everything else is rewritten function-identically:

  (A) keep subsystem: max-OR-dilation of the solid-2x2 mask done in f16 ConvTranspose
      -> redo in u8 via Cast(sq_good->u8) + MaxPool(2x2,strides1,pads[1,1,1,1]).
      MaxPool's `pads` attr absorbs the 29->30 grow (no Pad plane); max over the 2x2
      window of the 0/1 mask == OR-dilation == ConvTranspose(...)>0.5, byte-identical.
      Replaces t18(1682 f16)+t19(1800 f16)+t20(900 bool) with t18u(841)+t19u(900) u8.
  (B) recolor tail: Where(keep,M,Where(in_grid,0,99)) -> fold via Mul. km=keep_u8*M
      (keep->M, else 0); VP=Where(in_grid,km,99). Drops the bgval plane t26 and the
      keep-bool t20; uses keep_u8 directly. 2 planes (km,t27) vs old (t26,t27)+keep_bool.
  (C) in_grid subsystem: t14 is a full [30,30] f32 occupancy plane (3600B) used ONLY to
      make the in_grid bool. The in-grid region is ALWAYS the solid origin rectangle
      [0,H)x[0,W) (ARC grids are rectangular at origin). Rebuild it from thin strips:
      row_has=ReduceMax(input,[1,3])[30,1], col_has=ReduceMax(input,[1,2])[1,30];
      H=Sum(row_has), W=Sum(col_has); in_grid=(iota_row<H)&(iota_col<W). Byte-identical
      (occupancy>0.5 of a solid rectangle == the H/W rectangle), kills the 3600B plane
      for two 120B strips + scalars.
"""
import onnx, numpy as np, sys, json, os
from onnx import helper as H, numpy_helper as NH, TensorProto as TP

OUT = "/tmp/ng/task192_maxpool.onnx"
nodes, inits, vis = [], [], []

def ini(arr, name):
    inits.append(NH.from_array(arr, name)); return name

def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], name=outs, **attrs))
    if outs != "output":
        vis.append(H.make_tensor_value_info(outs, tp, list(shape)))
    return outs

# ---- initializers ----
conv_w = np.zeros((1, 10, 2, 2), np.float32); conv_w[0, 1:, :, :] = 1.0  # 2x2 ones on ch1-9
ini(conv_w, "conv_w")
ini(np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], np.uint8).reshape(1, 10, 1, 1), "palette")
ini(np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1), "iota_row")
ini(np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30), "iota_col")
ini(np.array([2], np.int64), "axH")        # ReduceSum axis for H (over rows)
ini(np.array([3], np.int64), "axW")        # ReduceSum axis for W (over cols)
ini(np.array([2, 3], np.int64), "cnt_axes")            # per-channel counts
ini(np.array([0, 1, 0, 0], np.int64), "sl_starts")     # drop ch0
ini(np.array([1, 10, 1, 1], np.int64), "sl_ends")
ini(np.array([0, 1, 2, 3], np.int64), "sl_axes")
ini(np.array(3.5, np.float32), "thr35")
ini(np.array(1, np.uint8), "one_u8")
ini(np.array(99, np.uint8), "c99")

# ---- (C) in_grid via H/W rectangle ----
n("ReduceMax", ["input"], "row_has", [1, 1, 30, 1], TP.FLOAT, axes=[1, 3], keepdims=1)
n("ReduceMax", ["input"], "col_has", [1, 1, 1, 30], TP.FLOAT, axes=[1, 2], keepdims=1)
n("ReduceSum", ["row_has", "axH"], "Hcnt", [1, 1, 1, 1], TP.FLOAT, keepdims=1)
n("ReduceSum", ["col_has", "axW"], "Wcnt", [1, 1, 1, 1], TP.FLOAT, keepdims=1)
n("Less", ["iota_row", "Hcnt"], "row_in", [1, 1, 30, 1], TP.BOOL)
n("Less", ["iota_col", "Wcnt"], "col_in", [1, 1, 1, 30], TP.BOOL)
n("And", ["row_in", "col_in"], "in_grid", [1, 1, 30, 30], TP.BOOL)

# ---- (A) solid-2x2 detect + u8 MaxPool dilation -> keep_u8 ----
n("Conv", ["input", "conv_w"], "sqc", [1, 1, 29, 29], TP.FLOAT)
n("Greater", ["sqc", "thr35"], "sqgood", [1, 1, 29, 29], TP.BOOL)
n("Cast", ["sqgood"], "sqgood_u8", [1, 1, 29, 29], TP.UINT8, to=int(TP.UINT8))
n("MaxPool", ["sqgood_u8"], "keep_u8", [1, 1, 30, 30], TP.UINT8,
  kernel_shape=[2, 2], strides=[1, 1], pads=[1, 1, 1, 1])

# ---- dominant non-bg color M ----
n("ReduceSum", ["input", "cnt_axes"], "counts", [1, 10, 1, 1], TP.FLOAT, keepdims=1)
n("Slice", ["counts", "sl_starts", "sl_ends", "sl_axes"], "nbcounts", [1, 9, 1, 1], TP.FLOAT)
n("ArgMax", ["nbcounts"], "domidx", [1, 1, 1, 1], TP.INT64, axis=1, keepdims=1)
n("Cast", ["domidx"], "domu8", [1, 1, 1, 1], TP.UINT8, to=int(TP.UINT8))
n("Add", ["domu8", "one_u8"], "M", [1, 1, 1, 1], TP.UINT8)

# ---- (B) recolor tail: km = keep*M ; VP = Where(in_grid, km, 99) ; re-onehot ----
n("Mul", ["keep_u8", "M"], "km", [1, 1, 30, 30], TP.UINT8)
n("Where", ["in_grid", "km", "c99"], "VP", [1, 1, 30, 30], TP.UINT8)
n("Equal", ["VP", "palette"], "output", [1, 10, 30, 30], TP.BOOL)

graph = H.make_graph(
    nodes, "task192",
    [H.make_tensor_value_info("input", TP.FLOAT, [1, 10, 30, 30])],
    [H.make_tensor_value_info("output", TP.BOOL, [1, 10, 30, 30])],
    inits, value_info=vis)
m = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "nodes", len(nodes), "inits", len(inits))

# ---- verify ----
sys.path.insert(0, "lab"); import scorer as SC; import onnxruntime as ort
task = json.load(open("neurogolf-2026/task192.json"))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
def onehot(grid):
    g = np.array(grid, np.int64); H_, W_ = g.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for c in range(10):
        x[0, c, :H_, :W_] = (g[:H_, :W_] == c)
    return x
right = 0
for ex in exs:
    x = onehot(ex["input"])
    out = sess.run(None, {"input": x})[0]
    pred = (out > 0.0)
    exp = onehot(ex["output"]) > 0.5
    if np.array_equal(pred, exp): right += 1
print("exact %d/%d" % (right, len(exs)))
res = SC.evaluate(m, task, run_examples=True)
print("cost", res.get("cost"), "points", res.get("points"), "ready", res.get("ready"))
