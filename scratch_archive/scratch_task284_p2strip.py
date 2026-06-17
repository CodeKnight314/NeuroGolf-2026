"""task284 (claws, 30745, NON-wall) — lever P2: strip-rebuild the f32 occupancy plane.

memprof: two f32 [1,1,30,30] planes (3600B ea) dominate. t13=Conv(input, arange[0..9]) = the VALUE
plane (color per cell) -> genuinely reader-walled (per-cell color isn't separable), LEFT. t15=Conv(input,
ones[1..1]) = the OCCUPANCY plane: for a strict one-hot it sums to exactly 1 at every in-grid cell, 0 in
the zero-padding. Its SOLE consumer is Cast->u8 (t16), which feeds the final Mul/Add recolor.

An ARC grid is ALWAYS a solid origin rectangle [0:H, 0:W], so occupancy is separable:
    in_grid[r,c] = row_present[r] AND col_present[c]
Rebuild t16 from two 1-D presence strips instead of the full plane:
    row_has = ReduceMax(input, axes=[1,3])  -> f32 [1,1,30,1] (120B)   # 1 iff row r has any cell
    col_has = ReduceMax(input, axes=[1,2])  -> f32 [1,1,1,30] (120B)
    rhu = Cast(row_has->u8); chu = Cast(col_has->u8)                    # 30B each
    t16 = Mul(rhu, chu)  -> u8 [1,1,30,30]  (broadcast)                 # == old occupancy mask
Drops the 3600B f32 t15; adds 300B of strips. Byte-identical on EVERY valid one-hot (solid rectangle),
so hidden-safe even though the grid is variable-size. Predicted 30745 -> ~27435 (+~0.114).
"""
import onnx, numpy as np, sys, json, os
from onnx import helper as H, numpy_helper as NH, TensorProto as TP

SRC = "work/best/task284.onnx"; OUT = "/tmp/ng/task284_p2strip.onnx"
m = onnx.load(SRC); g = m.graph

# ---- verify t15 = Conv(input, ones) ; sole consumer = Cast->u8 t16 ----
I = {t.name: NH.to_array(t) for t in g.initializer}
n_conv = next(nd for nd in g.node if nd.output[0] == "t15")
assert n_conv.op_type == "Conv" and list(n_conv.input) == ["input", "i1"]
assert np.array_equal(I["i1"].ravel(), np.ones(10)), "i1 must be all-ones (occupancy)"
cons15 = [nd for nd in g.node if "t15" in nd.input]
assert [c.op_type for c in cons15] == ["Cast"] and cons15[0].output[0] == "t16"
n_cast16 = cons15[0]
assert [a.i for a in n_cast16.attribute if a.name == "to"] == [TP.UINT8]
assert sum(1 for nd in g.node if "i1" in nd.input) == 1, "i1 used only by the occupancy Conv"
conv_idx = list(g.node).index(n_conv)
print("verified: t15=Conv(input,ones) occupancy; sole consumer Cast->u8 t16; i1 used once")

# ---- remove the Conv(->t15) and the Cast(->t16); drop init i1 ----
g.node.remove(n_conv); g.node.remove(n_cast16)
g.initializer.remove(next(t for t in g.initializer if t.name == "i1"))

# ---- new strip nodes (depend only on `input`; insert at the old Conv position to keep topo order) ----
new = [
    H.make_node("ReduceMax", ["input"], ["row_has"], name="row_has", axes=[1, 3], keepdims=1),  # [1,1,30,1] f32
    H.make_node("ReduceMax", ["input"], ["col_has"], name="col_has", axes=[1, 2], keepdims=1),  # [1,1,1,30] f32
    H.make_node("Cast", ["row_has"], ["rhu"], name="rhu", to=TP.UINT8),                          # [1,1,30,1] u8
    H.make_node("Cast", ["col_has"], ["chu"], name="chu", to=TP.UINT8),                          # [1,1,1,30] u8
    H.make_node("Mul", ["rhu", "chu"], ["t16"], name="t16"),                                     # [1,1,30,30] u8
]
for k, nd in enumerate(new):
    g.node.insert(conv_idx + k, nd)

# ---- value_info: drop stale t15; declare the new strips; keep t16 u8 [1,1,30,30] ----
keep_vi = [v for v in g.value_info if v.name not in ("t15", "row_has", "col_has", "rhu", "chu")]
del g.value_info[:]; g.value_info.extend(keep_vi)
g.value_info.append(H.make_tensor_value_info("row_has", TP.FLOAT, [1, 1, 30, 1]))
g.value_info.append(H.make_tensor_value_info("col_has", TP.FLOAT, [1, 1, 1, 30]))
g.value_info.append(H.make_tensor_value_info("rhu", TP.UINT8, [1, 1, 30, 1]))
g.value_info.append(H.make_tensor_value_info("chu", TP.UINT8, [1, 1, 1, 30]))
if not any(v.name == "t16" for v in g.value_info):
    g.value_info.append(H.make_tensor_value_info("t16", TP.UINT8, [1, 1, 30, 30]))

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node), "inits", len(g.initializer))

# ---- verify byte-identical 266/266 + cost ----
sys.path.insert(0, "lab"); import scorer as SC; import onnxruntime as ort
task = json.load(open("neurogolf-2026/task284.json"))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
def onehot(grid):
    a = np.array(grid, np.int64); h, w = a.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for c in range(10): x[0, c, :h, :w] = (a[:h, :w] == c)
    return x
right = 0
for ex in exs:
    out = sess.run(None, {"input": onehot(ex["input"])})[0]
    if np.array_equal(out > 0.0, onehot(ex["output"]) > 0.5): right += 1
print("exact %d/%d" % (right, len(exs)))
res = SC.evaluate(m, task, run_examples=True)
print("cost", res.get("cost"), "points", res.get("points"), "ready", res.get("ready"))
