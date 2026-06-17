"""task240 — TWO orthogonal levers, both byte-identical (function-preserving):

(A) ONE-HOT->VALUE COLLAPSE OF THE SCATTER. The banked net re-one-hots comp_color_out to
    [1,10,9,9], reshapes to [810], and ScatterND's it into base_bg [1,10,30,30] (9000 params)
    using scatter_idx [810,4] (3240 params) — both 10x inflated because it scatters a one-hot.
    Collapse: scatter the VALUE (comp_color_out -> [81]) into a 1-channel value canvas
    base_value [1,1,30,30] (900) with scatter_idx_val [81,4] (324), background 0 on [0:19,0:19]
    and SENTINEL 100 (∉palette) elsewhere; then re-one-hot at the end via
    Equal(scattered_value, [0..9][1,10,1,1]) -> output (free). Byte-identical: at a scattered
    cell Equal gives (value==c) = the same one-hot; inside-grid bg value 0 -> ch0=1 (= base_bg
    ch0); outside-grid value 100 -> all-0 (= base_bg all-0). The 81 positions are unique (no
    dup-write). Saves 8100+2916 params.

(N-EXT) CROP-FRONT the strided Slice+1x1-Conv value plane. comp_onehot = input[:, :, 1:18:2,
    1:18:2] ([1,10,9,9] f32, 3240B) feeding Conv(color_w=[0..9]) -> comp_color_f value plane.
    Fold into one Einsum('nchw,c,hp,wq->npq', input, color_w10, crop9, crop9) with crop9[r,p]=1
    iff r==1+2p (the strided row/col selection, SHARED both axes), eliminating comp_onehot.

Predicted ~21358 -> ~6.2K (+~1.2), near the peer floor 5629.
"""
import onnx, numpy as np, sys, json, os
from onnx import helper as H, numpy_helper as NH, TensorProto as TP

SRC = "work/best/task240.onnx"; OUT = "/tmp/ng/task240_scatter_collapse.onnx"
m = onnx.load(SRC); g = m.graph
I = {t.name: NH.to_array(t) for t in g.initializer}

# ---- sanity-check the banked structure my rewrite depends on ----
bb = I["base_bg"]
assert bb.shape == (1, 10, 30, 30)
grid = np.zeros((30, 30), bool); grid[:19, :19] = True
assert np.array_equal(bb[0, 0] > 0, grid), "base_bg ch0 != ones on [0:19,0:19]"
assert bb[0, 1:].sum() == 0, "base_bg has nonzero non-bg channels"
assert np.array_equal(I["color_w"].ravel(), np.arange(10))           # value conv
assert np.array_equal(I["color_ids_h"].ravel(), np.arange(10))       # re-onehot palette
assert list(I["color_ids_h"].shape) == [1, 10, 1, 1]
assert np.array_equal(I["slice_st"], [0, 0, 1, 1]) and np.array_equal(I["slice_en"], [1, 10, 18, 18])
assert np.array_equal(I["slice_steps"], [1, 1, 2, 2])
si = I["scatter_idx"]                                                 # [810,4]
# THE invariant the value-collapse relies on: updates=comp_onehot_f.reshape(810) (C-order over
# (1,10,9,9)) so row k unravels to (c,i,j) in (10,9,9), and the scatter places it at
# output[0, c, 1+2i, 1+2j]. i.e. comp grid (i,j) -> output (1+2i, 1+2j), all 10 channels.
for k in range(810):
    c, i, j = np.unravel_index(k, (10, 9, 9))
    assert np.array_equal(si[k], [0, c, 1 + 2 * i, 1 + 2 * j]), ("scatter placement mismatch", k)
print("structure verified: value-collapse + crop-front are byte-identical")

# ---- locate nodes ----
n_slice = next(nd for nd in g.node if nd.output[0] == "comp_onehot")   # 0 Slice(input)
n_conv = next(nd for nd in g.node if nd.output[0] == "comp_color_f")   # 1 Conv -> value plane
n_eq = next(nd for nd in g.node if nd.output[0] == "comp_onehot_b")    # 7 Equal (re-onehot)
n_cast = next(nd for nd in g.node if nd.output[0] == "comp_onehot_f")  # 8 Cast
n_resh = next(nd for nd in g.node if nd.output[0] == "updates")        # 9 Reshape -> [810]
n_scat = next(nd for nd in g.node if nd.output[0] == "output")         # 10 ScatterND
assert n_conv.op_type == "Conv" and n_scat.op_type == "ScatterND"

# ---- new initializers ----
crop9 = np.zeros((30, 9), np.float32)
for p in range(9):
    crop9[1 + 2 * p, p] = 1.0
g.initializer.append(NH.from_array(crop9, "crop9"))
g.initializer.append(NH.from_array(np.arange(10, dtype=np.float32), "color_w10"))   # value weights vector
g.initializer.append(NH.from_array(np.array([1, 1, 9, 9], np.int64), "sh_1199"))

base_value = np.full((1, 1, 30, 30), 100, np.uint8)                   # sentinel outside grid
base_value[0, 0, :19, :19] = 0                                       # background color 0 inside
g.initializer.append(NH.from_array(base_value, "base_value"))
idx_val = np.array([[0, 0, 1 + 2 * (p // 9), 1 + 2 * (p % 9)] for p in range(81)], np.int64)
g.initializer.append(NH.from_array(idx_val, "scatter_idx_val"))
g.initializer.append(NH.from_array(np.array([81], np.int64), "sh_81"))

# ---- FRONT: replace Slice+Conv with crop-front Einsum -> Reshape -> comp_color_f ----
eg = H.make_node("Einsum", ["input", "color_w10", "crop9", "crop9"], ["eg"], name="eg",
                 equation="nchw,c,hp,wq->npq")                       # -> [1,9,9] f32 value plane
rs0 = H.make_node("Reshape", ["eg", "sh_1199"], ["comp_color_f"], name="comp_color_f_rs")
g.node.remove(n_slice); g.node.remove(n_conv)
g.node.insert(0, rs0); g.node.insert(0, eg)

# ---- TAIL: replace Equal+Cast+Reshape+ScatterND(one-hot) with value-scatter + Equal re-onehot ----
rsv = H.make_node("Reshape", ["comp_color_out", "sh_81"], ["updates_val"], name="updates_val_rs")
scat = H.make_node("ScatterND", ["base_value", "scatter_idx_val", "updates_val"],
                   ["scattered_value"], name="value_scatter")
eqout = H.make_node("Equal", ["scattered_value", "color_ids_h"], ["output"], name="reonehot")
for nd in (n_eq, n_cast, n_resh, n_scat):
    g.node.remove(nd)
g.node.extend([rsv, scat, eqout])

# ---- drop now-unused initializers (params count ALL inits) ----
used = set()
for nd in g.node:
    used.update(nd.input)
dropped = [t.name for t in g.initializer if t.name not in used]
keep = [t for t in g.initializer if t.name in used]
del g.initializer[:]; g.initializer.extend(keep)
print("dropped unused inits:", dropped)   # base_bg, scatter_idx, color_w, slice_*, shape_updates

# ---- fix value_info: drop stale entries for removed tensors; declare new ones ----
# NOTE: drop comp_color_f's stale vi too — we re-declare it below (dup vi names make the
# scorer's memory profiler return cost=None, "perf could not be measured"; findings lever O).
removed_vi = {"comp_onehot", "comp_onehot_b", "comp_onehot_f", "updates", "comp_color_f"}
keep_vi = [v for v in g.value_info if v.name not in removed_vi]
del g.value_info[:]; g.value_info.extend(keep_vi)
g.value_info.append(H.make_tensor_value_info("eg", TP.FLOAT, [1, 9, 9]))
g.value_info.append(H.make_tensor_value_info("comp_color_f", TP.FLOAT, [1, 1, 9, 9]))
g.value_info.append(H.make_tensor_value_info("updates_val", TP.UINT8, [81]))
g.value_info.append(H.make_tensor_value_info("scattered_value", TP.UINT8, [1, 1, 30, 30]))

# the original graph ended in a uint8 ScatterND so `output` was declared uint8; our final node
# is Equal -> bool. Redeclare the graph output as bool (still free; scorer thresholds >0.0).
go = next(o for o in g.output if o.name == "output")
go.type.tensor_type.elem_type = TP.BOOL

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node), "inits", len(g.initializer))

# ---- verify byte-identical 266/266 + cost ----
sys.path.insert(0, "lab"); import scorer as SC; import onnxruntime as ort
task = json.load(open("neurogolf-2026/task240.json"))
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
