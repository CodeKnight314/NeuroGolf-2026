"""task357 crop-front (lever N-EXT): the net computes in_grid_f_count_first = ReduceSum(input
over channels) as a [1,1,30,30] f32 plane (3600B, the dominant cost) whose SOLE consumer is a
Slice to the static [0:10,0:10] frame. Fold the channel-sum + spatial-crop into ONE
Einsum('nchw,hp,wq->npq', input, crop[30,10], crop[30,10]) (shared crop both axes) computing the
10x10 in-grid occupancy directly, then Reshape [1,10,10]->[1,1,10,10]. Byte-identical (the 10x10
frame is already committed by the existing Slice crop_en=[10,10]; out-of-frame input is 0 either
way). Drops the 3600B full plane for a 400B einsum out + 400B reshape. Everything downstream
(in_grid_b, col_has, zigzag marker chain, Concat, Pad) is UNTOUCHED. Surgical edit of work/best.
"""
import onnx, numpy as np, sys, json, os
from onnx import helper as H, numpy_helper as NH, TensorProto as TP

SRC = "work/best/task357.onnx"; OUT = "/tmp/ng/task357_cropfront.onnx"
m = onnx.load(SRC); g = m.graph

# locate the two front nodes to replace
n_rs = next(nd for nd in g.node if nd.output[0] == "in_grid_f_count_first")
n_sl = next(nd for nd in g.node if nd.output[0] == "in_grid_f")
assert n_rs.op_type == "ReduceSum" and list(n_rs.input)[0] == "input", n_rs
assert n_sl.op_type == "Slice" and list(n_sl.input)[0] == "in_grid_f_count_first", n_sl

# new initializers: shared [30,10] crop (eye), reshape target shape
crop = np.eye(30, 10, dtype=np.float32)           # crop[h,p]=1 iff h==p, p in 0..9
g.initializer.append(NH.from_array(crop, "crop10"))
g.initializer.append(NH.from_array(np.array([1, 1, 10, 10], np.int64), "sh_11010"))

# new front nodes: Einsum channel-sum+crop -> [1,10,10], Reshape -> [1,1,10,10] = in_grid_f
eg = H.make_node("Einsum", ["input", "crop10", "crop10"], ["eg"], name="eg",
                 equation="nchw,hp,wq->npq")
rs = H.make_node("Reshape", ["eg", "sh_11010"], ["in_grid_f"], name="in_grid_f_rs")

# remove old ReduceSum + Slice, prepend the two new nodes
g.node.remove(n_rs); g.node.remove(n_sl)
g.node.insert(0, rs); g.node.insert(0, eg)

# drop initializers that are now unused (params count ALL inits, used or not)
used = set()
for nd in g.node:
    used.update(nd.input)
keep = [t for t in g.initializer if t.name in used]
dropped = [t.name for t in g.initializer if t.name not in used]
del g.initializer[:]; g.initializer.extend(keep)
print("dropped unused inits:", dropped)   # expect crop_st, crop_en, axis_c (axes_hw stays: used by w_f)

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node), "inits", len(g.initializer))

# ---- verify byte-identical 266/266 + cost ----
sys.path.insert(0, "lab"); import scorer as SC; import onnxruntime as ort
task = json.load(open("neurogolf-2026/task357.json"))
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
