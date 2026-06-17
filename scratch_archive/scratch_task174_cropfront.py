"""task174 crop-front (lever N-EXT, multi-operand Einsum): two LINEAR input-readers each
materialize a [1,10,30,1] f32 plane (1200B) whose SOLE consumer is a row-Slice to [1,10,10,1]:
  t21 = ReduceSum(input, axis=W)        -> Slice rows[0:10] -> t22   (sum over W)
  t23 = MatMul(input, i4=arange30[30,1]) -> Slice rows[0:10] -> t24   (W-weighted sum, weight=w)
Fold each read + row-crop into ONE Einsum that outputs [1,10,10,1] DIRECTLY (a [1] dummy operand
'q' supplies the trailing 1-dim, so no reshape intermediate):
  t22 = Einsum('nchw,hp,q->ncpq',   input, crop_h[30,10], ones1[1])
  t24 = Einsum('nchw,w,hp,q->ncpq', input, i4vec[30], crop_h[30,10], ones1[1])
crop_h[h,p]=1 iff h==p (rows 0..9) — SHARED by both. Byte-identical: result[n,c,p,0] =
Σ_w input[n,c,p,w](·w) = the same sum the banked ReduceSum/MatMul+Slice produced (rows already
committed to 0:10 by the existing Slice; out-of-row input is summed away). Eliminates t21+t23
(2400B) for two 400B einsum outs reusing the t22/t24 names. t25=ReduceMax is Max-LOCKED (slicing
input-W first would materialize a 3000B slice) — left untouched. Surgical edit of work/best.
"""
import onnx, numpy as np, sys, json, os
from onnx import helper as H, numpy_helper as NH, TensorProto as TP

SRC = "work/best/task174.onnx"; OUT = "/tmp/ng/task174_cropfront.onnx"
m = onnx.load(SRC); g = m.graph
I = {t.name: NH.to_array(t) for t in g.initializer}

# ---- verify the banked structure ----
n_t21 = next(nd for nd in g.node if nd.output[0] == "t21")
n_t23 = next(nd for nd in g.node if nd.output[0] == "t23")
n_s22 = next(nd for nd in g.node if nd.op_type == "Slice" and nd.input[0] == "t21")
n_s24 = next(nd for nd in g.node if nd.op_type == "Slice" and nd.input[0] == "t23")
assert n_t21.op_type == "ReduceSum" and list(n_t21.input)[0] == "input"
assert np.array_equal(I[n_t21.input[1]], [3])                          # ReduceSum over W
assert n_t23.op_type == "MatMul" and list(n_t23.input)[0] == "input"
i4 = I[n_t23.input[1]]
assert i4.shape == (30, 1) and np.array_equal(i4.ravel(), np.arange(30))  # weight = w index
assert n_s22.output[0] == "t22" and n_s24.output[0] == "t24"
# both slices: rows 0:10 on axis 2
for s in (n_s22, n_s24):
    assert np.array_equal(I[s.input[1]], [0]) and np.array_equal(I[s.input[2]], [10]) and np.array_equal(I[s.input[3]], [2])
print("structure verified: t21/t23 are linear W-readers row-sliced to [0:10]")

# ---- new initializers (crop_h shared; ones1 shared; i4vec for the weighted one) ----
crop_h = np.eye(30, 10, dtype=np.float32)                              # crop_h[h,p]=1 iff h==p, p in 0..9
g.initializer.append(NH.from_array(crop_h, "crop_h"))
g.initializer.append(NH.from_array(np.arange(30, dtype=np.float32), "i4vec"))   # = w index, [30]
g.initializer.append(NH.from_array(np.array([1.0], np.float32), "ones1"))       # trailing 1-dim

# ---- new front einsums: output [1,10,10,1] directly into t22 / t24 ----
e22 = H.make_node("Einsum", ["input", "crop_h", "ones1"], ["t22"], name="t22_cropfront",
                  equation="nchw,hp,q->ncpq")
e24 = H.make_node("Einsum", ["input", "i4vec", "crop_h", "ones1"], ["t24"], name="t24_cropfront",
                  equation="nchw,w,hp,q->ncpq")
for nd in (n_t21, n_t23, n_s22, n_s24):
    g.node.remove(nd)
g.node.insert(0, e24); g.node.insert(0, e22)

# ---- drop now-unused initializers (KEEP shared ones, e.g. slice consts reused by t25's Slice) ----
used = set()
for nd in g.node:
    used.update(nd.input)
dropped = [t.name for t in g.initializer if t.name not in used]
keep = [t for t in g.initializer if t.name in used]
del g.initializer[:]; g.initializer.extend(keep)
print("dropped unused inits:", dropped)   # expect i2, i4, and the [2]-axis slice const (shared [0]/[10] kept)

# ---- value_info: drop the eliminated t21/t23 (keep t22/t24's existing decls; no dup) ----
gone = {"t21", "t23"}
keep_vi = [v for v in g.value_info if v.name not in gone]
del g.value_info[:]; g.value_info.extend(keep_vi)

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node), "inits", len(g.initializer))

# ---- verify byte-identical + cost ----
sys.path.insert(0, "lab"); import scorer as SC; import onnxruntime as ort
task = json.load(open("neurogolf-2026/task174.json"))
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
