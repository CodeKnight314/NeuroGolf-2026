"""task330 — recolor flood-labeled blobs by size==6 (color2) vs else (color1). 10x10.
Twin of t169: u8 flood-label -> ScatterND-add bincount -> Gather count -> recolor -> Pad+Equal tail
(t330 ALREADY uses the sentinel-Pad tail-collapse and u8 flood). The only f32 left is the BINCOUNT:
  hist  = ScatterND(HIST_INIT[101] f32, labels_idx, mask10 f32)  reduction=add   (404B)
  count = Gather(hist, labels_i64)                                                (400B)
Apply the validated u8-bincount lever (counts <= 100 on a 10x10 grid, fit u8): retype HIST_INIT->u8,
feed the EXISTING u8 mask (mask10_h) as the scatter updates instead of the f32 mask10, so hist+count
go u8 (404+400 -> 101+100). Equal(count, SIX) needs SIX as u8. Byte-identical (counts are exact ints).
The f32 input-slice mask10 stays (reader-walled). Predicted 5641 -> ~5038 (+~0.11).
"""
import onnx, numpy as np, sys, json, os
from onnx import helper as H, numpy_helper as NH, TensorProto as TP

SRC = "work/best/task330.onnx"; OUT = "/tmp/ng/task330_u8bincount.onnx"
m = onnx.load(SRC); g = m.graph
I = {t.name: NH.to_array(t) for t in g.initializer}

# ---- verify structure ----
n_scat = next(nd for nd in g.node if nd.output[0] == "hist")
assert n_scat.op_type == "ScatterND" and n_scat.attribute[0].s == b"add"
assert list(n_scat.input) == ["HIST_INIT", "labels_idx", "mask10"]
n_eq = next(nd for nd in g.node if nd.output[0] == "eq6")
assert n_eq.op_type == "Equal" and "SIX" in n_eq.input
assert I["HIST_INIT"].dtype == np.float32 and I["HIST_INIT"].shape == (101,)
assert float(I["SIX"]) == 6.0
n_mh = next(nd for nd in g.node if nd.output[0] == "mask10_h")
assert n_mh.op_type == "Cast"  # mask10_h = Cast(mask10 -> u8); reuse as u8 updates
print("structure verified")

# ---- retype HIST_INIT f32 -> u8 zeros; SIX f32 -> u8 6 ----
g.initializer.remove(next(t for t in g.initializer if t.name == "HIST_INIT"))
g.initializer.append(NH.from_array(np.zeros(101, np.uint8), "HIST_INIT"))
g.initializer.append(NH.from_array(np.array(6, np.uint8), "SIX_U"))

# ---- rewire: ScatterND updates mask10(f32) -> mask10_h(u8); Equal SIX -> SIX_U ----
n_scat.input[2] = "mask10_h"
for i, nm in enumerate(n_eq.input):
    if nm == "SIX": n_eq.input[i] = "SIX_U"

# ---- drop now-unused initializers (SIX) ----
used = set()
for nd in g.node: used.update(nd.input)
dropped = [t.name for t in g.initializer if t.name not in used]
keep = [t for t in g.initializer if t.name in used]
del g.initializer[:]; g.initializer.extend(keep)
print("dropped inits:", dropped)   # expect ['SIX']

# ---- value_info: hist + count f32 -> u8 ----
for vi in g.value_info:
    if vi.name in ("hist", "count"):
        vi.type.tensor_type.elem_type = TP.UINT8

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node), "inits", len(g.initializer))

# ---- verify byte-identical 266/266 + cost ----
sys.path.insert(0, "lab"); import scorer as SC; import onnxruntime as ort
task = json.load(open("neurogolf-2026/task330.json"))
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
