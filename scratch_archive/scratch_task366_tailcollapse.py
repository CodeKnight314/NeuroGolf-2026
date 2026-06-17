"""task366 (WALL, 98360) — TRIVIAL tail-collapse. The net ends:
   ... -> res562 (f16 [1,1,30,30] value plane) -> Equal(chrange palette) -> equ563 ([1,10,30,30]
   bool, 9000B) -> Cast(to=f32) -> output ([1,10,30,30] f32).
equ563's SOLE consumer is that final Cast. Make the Equal write DIRECTLY to `output` (bool) and drop
the Cast: equ563 vanishes (it becomes the free `output` tensor) -> -9000B. Byte-identical: the scorer
thresholds output > 0.0 and accepts bool (True=1>0); the one-hot bits are unchanged. Hidden-safe on a
WALL task because the COMPUTED FUNCTION is preserved exactly (only the final dtype/naming changes).
Predicted 98360 -> ~89360 (+~0.096). (The 5 add-ScatterND bincounts are also u8-demotable but need
full downstream tracing across 530 nodes -> deferred to a dedicated session.)
"""
import onnx, numpy as np, sys, json, os
from onnx import helper as H, numpy_helper as NH, TensorProto as TP

SRC = "work/best/task366.onnx"; OUT = "/tmp/ng/task366_tailcollapse.onnx"
m = onnx.load(SRC); g = m.graph

# ---- verify the tail structure ----
n_cast = next(nd for nd in g.node if nd.output[0] == "output")
assert n_cast.op_type == "Cast" and n_cast.input[0] == "equ563"
n_eq = next(nd for nd in g.node if nd.output[0] == "equ563")
assert n_eq.op_type == "Equal"
assert sum(1 for nd in g.node if "equ563" in nd.input) == 1, "equ563 has >1 consumer"
print("tail verified: output = Cast(Equal(...)=equ563); equ563 sole consumer is the Cast")

# ---- rewire: Equal writes directly to output; drop the Cast ----
n_eq.output[0] = "output"
g.node.remove(n_cast)

# ---- value_info: drop equ563 (now gone) ----
keep_vi = [v for v in g.value_info if v.name != "equ563"]
del g.value_info[:]; g.value_info.extend(keep_vi)

# ---- output is now bool (Equal output); redeclare (still free) ----
go = next(o for o in g.output if o.name == "output")
go.type.tensor_type.elem_type = TP.BOOL

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node))

# ---- verify byte-identical 266/266 + cost ----
sys.path.insert(0, "lab"); import scorer as SC; import onnxruntime as ort
task = json.load(open("neurogolf-2026/task366.json"))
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
