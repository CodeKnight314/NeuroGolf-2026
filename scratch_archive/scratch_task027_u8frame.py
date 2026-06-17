"""T27 u8-output-frame demote (function-preserving, hidden-safe).

The tail is  catb(bool[1,3,10,10] 300B) -> Cast f16 -> catf(f16[1,3,10,10] 600B) -> Pad -> output.
catf is a pure 0/1 plane (probed min=0 max=1 no NaN), so casting to u8 instead of f16 halves it
(600B -> 300B, save 300B). opset-10 Pad rejects u8, so bump 10->11 (Pad pads attr->input,
constant_value input; ReduceSum stays axes-attr at opset 11, unaffected). Byte-identical: u8 0/1
thresholds > 0.0 the same as f16 0/1. cost 3932 -> ~3632, ~+0.079.
"""
import onnx, numpy as np, os, sys, json
from onnx import TensorProto as TP, numpy_helper as nh, helper

SRC = "work/best/task027.onnx"; OUT = "/tmp/ng/task027_u8frame.onnx"
os.makedirs("/tmp/ng", exist_ok=True)
m = onnx.load(SRC); g = m.graph

# 1) bump opset 10 -> 11
for o in m.opset_import:
    if o.domain in ("", "ai.onnx"):
        o.version = 11

# 2) Cast catb->catf: FLOAT16 -> UINT8
cast = next(nd for nd in g.node if nd.output and nd.output[0] == "catf")
for a in cast.attribute:
    if a.name == "to":
        a.i = TP.UINT8

# 3) catf value_info -> UINT8
for v in g.value_info:
    if v.name == "catf":
        v.type.tensor_type.elem_type = TP.UINT8

# 4) Rewrite Pad (opset-11 input form): pads & constant_value become inputs; keep mode attr.
pad = next(nd for nd in g.node if nd.op_type == "Pad")
old_pads = None; mode = b"constant"
for a in pad.attribute:
    if a.name == "pads":  old_pads = list(a.ints)
    if a.name == "mode":  mode = a.s
assert old_pads == [0, 0, 0, 0, 0, 7, 20, 20], old_pads
g.initializer.append(nh.from_array(np.array(old_pads, np.int64), "ng_pads"))
g.initializer.append(nh.from_array(np.array(0, np.uint8), "ng_padval"))  # u8 scalar 0
new_pad = helper.make_node("Pad", ["catf", "ng_pads", "ng_padval"], ["output"], mode=mode.decode())
idx = next(i for i, nd in enumerate(g.node) if nd is pad)
g.node.remove(pad); g.node.insert(idx, new_pad)

# 5) graph output dtype FLOAT16 -> UINT8 (output tensor is free; dtype must be declared correctly)
for o in g.output:
    if o.name == "output":
        o.type.tensor_type.elem_type = TP.UINT8

onnx.save(m, OUT); print("saved", OUT)

# --- verify over ALL examples ---
N = 27
task = json.load(open(f"neurogolf-2026/task{N:03d}.json"))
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
