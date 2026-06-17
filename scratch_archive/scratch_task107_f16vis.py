"""task107 stacked lever: demote the ray-visibility CumSum chains f32 -> f16 (on top of scatter net).

The two zero-run visibility chains carry CUMULATIVE NONZERO COUNTS along each ray diagonal
(CumSum of 0/1 flags) and Gather/Sub/Equal-vs-0 them. All values are integers 0..30 -> EXACT in
f16 (f16 holds ints to 2048). Equal(.,0) and the Sub/Gather are exact -> BYTE-IDENTICAL. Each
[30,1] f32 (120B) -> f16 (60B). 14 tensors -> save 840B. i10 (Equal target =0) -> f16 (its only
4 consumers are these Equals). f16 CumSum kernel verified present in local ORT.
"""
import onnx, numpy as np, sys, os
from onnx import TensorProto as TP

SRC = "/tmp/ng/task107_scatter.onnx"
OUT = "/tmp/ng/task107_f16vis.onnx"
os.makedirs("/tmp/ng", exist_ok=True)

m = onnx.load(SRC)
g = m.graph

FLIP = {"t67","t68","t69","t70","t71","t75","t76",
        "t93","t94","t95","t96","t97","t101","t102"}
CAST_TO_F16 = {"t67","t93"}  # Cast(bool, to=FLOAT) -> Cast(., to=FLOAT16)

for nd in g.node:
    if nd.output[0] in CAST_TO_F16 and nd.op_type == "Cast":
        for a in nd.attribute:
            if a.name == "to":
                a.i = TP.FLOAT16

for vi in g.value_info:
    if vi.name in FLIP:
        vi.type.tensor_type.elem_type = TP.FLOAT16

# i10 (=0.0) -> f16
keep = []
for t in g.initializer:
    if t.name == "i10":
        arr = onnx.numpy_helper.to_array(t).astype(np.float16)
        keep.append(onnx.numpy_helper.from_array(arr, name="i10"))
    else:
        keep.append(t)
del g.initializer[:]
g.initializer.extend(keep)

onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node))

# ---- verify ----
import json
task = json.load(open("neurogolf-2026/task107.json"))
import onnxruntime as ort
sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])

def onehot(grid):
    a = np.array(grid, dtype=np.int64); H, W = a.shape
    t = np.zeros((1, 10, 30, 30), np.float32)
    for c in range(10):
        t[0, c, :H, :W] = (a == c)
    return t

ok = tot = 0
for split in ("train", "test", "arc-gen"):
    for ex in task.get(split, []):
        tot += 1
        out = sess.run(None, {"input": onehot(ex["input"])})[0]
        exp = np.array(ex["output"], dtype=np.int64); H, W = exp.shape
        eo = np.zeros((1, 10, 30, 30), bool)
        for c in range(10):
            eo[0, c, :H, :W] = (exp == c)
        if np.array_equal(out > 0.0, eo):
            ok += 1
print(f"numpy/ORT exact: {ok}/{tot}")

sys.path.insert(0, "lab")
import scorer
r = scorer.evaluate(onnx.load(OUT), task, run_examples=True)
print("cost", r.get("cost"), "points", r.get("points"), "ready", r.get("ready"), "err", r.get("error"))
