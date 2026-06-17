"""task174 crumb: t28 = Cast(t27 bool -> f32) [1,10,10,1] (400B) is consumed ONLY by two
ArgMax (t31,t32 over axis=2). Cast bool->f16 instead (200B) — values are 0/1, exact in f16,
ArgMax of a 0/1 plane is byte-identical IF ORT has an f16 ArgMax kernel. Saves 200B (~+0.027).
This also probes whether f16 ArgMax exists (reusable micro-lever: bool->f16-for-ArgMax)."""
import onnx, numpy as np, sys, os
from onnx import TensorProto as TP

SRC = "work/best/task174.onnx"
OUT = "/tmp/ng/task174_t28f16.onnx"
os.makedirs("/tmp/ng", exist_ok=True)

m = onnx.load(SRC)
g = m.graph

# flip the Cast that writes t28: to=FLOAT(1) -> FLOAT16(10)
for nd in g.node:
    if nd.output[0] == "t28" and nd.op_type == "Cast":
        for a in nd.attribute:
            if a.name == "to":
                a.i = TP.FLOAT16
# retype t28's value_info
for vi in g.value_info:
    if vi.name == "t28":
        vi.type.tensor_type.elem_type = TP.FLOAT16

onnx.save(m, OUT)
print("saved", OUT)

# ---- verify ----
import json
task = json.load(open("neurogolf-2026/task174.json"))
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
        elif ok == tot - 1:
            print(f"  MISMATCH {split} #{tot}")
print(f"numpy/ORT exact: {ok}/{tot}")

sys.path.insert(0, "lab")
import scorer
r = scorer.evaluate(onnx.load(OUT), task, run_examples=True)
print("cost", r.get("cost"), "points", r.get("points"), "ready", r.get("ready"), "err", r.get("error"))
