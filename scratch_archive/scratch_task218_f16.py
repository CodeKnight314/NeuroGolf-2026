# task218 f16 dtype-demote golf.
# Pure surgical dtype demote of the existing best net (work/best/task218.onnx):
#   v36 = Einsum(E21,input,E21,chioEx,onef) is the ONLY input-coupled tensor -> KEEP f32
#   (input-reader floor). Insert v36h = Cast(v36->f16), rewire all 13 v36 consumers to
#   v36h, demote every downstream f32 init + value_info to f16, flip the bool->float32
#   Casts (to=1) to bool->float16 (to=10). Byte-identical function (colors 0..9, occupancy
#   0/1, squared-diff sums <=1701 < 2048, band indices <=21 are all f16-EXACT). 218 not WALL
#   -> hidden-safe. All ops (Conv/CumSum/ReduceSum/ArgMax/Equal/Where/GatherND/OneHot) have
#   f16 kernels at opset 14 (already opset 14).
import numpy as np
import onnx
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
import json, sys
sys.path.insert(0, "lab")
import scorer

SRC = "work/best/task218.onnx"
OUT = "/tmp/ng/task218_f16.onnx"

m = onnx.load(SRC)
g = m.graph

# Einsum operands must stay f32 (input is f32; mixed-dtype einsum errors).
KEEP_F32 = {"E21x", "chioEx", "onefEx"}

# --- 1. demote f32 initializers (except einsum operands) to f16 ---
new_inits = []
for init in g.initializer:
    if init.data_type == TP.FLOAT and init.name not in KEEP_F32:
        arr = numpy_helper.to_array(init).astype(np.float16)
        new_inits.append(numpy_helper.from_array(arr, init.name))
    else:
        new_inits.append(init)
del g.initializer[:]
g.initializer.extend(new_inits)

# --- 2. insert v36h = Cast(v36 -> f16) right after the einsum ---
cast_node = helper.make_node("Cast", ["v36"], ["v36h"], to=TP.FLOAT16, name="cast_v36h")
# find einsum index
ein_idx = next(i for i, nd in enumerate(g.node) if nd.op_type == "Einsum")
g.node.insert(ein_idx + 1, cast_node)

# --- 3. rewire every v36 consumer (NOT the einsum, NOT the new cast) to v36h ---
for nd in g.node:
    if nd.op_type == "Einsum":
        continue
    if nd.name == "cast_v36h":
        continue
    for k in range(len(nd.input)):
        if nd.input[k] == "v36":
            nd.input[k] = "v36h"

# --- 4. flip bool->float32 casts (to=1) to bool->float16 (to=10) ---
for nd in g.node:
    if nd.op_type == "Cast":
        for a in nd.attribute:
            if a.name == "to" and a.i == TP.FLOAT:
                a.i = TP.FLOAT16

# --- 5. graph output now flows f16; declare it f16 (output is free regardless of dtype,
#        grader thresholds >0.0 and f16 holds the 0/positive-int one-hot values exactly) ---
g.output[0].type.tensor_type.elem_type = TP.FLOAT16

# --- 6. clear value_info, re-infer (propagates f16 from inits + f32 v36) ---
del g.value_info[:]
m = shape_inference.infer_shapes(m)
onnx.save(m, OUT)
print("saved", OUT)


# --- verify: byte-exact over ALL examples + score ---
def onehot(grid):
    a = np.zeros((1, 10, 30, 30), np.float32)
    for r, row in enumerate(grid):
        for c, v in enumerate(row):
            a[0, v, r, c] = 1.0
    return a

task = json.load(open("neurogolf-2026/task218.json"))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
ok = 0
for ex in exs:
    inp = onehot(ex["input"])
    out = sess.run(["output"], {"input": inp})[0]
    pred = (out > 0.0)
    exp = onehot(ex["output"]) > 0.0
    if np.array_equal(pred, exp):
        ok += 1
print("exact %d/%d" % (ok, len(exs)))

res = scorer.evaluate(OUT, task, run_examples=True)
print("cost", res.get("cost"), "points", res.get("points"), "ready", res.get("ready"))
