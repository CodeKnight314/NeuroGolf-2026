# task044 f16 dtype-demote golf (WALL task; pure dtype demote = function-preserving = hidden-safe).
# opset 10 KEPT (no bump: opset-10 bump breaks attr-form Pad + float Equal). f16 MaxPool/
# ReduceMax/ReduceMin/ReduceSum/Greater/Where/Div/Sum/Mul/Sub/Slice/Pad all probe-OK @opset10.
# The 48 Equal nodes are i32xi32 (color/coord indices) -- DECOUPLED from the f32 flood chain,
# so opset-10's missing f16-Equal is a non-issue. Input read by 10 Slice(input)->(1,1,10,10)
# f32 (in-coupled floor, 4000B): keep f32 + Cast->f16 each. Demote the 68 (1,1,10,10) flood
# planes + out10 (1,10,10,10) one-hot assembly + all f32 inits to f16 (flood masks 0/1, colors
# 0..9, coords <=30 -> f16-EXACT). 38198 -> ~25078 (+0.42). Generic demote; reusable for sisters.
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0, "lab"); import scorer

SRC = "work/best/task044.onnx"; OUT = "/tmp/ng/task044_f16.onnx"; TASK = 44
KEEP_F32 = set()   # no f32 init feeds an input-coupled dtype-matching op (input->couplers: none)

m = onnx.load(SRC); g = m.graph
mi = shape_inference.infer_shapes(m)
dt = {vi.name: vi.type.tensor_type.elem_type for vi in mi.graph.value_info}

# 1. f32 READ tensors = f32 outputs of nodes consuming 'input' (input-reader floor: keep f32)
reads = set()
for n in g.node:
    if "input" in n.input:
        for o in n.output:
            if dt.get(o) == TP.FLOAT:
                reads.add(o)

# 2. demote f32 initializers (except KEEP_F32) to f16
new_inits = []
for init in g.initializer:
    if init.data_type == TP.FLOAT and init.name not in KEEP_F32:
        new_inits.append(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name))
    else:
        new_inits.append(init)
del g.initializer[:]; g.initializer.extend(new_inits)

# 3. rewire EVERY consumer of a read R -> R_h16, then insert R_h16 = Cast(R->f16) after producer
readmap = {R: R + "_h16" for R in reads}
for n in g.node:
    for k in range(len(n.input)):
        if n.input[k] in readmap:
            n.input[k] = readmap[n.input[k]]
# insert casts right after each producer (reverse order keeps indices valid)
prod_idx = {}
for i, n in enumerate(g.node):
    for o in n.output:
        if o in reads:
            prod_idx[o] = i
for R in sorted(reads, key=lambda r: -prod_idx[r]):
    c = helper.make_node("Cast", [R], [readmap[R]], to=TP.FLOAT16, name="cast_" + readmap[R])
    g.node.insert(prod_idx[R] + 1, c)

# 4. flip existing bool/int->FLOAT casts (to=1) to ->FLOAT16 (to=10); leave my new casts + int casts
for n in g.node:
    if n.op_type == "Cast" and not n.name.startswith("cast_"):
        for a in n.attribute:
            if a.name == "to" and a.i == TP.FLOAT:
                a.i = TP.FLOAT16

# 5. graph output now f16 (free; grader thresholds >0.0; f16 holds 0/1 one-hot exactly)
g.output[0].type.tensor_type.elem_type = TP.FLOAT16

# 6. re-infer + save
del g.value_info[:]
m = shape_inference.infer_shapes(m)
onnx.save(m, OUT)
print("saved", OUT, "| reads kept f32:", len(reads))


def onehot(grid):
    a = np.zeros((1, 10, 30, 30), np.float32)
    for r, row in enumerate(grid):
        for c, v in enumerate(row):
            a[0, v, r, c] = 1.0
    return a

task = json.load(open("neurogolf-2026/task%03d.json" % TASK))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
ok = 0
for ex in exs:
    out = sess.run(["output"], {"input": onehot(ex["input"])})[0]
    if np.array_equal(out > 0.0, onehot(ex["output"]) > 0.0):
        ok += 1
print("exact %d/%d" % (ok, len(exs)))
res = scorer.evaluate(onnx.load(OUT), task, run_examples=True)
old = 38198; new = res.get("cost")
print("cost", new, "points", res.get("points"), "ready", res.get("ready"),
      "| old 38198 -> gain +%.3f" % (math.log(old) - math.log(new)))
