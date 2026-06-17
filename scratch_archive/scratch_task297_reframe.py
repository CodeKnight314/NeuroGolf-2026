# task297: value-guard blocker neg1=-1 is a PURE out-of-grid sentinel (Where(ingrid,combined,-1)
# -> masked -> Equal(masked, pal[0-5])). -1 is never arithmetic, only Equal'd vs palette. Reframe
# -1 -> 100 (also ∉ palette) => byte-identical output, lifts the <0 guard => then f16->u8 demote.
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0, "lab"); import scorer

N = 297; OLD = 4022
SRC = "work/best/task%03d.onnx" % N; OUT = "/tmp/ng/task%03d_u8.onnx" % N
m = onnx.load(SRC); g = m.graph

# 1) REFRAME the sentinel: neg1 -1 -> 100 (∉ palette, function-identical at the Equal)
for init in g.initializer:
    if init.name == "neg1":
        arr = numpy_helper.to_array(init)
        print("neg1 was", arr.ravel().tolist(), "-> reframe to 100")
        init.CopyFrom(numpy_helper.from_array(np.array(100.0, arr.dtype), init.name))

# 2) f16 -> u8 demote (same as /tmp/u8_demote.py)
for init in list(g.initializer):
    if init.data_type == TP.FLOAT16:
        arr = numpy_helper.to_array(init)
        if np.any(np.isnan(arr)) or np.any(np.isinf(arr)) or np.any(arr < 0) or np.any(arr > 255):
            print("!! ABORT: f16 init %s out-of-u8 %s" % (init.name, arr.ravel()[:8])); sys.exit(1)
        init.CopyFrom(numpy_helper.from_array(arr.astype(np.uint8), init.name))
for nd in g.node:
    if nd.op_type == "Cast":
        for a in nd.attribute:
            if a.name == "to" and a.i == TP.FLOAT16: a.i = TP.UINT8
new = []
for nd in g.node:
    if nd.op_type in ("Max", "Min") and len(nd.input) == 2:
        a, b = nd.input[0], nd.input[1]; out = nd.output[0]
        cmp = "Greater" if nd.op_type == "Max" else "Less"; cb = out + "_cmp"
        new.append(helper.make_node(cmp, [a, b], [cb], name=out + "_c"))
        new.append(helper.make_node("Where", [cb, a, b], [out], name=out + "_w"))
    else:
        new.append(nd)
del g.node[:]; g.node.extend(new)
vi = {v.name: v for v in list(g.value_info) + list(g.input) + list(g.output)}
def shp(name):
    if name in vi: return [d.dim_value for d in vi[name].type.tensor_type.shape.dim]
    for i in g.initializer:
        if i.name == name: return list(i.dims)
    return None
for v in list(g.value_info) + list(g.output):
    if v.type.tensor_type.elem_type == TP.FLOAT16: v.type.tensor_type.elem_type = TP.UINT8
def bcast(a, b):
    if a is None: return b
    if b is None: return a
    nn = max(len(a), len(b)); a = [1]*(nn-len(a))+a; b = [1]*(nn-len(b))+b
    return [max(x, y) for x, y in zip(a, b)]
for nd in g.node:
    if nd.output[0].endswith("_cmp"):
        s = bcast(shp(nd.input[0]), shp(nd.input[1]))
        if s: g.value_info.append(helper.make_tensor_value_info(nd.output[0], TP.BOOL, s))
m = shape_inference.infer_shapes(m)
onnx.save(m, OUT); print("saved", OUT)

def onehot(grid):
    a = np.zeros((1, 10, 30, 30), np.float32)
    for r, row in enumerate(grid):
        for c, v in enumerate(row): a[0, v, r, c] = 1.0
    return a
task = json.load(open("neurogolf-2026/task%03d.json" % N))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(OUT, so, providers=["CPUExecutionProvider"])
ok = 0
for e in exs:
    try:
        out = sess.run(["output"], {"input": onehot(e["input"])})[0]
        if np.array_equal(out > 0.0, onehot(e["output"]) > 0.0): ok += 1
    except Exception as ex:
        print("RUN ERR:", str(ex)[:140]); break
print("DISABLE_ALL exact %d/%d" % (ok, len(exs)))
if ok == len(exs):
    res = scorer.evaluate(onnx.load(OUT), task, run_examples=True); c = res.get("cost")
    print("cost", c, "ready", res.get("ready"),
          ("| %d -> gain +%.4f" % (OLD, math.log(OLD) - math.log(c))) if c else "cost=None")
