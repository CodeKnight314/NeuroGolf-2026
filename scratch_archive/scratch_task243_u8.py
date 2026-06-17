# task243 F16->U8 DEMOTE of the verified flood-fill net (108967, WALL).
# The whole f16 body is BINARY {0,1} (one-hot slices + masks + flood states). The only
# u8-blocker is 28 elementwise Max ops -> replace each with Greater+Where (BYTE-IDENTICAL:
# Max(a,b)=Where(a>b,a,b); ties a==b -> b==a). Pure function-preserving dtype transform of
# the VERIFIED net => computes the identical function on ALL inputs => hidden-safe even WALL
# (r186 lesson). NOT a new fit (the reverted blend-ds 67878 was a new fit; this is not).
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0, "lab"); import scorer

SRC = "work/best/task243.onnx"; OUT = "/tmp/ng/task243_u8.onnx"; OLD = 108967
m = onnx.load(SRC); g = m.graph

# 1. f16 value initializers -> u8 (HALF16 0.5->0, ONE16 1->1, ZERO16 0->0; floor preserves
#    integer-Greater semantics for binary inputs).
n_init = 0
for init in g.initializer:
    if init.data_type == TP.FLOAT16:
        arr = numpy_helper.to_array(init).astype(np.uint8)
        init.CopyFrom(numpy_helper.from_array(arr, init.name)); n_init += 1

# 2. Cast to=FLOAT16(10) -> to=UINT8(2)
n_cast = 0
for nd in g.node:
    if nd.op_type == "Cast":
        for a in nd.attribute:
            if a.name == "to" and a.i == TP.FLOAT16:
                a.i = TP.UINT8; n_cast += 1

# 3. Max(a,b) -> Greater(a,b)->gt ; Where(gt,a,b)->out  (preserve out name; topo-safe)
new_nodes = []; n_max = 0
for nd in g.node:
    if nd.op_type == "Max":
        a, b = nd.input[0], nd.input[1]; out = nd.output[0]; gt = out + "_gtmax"
        new_nodes.append(helper.make_node("Greater", [a, b], [gt], name=out + "_gt"))
        new_nodes.append(helper.make_node("Where", [gt, a, b], [out], name=out + "_wmax"))
        n_max += 1
    else:
        new_nodes.append(nd)
del g.node[:]; g.node.extend(new_nodes)

# 4. retype f16 value_info/output -> u8 ; declare new gt bool tensors
for vi in list(g.value_info) + list(g.output):
    if vi.type.tensor_type.elem_type == TP.FLOAT16:
        vi.type.tensor_type.elem_type = TP.UINT8
for nd in g.node:
    if nd.op_type == "Greater" and nd.output[0].endswith("_gtmax"):
        g.value_info.append(helper.make_tensor_value_info(nd.output[0], TP.BOOL, [1, 1, 18, 18]))

m = shape_inference.infer_shapes(m)
onnx.save(m, OUT)
print("saved %s | f16-inits->u8 %d, Cast->u8 %d, Max->Where %d" % (OUT, n_init, n_cast, n_max))

def onehot(grid):
    a = np.zeros((1, 10, 30, 30), np.float32)
    for r, row in enumerate(grid):
        for c, v in enumerate(row): a[0, v, r, c] = 1.0
    return a

task = json.load(open("neurogolf-2026/task243.json"))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(OUT, so, providers=["CPUExecutionProvider"])
ok = 0
for e in exs:
    out = sess.run(["output"], {"input": onehot(e["input"])})[0]
    if np.array_equal(out > 0.0, onehot(e["output"]) > 0.0): ok += 1
print("DISABLE_ALL exact %d/%d" % (ok, len(exs)))
if ok == len(exs):
    res = scorer.evaluate(onnx.load(OUT), task, run_examples=True)
    c = res.get("cost")
    print("cost", c, "ready", res.get("ready"),
          ("| %d -> gain +%.4f" % (OLD, math.log(OLD) - math.log(c))) if c else "cost=None")
