# f16 dtype-demote v2: pinned-f32 island (input-coupled couplers + no-f16-kernel arith) +
# bidirectional boundary casts. Every float tensor gets a single "home" dtype; every node runs
# at f32 (if pinned) or f16; a cast is inserted on any float input whose home != the node's dtype.
# Pinned = float I/O of {Einsum/MatMul/Conv/ConvT/GridSample reading input-derived f32} U
#          {Div/Mod/Floor/Ceil/Round/Pow/Sqrt/Exp/Log/Reciprocal} (no f16 CPU kernel under
#          scorer's ORT_DISABLE_ALL). Verifies byte-exact UNDER DISABLE_ALL (the gate's mode).
# Usage: python3 demote_v2.py <TASK> <OLDCOST>
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0, "lab"); import scorer

TASK = int(sys.argv[1]); OLD = int(sys.argv[2])
SRC = "work/best/task%03d.onnx" % TASK; OUT = "/tmp/ng/task%03d_v2.onnx" % TASK
COUP = {"Einsum", "MatMul", "Conv", "ConvTranspose", "GridSample"}
NOKERNEL = {"Div", "Mod", "Floor", "Ceil", "Round", "Pow", "Sqrt", "Exp", "Log",
            "Reciprocal", "Sin", "Cos", "Tan", "Tanh", "HardSigmoid", "Sigmoid",
            "Softmax", "Erf", "Elu", "Selu", "CumSum",  # CumSum: no f16 type support
            "ScatterND"}  # ScatterND reduction='add': no f16 CPU kernel (opset 16)
F = (TP.FLOAT, TP.FLOAT16)

m = onnx.load(SRC); g = m.graph
opset = m.opset_import[0].version
ORIG_OUT = g.output[0].type.tensor_type.elem_type  # output category (bool/int/float) is invariant
mi = shape_inference.infer_shapes(m)
dt = {vi.name: vi.type.tensor_type.elem_type for vi in mi.graph.value_info}
dt.update({i.name: i.data_type for i in g.initializer})
dt.update({vi.name: vi.type.tensor_type.elem_type for vi in list(g.input) + list(g.output)})
ini_t = {i.name: i.data_type for i in g.initializer}

# input-derived f32 closure (for coupler "reads input" test)
inderiv = {"input"}
changed = True
while changed:
    changed = False
    for n in g.node:
        if any(i in inderiv for i in n.input):
            for o in n.output:
                if dt.get(o) == TP.FLOAT and o not in inderiv:
                    inderiv.add(o); changed = True

# f32_required: float I/O of pinned nodes
f32_req = {"input"}
for n in g.node:
    pin = False
    if n.op_type in NOKERNEL:
        pin = True
    elif n.op_type in COUP and any((i in inderiv) for i in n.input if dt.get(i) == TP.FLOAT or i == "input"):
        pin = True
    elif "input" in n.input:
        # unified input-reader floor: a node consuming the raw f32 'input' must keep its float
        # operands f32 -- demoting a sibling would force an 18000B input->f16 cast (never worth it).
        pin = True
    if pin:
        f32_req |= {x for x in list(n.input) + list(n.output) if dt.get(x) in F}
# keep f32 the inits that pinned nodes consume
for x in list(f32_req):
    pass  # inits already included via I/O scan

# float tensors at opset<11 feeding a float Equal must stay f32 (no f16 Equal pre-11)
if opset < 11:
    for n in g.node:
        if n.op_type == "Equal" and any(dt.get(i) in F for i in n.input):
            f32_req |= {i for i in n.input if dt.get(i) in F}

def home(x):  # home dtype of a float tensor
    return TP.FLOAT if x in f32_req else TP.FLOAT16

# 1. demote inits not pinned f32
new = []
for it in g.initializer:
    if it.data_type == TP.FLOAT and it.name not in f32_req:
        new.append(numpy_helper.from_array(numpy_helper.to_array(it).astype(np.float16), it.name))
    elif it.data_type == TP.FLOAT16 and it.name in f32_req:
        # pre-existing f16 init pinned to f32 (e.g. consumed by a NOKERNEL Div): home() reports
        # f32 so no boundary cast is inserted, but the init is physically f16 -> type clash.
        # Promote to f32 (lossless, params count is dtype-invariant) so home() is truthful.
        new.append(numpy_helper.from_array(numpy_helper.to_array(it).astype(np.float32), it.name))
    else:
        new.append(it)
del g.initializer[:]; g.initializer.extend(new)

# 2. node dtype + boundary casts. node_dt = f32 if any output pinned else f16.
castcache = {}  # (tensor, to) -> castname
inserts = []  # (after_node_index, node)
def get_cast(x, to, idx):
    key = (x, to)
    if key in castcache:
        return castcache[key]
    nm = "%s_to%d" % (x, to)
    castcache[key] = nm
    inserts.append((idx, helper.make_node("Cast", [x], [nm], to=to, name="vcast_" + nm)))
    return nm

# producer index for ordering inserts
pidx = {}
for i, n in enumerate(g.node):
    for o in n.output:
        pidx[o] = i

for i, n in enumerate(g.node):
    out_f = [o for o in n.output if dt.get(o) in F]
    node_dt = TP.FLOAT if any(o in f32_req for o in n.output if dt.get(o) in F) else TP.FLOAT16
    # Cast nodes: set 'to' to the output's home dtype if it currently targets a float
    if n.op_type == "Cast":
        for a in n.attribute:
            if a.name == "to" and a.i in F:
                a.i = home(n.output[0])
        # a Cast's input stays as-is (often int/bool); no boundary cast on its input
        continue
    for k in range(len(n.input)):
        x = n.input[k]
        if dt.get(x) in F and home(x) != node_dt:
            after = pidx.get(x, -1)
            n.input[k] = get_cast(x, node_dt, after)

# apply inserts (descending index so positions stay valid); cast goes right after producer
for idx, node in sorted(inserts, key=lambda t: -t[0]):
    g.node.insert(idx + 1, node)

# 2b. splice out identity casts (Cast where input dtype == to): demotion can collapse a real
# f32->f16 boundary cast into a redundant f16->f16 one, which ORT DISABLE_ALL wraps in a
# clashing PrecisionFreeCast. Rewire each identity cast's consumers to its input and drop it.
del g.value_info[:]
mi3 = shape_inference.infer_shapes(m)
d3 = {vi.name: vi.type.tensor_type.elem_type for vi in mi3.graph.value_info}
d3.update({i.name: i.data_type for i in g.initializer})
d3.update({vi.name: vi.type.tensor_type.elem_type for vi in list(g.input) + list(g.output)})
drop = []
remap = {}
for n in g.node:
    if n.op_type == "Cast":
        to = next((a.i for a in n.attribute if a.name == "to"), None)
        if to is not None and d3.get(n.input[0]) == to and n.output[0] != "output":
            remap[n.output[0]] = n.input[0]; drop.append(n)
for d in drop:
    g.node.remove(d)
if remap:
    # resolve chains then rewire
    def res(x):
        seen = set()
        while x in remap and x not in seen:
            seen.add(x); x = remap[x]
        return x
    for n in g.node:
        for k in range(len(n.input)):
            if n.input[k] in remap:
                n.input[k] = res(n.input[k])

# 3. output dtype from final node
del g.value_info[:]
m2 = shape_inference.infer_shapes(m)
vt = {vi.name: vi.type.tensor_type.elem_type for vi in m2.graph.value_info}
vt.update({i.name: i.data_type for i in g.initializer})
fin = next(n for n in g.node if "output" in n.output)
if ORIG_OUT not in F:
    out_dt = ORIG_OUT  # bool/int output category is invariant under float demotion
elif fin.op_type == "Cast":
    out_dt = next(a.i for a in fin.attribute if a.name == "to")
else:
    out_dt = TP.FLOAT if fin.output[0] in f32_req else TP.FLOAT16
g.output[0].type.tensor_type.elem_type = out_dt
del g.value_info[:]
m = shape_inference.infer_shapes(m)
onnx.save(m, OUT)
print("saved", OUT, "| opset", opset, "f32_req", len(f32_req), "casts", len(inserts))


def onehot(grid):
    a = np.zeros((1, 10, 30, 30), np.float32)
    for r, row in enumerate(grid):
        for c, v in enumerate(row): a[0, v, r, c] = 1.0
    return a

task = json.load(open("neurogolf-2026/task%03d.json" % TASK))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
try:
    sess = ort.InferenceSession(OUT, so, providers=["CPUExecutionProvider"])
    ok = sum(np.array_equal(sess.run(["output"], {"input": onehot(e["input"])})[0] > 0.0,
                            onehot(e["output"]) > 0.0) for e in exs)
    print("DISABLE_ALL exact %d/%d" % (ok, len(exs)))
    if ok == len(exs):
        res = scorer.evaluate(onnx.load(OUT), task, run_examples=True)
        c = res.get("cost")
        print("cost", c, "ready", res.get("ready"),
              ("| %d -> gain +%.3f" % (OLD, math.log(OLD) - math.log(c))) if c else "cost=None")
except Exception as e:
    print("RUN FAILED:", str(e)[:300])
