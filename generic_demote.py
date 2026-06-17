# Generic f16 dtype-demote: keep input-coupled f32 (reads + coupler operands), demote the rest.
# Usage: python3 generic_demote.py <TASK> <OLDCOST>
# Auto-detects: reads = f32 outputs of input-consumers (kept f32 + Cast->f16, consumers rewired);
# KEEP_F32 inits = f32 inits feeding Einsum/MatMul/GridSample (operand-dtype-match floor).
# opset<11 safety: float Equal unsupported -> keep f32 any tensor feeding a float Equal.
# Verifies 266/... byte-exact + scorer cost. Byte-exact failure => DO NOT adopt (safe to try).
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0, "lab"); import scorer

TASK = int(sys.argv[1]); OLD = int(sys.argv[2])
SRC = "work/best/task%03d.onnx" % TASK; OUT = "/tmp/ng/task%03d_f16.onnx" % TASK
COUP = {"Einsum", "MatMul", "GridSample"}

m = onnx.load(SRC); g = m.graph
opset = m.opset_import[0].version
mi = shape_inference.infer_shapes(m)
dt = {vi.name: vi.type.tensor_type.elem_type for vi in mi.graph.value_info}
for vi in list(g.input) + list(g.output): dt[vi.name] = vi.type.tensor_type.elem_type
ini_t = {i.name: i.data_type for i in g.initializer}

# reads = f32 outputs of input-consumers (input-reader floor: keep f32, cast->f16 downstream)
reads = set()
for n in g.node:
    if "input" in n.input:
        reads |= {o for o in n.output if dt.get(o) == TP.FLOAT}
# COUPLER floor: f16 Einsum/MatMul have NO CPU kernel under scorer's ORT_DISABLE_ALL load
# (PrecisionFreeCast clash). Keep coupler float operands f32: their non-rewired reads stay f32,
# their feeding Casts stay ->f32, their init operands stay f32. Outputs stay f32 by inference.
coup_in = set()
for n in g.node:
    if n.op_type in COUP:
        coup_in |= {i for i in n.input if dt.get(i) == TP.FLOAT}
# KEEP_F32 inits = f32 inits operand of a coupler op
keep_inits = set()
for n in g.node:
    if n.op_type in COUP:
        keep_inits |= {i for i in n.input if i in ini_t and ini_t[i] == TP.FLOAT}
# opset<11: keep f32 tensors feeding a float Equal (f16 Equal unsupported pre-11)
keep_eq = set()
if opset < 11:
    for n in g.node:
        if n.op_type == "Equal":
            if any(dt.get(i) in (TP.FLOAT, TP.FLOAT16) for i in n.input):
                keep_eq |= {i for i in n.input}
# tensors to keep f32 (not demoted, not cast): reads + keep_eq computed tensors
KEEP_TENSORS = reads | (keep_eq - set(ini_t))

# 1. demote f32 inits except keep_inits (+ keep_eq inits)
new = []
for it in g.initializer:
    if it.data_type == TP.FLOAT and it.name not in keep_inits and it.name not in keep_eq:
        new.append(numpy_helper.from_array(numpy_helper.to_array(it).astype(np.float16), it.name))
    else:
        new.append(it)
del g.initializer[:]; g.initializer.extend(new)

# 2. rewire consumers of reads -> read_h16 ; SKIP coupler nodes (they keep the f32 read)
readmap = {R: R + "_h16" for R in reads}
for n in g.node:
    if n.op_type in COUP:
        continue
    for k in range(len(n.input)):
        if n.input[k] in readmap:
            n.input[k] = readmap[n.input[k]]
# but: if a read also feeds a float Equal at opset<11, that Equal must keep f32 -> revert its input
if opset < 11:
    for n in g.node:
        if n.op_type == "Equal":
            for k in range(len(n.input)):
                if n.input[k] in readmap.values():
                    orig = [r for r, h in readmap.items() if h == n.input[k]][0]
                    n.input[k] = orig  # keep f32 read for the Equal
# insert read casts after producers (only for reads whose _h16 is actually consumed)
used_h16 = {inp for n in g.node for inp in n.input}
pidx = {}
for i, n in enumerate(g.node):
    for o in n.output:
        if o in reads: pidx[o] = i
for R in sorted(reads, key=lambda r: -pidx[r]):
    if readmap[R] in used_h16:
        g.node.insert(pidx[R] + 1, helper.make_node("Cast", [R], [readmap[R]], to=TP.FLOAT16, name="cast_" + readmap[R]))

# 3. flip existing bool/int->FLOAT casts (to=1) to ->FLOAT16; but NOT casts feeding a coupler
#    (must stay f32) or a kept-f32 Equal
for n in g.node:
    if n.op_type == "Cast" and not n.name.startswith("cast_"):
        if any(o in keep_eq or o in coup_in for o in n.output):
            continue
        for a in n.attribute:
            if a.name == "to" and a.i == TP.FLOAT:
                a.i = TP.FLOAT16

# 4. set graph output dtype to what the final node actually yields (bool for comparisons,
#    Cast.to for a final Cast, else the (post-demote) dtype of its data input)
del g.value_info[:]
mi2 = shape_inference.infer_shapes(m)
vt = {vi.name: vi.type.tensor_type.elem_type for vi in mi2.graph.value_info}
vt.update({i.name: i.data_type for i in g.initializer})
BOOLOPS = {"Equal", "Greater", "GreaterOrEqual", "Less", "LessOrEqual", "And", "Or", "Not", "Xor"}
fin = next(n for n in g.node if "output" in n.output)
if fin.op_type in BOOLOPS:
    out_dt = TP.BOOL
elif fin.op_type == "Cast":
    out_dt = next(a.i for a in fin.attribute if a.name == "to")
else:
    out_dt = vt.get(fin.input[0], TP.FLOAT16)
g.output[0].type.tensor_type.elem_type = out_dt

# 5. reinfer + save
del g.value_info[:]
m = shape_inference.infer_shapes(m)
onnx.save(m, OUT)
print("saved", OUT, "| opset", opset, "reads", len(reads), "keep_inits", len(keep_inits), "keep_eq", len(keep_eq))


def onehot(grid):
    a = np.zeros((1, 10, 30, 30), np.float32)
    for r, row in enumerate(grid):
        for c, v in enumerate(row): a[0, v, r, c] = 1.0
    return a

task = json.load(open("neurogolf-2026/task%03d.json" % TASK))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
try:
    sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
    ok = sum(np.array_equal(sess.run(["output"], {"input": onehot(e["input"])})[0] > 0.0,
                            onehot(e["output"]) > 0.0) for e in exs)
    print("exact %d/%d" % (ok, len(exs)))
    if ok == len(exs):
        res = scorer.evaluate(onnx.load(OUT), task, run_examples=True)
        print("cost", res.get("cost"), "ready", res.get("ready"),
              "| %d -> gain +%.3f" % (OLD, math.log(OLD) - math.log(res.get("cost"))))
except Exception as e:
    print("RUN FAILED:", str(e)[:200])
