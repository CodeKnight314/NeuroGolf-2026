# uint8-island demote: starting from an already-f16-demoted net (work/best), push f16
# tensors that hold ONLY non-negative integers <=255 down to uint8 (1B vs 2B/elem) where
# they flow through uint8-safe ops, with boundary Casts at the f16 interface. Mirrors
# demote_v2's home-dtype + boundary-cast framework, adding a third tier (uint8).
#
# A node "runs uint8" iff op in U8OPS AND all its float inputs are u8-ok (nonneg int <=255,
# observed over all examples) and NOT f32-pinned AND all its float outputs are u8-ok. uint8
# arithmetic is then EXACT on these values: Sub never underflows (outputs verified >=0), Mul
# never overflows (outputs verified <=255). f32-pinned tensors are left untouched.
# Verifies byte-exact UNDER ORT_DISABLE_ALL (the gate's mode).
# Usage: python3 maskdemote.py <TASK> <OLDCOST>
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0, "lab"); import scorer

TASK = int(sys.argv[1]); OLD = int(sys.argv[2])
SRC = "work/best/task%03d.onnx" % TASK; OUT = "/tmp/ng/task%03d_u8.onnx" % TASK
COUP = {"Einsum", "MatMul", "Conv", "ConvTranspose", "GridSample"}
NOKERNEL = {"Div", "Mod", "Floor", "Ceil", "Round", "Pow", "Sqrt", "Exp", "Log",
            "Reciprocal", "Sin", "Cos", "Tan", "Tanh", "HardSigmoid", "Sigmoid",
            "Softmax", "Erf", "Elu", "Selu", "CumSum"}
# ops whose CPU kernel is exact on uint8 for nonneg-int operands with in-range results.
U8OPS = {"Add", "Sub", "Mul", "Max", "Min", "MaxPool", "Relu", "Identity",
         "Concat", "Pad", "Slice", "Transpose", "Reshape", "Tile", "Squeeze",
         "Unsqueeze", "Gather", "Flatten", "Expand", "DepthToSpace", "SpaceToDepth"}
F = (TP.FLOAT, TP.FLOAT16)

m = onnx.load(SRC); g = m.graph
opset = m.opset_import[0].version
ORIG_OUT = g.output[0].type.tensor_type.elem_type
mi = shape_inference.infer_shapes(m)
dt = {vi.name: vi.type.tensor_type.elem_type for vi in mi.graph.value_info}
dt.update({i.name: i.data_type for i in g.initializer})
dt.update({vi.name: vi.type.tensor_type.elem_type for vi in list(g.input) + list(g.output)})

# ---- 1. observe per-tensor value stats over all examples (u8-ok = nonneg int <=255) ----
def onehot(grid):
    a = np.zeros((1, 10, 30, 30), np.float32)
    for r, row in enumerate(grid):
        for c, v in enumerate(row): a[0, v, r, c] = 1.0
    return a

task = json.load(open("neurogolf-2026/task%03d.json" % TASK))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])

# expose every float intermediate as an output and run the ORIGINAL net
probe = onnx.load(SRC); pg = probe.graph
exist = {o.name for o in pg.output}
float_names = [k for k, v in dt.items() if v in F]
for nm in float_names:
    if nm not in exist and nm != "input":
        pg.output.append(helper.make_tensor_value_info(nm, dt[nm], None))
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
psess = ort.InferenceSession(probe.SerializeToString(), so, providers=["CPUExecutionProvider"])
outnames = [o.name for o in pg.output if o.name != "input"]
u8_ok = {k: True for k in float_names}
seen = set()
for e in exs:
    res = psess.run(outnames, {"input": onehot(e["input"])})
    for nm, arr in zip(outnames, res):
        if nm not in u8_ok:
            continue
        seen.add(nm)
        a = np.asarray(arr)
        if a.size == 0:
            continue
        if not (a.min() >= 0 and a.max() <= 255 and np.allclose(a, np.round(a))):
            u8_ok[nm] = False
# initializer value stats
for it in g.initializer:
    if it.data_type in F:
        a = numpy_helper.to_array(it)
        u8_ok[it.name] = bool(a.size and a.min() >= 0 and a.max() <= 255 and np.allclose(a, np.round(a)))
# a float tensor we never observed (e.g. unused) -> not safe to demote
for nm in float_names:
    if nm not in seen and nm not in {i.name for i in g.initializer}:
        u8_ok[nm] = False

# ---- 2. f32-pinned island (identical to demote_v2) ----
inderiv = {"input"}
changed = True
while changed:
    changed = False
    for n in g.node:
        if any(i in inderiv for i in n.input):
            for o in n.output:
                if dt.get(o) == TP.FLOAT and o not in inderiv:
                    inderiv.add(o); changed = True
f32_req = {"input"}
for n in g.node:
    pin = False
    if n.op_type in NOKERNEL:
        pin = True
    elif n.op_type in COUP and any((i in inderiv) for i in n.input if dt.get(i) == TP.FLOAT or i == "input"):
        pin = True
    elif "input" in n.input:
        pin = True
    if pin:
        f32_req |= {x for x in list(n.input) + list(n.output) if dt.get(x) in F}
if opset < 11:
    for n in g.node:
        if n.op_type == "Equal" and any(dt.get(i) in F for i in n.input):
            f32_req |= {i for i in n.input if dt.get(i) in F}

# ---- 3. which nodes run uint8 ----
def node_runs_u8(n):
    if n.op_type not in U8OPS:
        return False
    fin = [x for x in n.input if dt.get(x) in F]
    fout = [o for o in n.output if dt.get(o) in F]
    if not fout:
        return False
    for x in fin:
        if x in f32_req or not u8_ok.get(x, False):
            return False
    for o in fout:
        if o in f32_req or not u8_ok.get(o, False):
            return False
    return True

CMP = {"Equal", "Greater", "Less", "GreaterOrEqual", "LessOrEqual"}  # consume u8, emit bool
runs_u8 = {n.output[0]: node_runs_u8(n) for n in g.node}
producer = {}
for n in g.node:
    for o in n.output:
        producer[o] = n
consumers0 = {}
for n in g.node:
    for x in n.input:
        consumers0.setdefault(x, []).append(n)

# Profitability prune: a u8 node whose float output feeds a consumer that is neither
# u8-running nor a comparison sink would force a u8->f16 cast-back (adds a full-size f16
# tensor -> net loss). Disable u8 for such nodes; iterate to fixpoint (disabling a node
# can strand its u8 producer). Leaves only cheap f16->u8 entry casts at island edges.
changed = True
while changed:
    changed = False
    for n in g.node:
        if not runs_u8.get(n.output[0], False):
            continue
        for o in n.output:
            if dt.get(o) not in F:
                continue
            for c in consumers0.get(o, []):
                ok = runs_u8.get(c.output[0], False) or c.op_type in CMP
                if not ok:
                    runs_u8[n.output[0]] = False; changed = True
                    break
            if not runs_u8[n.output[0]]:
                break

# initializer is uint8-tier iff u8-ok AND every float consumer runs uint8
consumers = {}
for n in g.node:
    for x in n.input:
        consumers.setdefault(x, []).append(n)
init_u8 = {}
for it in g.initializer:
    if it.data_type in F and it.name not in f32_req and u8_ok.get(it.name, False):
        cs = consumers.get(it.name, [])
        init_u8[it.name] = bool(cs) and all(runs_u8.get(c.output[0], False) for c in cs)

def tier(x):  # storage/home dtype of a float tensor
    if x in f32_req:
        return TP.FLOAT
    if x in init_u8:
        return TP.UINT8 if init_u8[x] else TP.FLOAT16
    p = producer.get(x)
    if p is not None and runs_u8.get(p.output[0], False):
        return TP.UINT8
    return TP.FLOAT16

def node_dt(n):
    if runs_u8.get(n.output[0], False):
        return TP.UINT8
    # comparison sinks: run u8 (accept u8 inputs, emit bool) iff every float input is u8-tier
    if n.op_type in CMP:
        fin = [x for x in n.input if dt.get(x) in F]
        if fin and all(tier(x) == TP.UINT8 for x in fin):
            return TP.UINT8
    return TP.FLOAT if any(o in f32_req for o in n.output if dt.get(o) in F) else TP.FLOAT16

# ---- 4. rewrite inits ----
new = []
for it in g.initializer:
    if it.data_type == TP.FLOAT16 or it.data_type == TP.FLOAT:
        t = tier(it.name)
        arr = numpy_helper.to_array(it)
        if t == TP.UINT8:
            new.append(numpy_helper.from_array(arr.astype(np.uint8), it.name))
        elif t == TP.FLOAT16:
            new.append(numpy_helper.from_array(arr.astype(np.float16), it.name))
        elif it.data_type == TP.FLOAT16:
            # tier()==FLOAT (pinned to f32_req, e.g. consumed by NOKERNEL Mod) but the init is
            # physically f16: home reports f32 so no boundary cast is inserted -> type clash.
            # Promote to f32 (lossless, params count is dtype-invariant). Mirrors demote_v2 fix.
            new.append(numpy_helper.from_array(arr.astype(np.float32), it.name))
        else:
            new.append(it)
    else:
        new.append(it)
del g.initializer[:]; g.initializer.extend(new)

# ---- 5. boundary casts ----
castcache = {}
inserts = []
pidx = {}
for i, n in enumerate(g.node):
    for o in n.output:
        pidx[o] = i

def get_cast(x, to, idx):
    key = (x, to)
    if key in castcache:
        return castcache[key]
    nm = "%s_to%d" % (x, to)
    castcache[key] = nm
    inserts.append((idx, helper.make_node("Cast", [x], [nm], to=to, name="ucast_" + nm)))
    return nm

for i, n in enumerate(g.node):
    nd = node_dt(n)
    if n.op_type == "Cast":
        for a in n.attribute:
            if a.name == "to" and a.i in F:
                a.i = tier(n.output[0])
        continue
    for k in range(len(n.input)):
        x = n.input[k]
        if dt.get(x) in F and tier(x) != nd:
            after = pidx.get(x, -1)
            n.input[k] = get_cast(x, nd, after)

for idx, node in sorted(inserts, key=lambda t: -t[0]):
    g.node.insert(idx + 1, node)

# ---- 5b. splice identity casts (input dtype already == to) ----
del g.value_info[:]
mi3 = shape_inference.infer_shapes(m)
d3 = {vi.name: vi.type.tensor_type.elem_type for vi in mi3.graph.value_info}
d3.update({i.name: i.data_type for i in g.initializer})
d3.update({vi.name: vi.type.tensor_type.elem_type for vi in list(g.input) + list(g.output)})
drop = []; remap = {}
for n in g.node:
    if n.op_type == "Cast":
        to = next((a.i for a in n.attribute if a.name == "to"), None)
        if to is not None and d3.get(n.input[0]) == to and n.output[0] != "output":
            remap[n.output[0]] = n.input[0]; drop.append(n)
for d in drop:
    g.node.remove(d)
if remap:
    def res(x):
        s = set()
        while x in remap and x not in s:
            s.add(x); x = remap[x]
        return x
    for n in g.node:
        for k in range(len(n.input)):
            if n.input[k] in remap:
                n.input[k] = res(n.input[k])

# ---- 6. output dtype invariant ----
del g.value_info[:]
m2 = shape_inference.infer_shapes(m)
fin = next(n for n in g.node if "output" in n.output)
if ORIG_OUT not in F:
    out_dt = ORIG_OUT
elif fin.op_type == "Cast":
    out_dt = next(a.i for a in fin.attribute if a.name == "to")
else:
    out_dt = tier(fin.output[0])
g.output[0].type.tensor_type.elem_type = out_dt
del g.value_info[:]
m = shape_inference.infer_shapes(m)
onnx.save(m, OUT)
n_u8 = sum(1 for v in runs_u8.values() if v)
print("saved", OUT, "| opset", opset, "u8-nodes", n_u8, "casts", len(inserts))

so2 = ort.SessionOptions(); so2.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
try:
    sess = ort.InferenceSession(OUT, so2, providers=["CPUExecutionProvider"])
    ok = sum(np.array_equal(sess.run(["output"], {"input": onehot(e["input"])})[0] > 0.0,
                            onehot(e["output"]) > 0.0) for e in exs)
    print("DISABLE_ALL exact %d/%d" % (ok, len(exs)))
    if ok == len(exs):
        r = scorer.evaluate(onnx.load(OUT), task, run_examples=True)
        c = r.get("cost")
        print("cost", c, "ready", r.get("ready"),
              ("| %d -> gain +%.3f" % (OLD, math.log(OLD) - math.log(c))) if c else "cost=None")
except Exception as e:
    print("RUN FAILED:", str(e)[:300])
