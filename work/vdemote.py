# VALUE-BASED type-propagation demote. Profiles every f16 intermediate's actual value range over
# all examples; demotes to u8 ONLY tensors that are always integer in [0,255]; keeps the rest f16.
# No-u8-kernel ops (ReduceSum/ReduceMean/Conv/ConvTranspose/MatMul/Einsum/CumSum/ReduceMax/ReduceMin)
# run in f16 islands. Sum->chained Add, Min/Max->Where. Boundary Casts inserted uniformly by giving
# each node an operating dtype and casting mismatched float inputs/outputs. Verify byte-exact.
# usage: python3 /tmp/vdemote.py <N> <OLD>
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0, "lab"); import scorer

N = int(sys.argv[1]); OLD = int(sys.argv[2])
SRC = "work/best/task%03d.onnx" % N; OUT = "/tmp/ng/task%03d_u8.onnx" % N
ISLAND = {"ReduceSum","ReduceMean","ReduceProd","ReduceL1","ReduceL2","Conv","ConvTranspose",
          "MatMul","Einsum","Gemm","CumSum","ReduceMax","ReduceMin","ReduceMin"}
CMP = {"Greater","Less","GreaterOrEqual","LessOrEqual","Equal"}  # float-in, bool-out
NOTOUCH = {TP.INT64, TP.INT32, TP.BOOL, TP.INT8, TP.UINT16, TP.INT16}

_src = onnx.load(SRC)
if max((o.version for o in _src.opset_import if (o.domain or "") in ("", "ai.onnx")), default=14) < 14:
    from onnx import version_converter
    _src = version_converter.convert_version(_src, 14)   # u8 Add/Sub/Mul need opset 14; migrates axes-attr ops
m = shape_inference.infer_shapes(_src); g = m.graph
vi = {v.name: v for v in list(g.value_info) + list(g.input) + list(g.output)}
def et(n):
    return vi[n].type.tensor_type.elem_type if n in vi else None
def shp(n): return [d.dim_value for d in vi[n].type.tensor_type.shape.dim] if n in vi else None
node_out = {o: nd for nd in g.node for o in nd.output}
init_t = {i.name: i.data_type for i in g.initializer}

# ---- A) profile f16 intermediates over all examples (DISABLE_ALL keeps tensors unfused) ----
f16_inter = [n for n in vi if et(n) == TP.FLOAT16 and n in node_out]
def onehot(grid):
    a = np.zeros((1, 10, 30, 30), np.float32)
    for r, row in enumerate(grid):
        for c, v in enumerate(row): a[0, v, r, c] = 1.0
    return a
task = json.load(open("neurogolf-2026/task%03d.json" % N))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
pm = onnx.load(SRC); pg = pm.graph
have = {o.name for o in pg.output}
for n in f16_inter:
    if n not in have: pg.output.append(helper.make_tensor_value_info(n, TP.FLOAT16, None))
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
psess = ort.InferenceSession(pm.SerializeToString(), so, providers=["CPUExecutionProvider"])
onames = [o.name for o in psess.get_outputs()]
rng = {n: [1e9, -1e9, True] for n in f16_inter}
for e in exs:
    outs = psess.run(onames, {"input": onehot(e["input"])})
    for nm, arr in zip(onames, outs):
        if nm in rng:
            a = np.asarray(arr).astype(np.float64)
            if a.size:
                rng[nm][0] = min(rng[nm][0], float(a.min())); rng[nm][1] = max(rng[nm][1], float(a.max()))
                if not np.all(a == np.floor(a)): rng[nm][2] = False
def u8safe(n):
    if n in rng:
        lo, hi, integ = rng[n]
        return integ and lo >= 0 and hi <= 255
    return False
# ---- B) assign final dtype per tensor ----
def D(n):
    if n in init_t:
        if init_t[n] == TP.FLOAT16:
            arr = numpy_helper.to_array(next(i for i in g.initializer if i.name == n))
            ok = (not np.any(np.isnan(arr)) and not np.any(np.isinf(arr)) and np.all(arr >= 0)
                  and np.all(arr <= 255) and np.all(arr == np.floor(arr)))
            return TP.UINT8 if ok else TP.FLOAT16
        return init_t[n]
    e = et(n)
    if e == TP.FLOAT16:
        return TP.UINT8 if u8safe(n) else TP.FLOAT16
    return e
# demote inits
for init in list(g.initializer):
    if init.data_type == TP.FLOAT16 and D(init.name) == TP.UINT8:
        init.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.uint8), init.name))

# ---- C) rebuild with casts ----
new = []; _cc = {}
def cast(x, to):
    if (x, to) in _cc: return _cc[(x, to)]
    nm = "_v_%s_%d" % (x, to)
    new.append(helper.make_node("Cast", [x], [nm], to=to, name=nm + "_c"))
    g.value_info.append(helper.make_tensor_value_info(nm, to, shp(x)))
    _cc[(x, to)] = nm; return nm
FLOAT = {TP.FLOAT16, TP.UINT8, TP.FLOAT}
WIDTH = {TP.UINT8: 1, TP.FLOAT16: 2, TP.FLOAT: 3}   # u8 < f16 < f32; upcast always exact
def widest(cands):
    fs = [d for d in cands if d in WIDTH]
    return max(fs, key=lambda d: WIDTH[d]) if fs else TP.UINT8
def emit(op, ins, outs, attrs=None, name=None):
    nd = helper.make_node(op, ins, outs, name=name or (outs[0] + "_" + op))
    if attrs: nd.attribute.extend(attrs)
    new.append(nd)
for nd in g.node:
    op = nd.op_type; ins = list(nd.input); outs = list(nd.output)
    if op == "Cast":
        # if target f16 but output is u8-safe, demote the cast target to u8
        newto = None
        for a in nd.attribute:
            if a.name == "to":
                if a.i == TP.FLOAT16 and D(outs[0]) == TP.UINT8: a.i = TP.UINT8
                newto = a.i
        new.append(nd); continue
    # operating dtype = widest float among operands + output (upcasts exact; one downcast to the
    # output's profiled-safe dtype). f32 islands stay f32 -> fractional thresholds preserved.
    if op in CMP:
        OD = widest([D(x) for x in ins])              # output is bool
    elif op == "Where":
        OD = widest([D(x) for x in ins[1:]] + [D(outs[0])])   # input0 is bool cond
    else:
        OD = widest([D(x) for x in ins] + [D(outs[0])])
    if op in ISLAND and OD == TP.UINT8: OD = TP.FLOAT16        # no u8 kernel for reductions/conv/cumsum
    # cast float inputs to OD (skip bool cond of Where = input0, skip int axes)
    fixed = []
    for idx, x in enumerate(ins):
        if not x: fixed.append(x); continue
        dx = D(x)
        if op == "Where" and idx == 0: fixed.append(x); continue       # bool cond
        if dx in FLOAT and OD in FLOAT and dx != OD: fixed.append(cast(x, OD))
        else: fixed.append(x)
    # emit op (defeating Sum/Min/Max)
    if op == "Sum" and len(fixed) >= 2:
        acc = fixed[0]
        for k in range(1, len(fixed)):
            o = (outs[0] + "_od") if (k == len(fixed) - 1 and D(outs[0]) != OD) else (outs[0] if k == len(fixed)-1 else outs[0] + "_s%d" % k)
            emit("Add", [acc, fixed[k]], [o], name=outs[0] + "_a%d" % k)
            if k < len(fixed) - 1: g.value_info.append(helper.make_tensor_value_info(o, OD, shp(outs[0])))
            acc = o
        prod_out = acc
    elif op in ("Min", "Max") and len(fixed) >= 2 and all(D(x) in FLOAT for x in ins):
        cmp = "Greater" if op == "Max" else "Less"            # n-ary -> chained Where
        acc = fixed[0]
        for k in range(1, len(fixed)):
            cb = outs[0] + "_cmp%d" % k
            emit(cmp, [acc, fixed[k]], [cb], name=outs[0] + "_c%d" % k)
            g.value_info.append(helper.make_tensor_value_info(cb, TP.BOOL, shp(outs[0])))
            last = (k == len(fixed) - 1)
            o = (outs[0] + "_od" if D(outs[0]) != OD else outs[0]) if last else outs[0] + "_mm%d" % k
            emit("Where", [cb, acc, fixed[k]], [o], name=outs[0] + "_w%d" % k)
            if not last: g.value_info.append(helper.make_tensor_value_info(o, OD, shp(outs[0])))
            acc = o
        prod_out = acc
    elif op in ISLAND:
        prod_out = outs[0] + "_od" if D(outs[0]) != OD else outs[0]
        emit(op, fixed, [prod_out], attrs=nd.attribute, name=nd.name or outs[0] + "_isl")
    elif op == "Relu" and OD == TP.UINT8:
        emit("Identity", [fixed[0]], [outs[0]], name=outs[0] + "_relu_id")   # Relu(u8>=0) is identity
        prod_out = outs[0]
    else:
        # handle MULTI-OUTPUT ops (Split etc.): emit all outputs, back-cast each
        prod_outs = []
        for o in outs:
            po = o + "_od" if (D(o) in FLOAT and D(o) != OD) else o
            prod_outs.append(po)
        emit(op, fixed, prod_outs, attrs=nd.attribute, name=nd.name or None)
        for o, po in zip(outs, prod_outs):
            if po != o:
                g.value_info.append(helper.make_tensor_value_info(po, OD, shp(o)))
                emit("Cast", [po], [o], attrs=[helper.make_attribute("to", D(o))], name=o + "_back")
        prod_out = outs[0]   # shared back-cast below is a no-op for the else branch
    # cast op output back to its assigned dtype if it differs from OD
    if prod_out != outs[0]:
        g.value_info.append(helper.make_tensor_value_info(prod_out, OD, shp(outs[0])))
        emit("Cast", [prod_out], [outs[0]], attrs=[helper.make_attribute("to", D(outs[0]))], name=outs[0] + "_back")
# topological sort (cast insertion can break original order)
avail = set(i.name for i in g.initializer) | set(i.name for i in g.input) | {""}
ordered = []; pend = list(new); guard = 0
while pend and guard < len(pend) * 4 + 10:
    prog = False; nxt = []
    for nd in pend:
        if all((x in avail) for x in nd.input):
            ordered.append(nd); avail.update(nd.output); prog = True
        else:
            nxt.append(nd)
    pend = nxt; guard += 1
    if not prog: break
if pend:
    print("WARN topo: %d nodes unresolved (e.g. %s <- %s)" % (len(pend), pend[0].op_type,
          [x for x in pend[0].input if x not in avail][:3]))
    ordered.extend(pend)
del g.node[:]; g.node.extend(ordered)
# retype value_info/outputs to assigned dtype
for v in list(g.value_info) + list(g.output):
    nd2 = D(v.name)
    if v.type.tensor_type.elem_type in (TP.FLOAT16, TP.UINT8) and nd2 in (TP.FLOAT16, TP.UINT8):
        v.type.tensor_type.elem_type = nd2
try: m = shape_inference.infer_shapes(m)
except Exception as ex: print("infer warn:", str(ex)[:120])
onnx.save(m, OUT)
nu8 = sum(1 for n in f16_inter if u8safe(n))
print("saved %s | f16 inter %d, u8-safe %d, kept-f16 %d" % (OUT, len(f16_inter), nu8, len(f16_inter)-nu8))

so2 = ort.SessionOptions(); so2.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
try:
    sess = ort.InferenceSession(OUT, so2, providers=["CPUExecutionProvider"])
except Exception as ex:
    print("LOAD ERR:", str(ex)[:200]); sys.exit(1)
ok = 0
for e in exs:
    try:
        out = sess.run(["output"], {"input": onehot(e["input"])})[0]
        if np.array_equal(out > 0.0, onehot(e["output"]) > 0.0): ok += 1
    except Exception as ex:
        print("RUN ERR:", str(ex)[:160]); break
print("DISABLE_ALL exact %d/%d" % (ok, len(exs)))
if ok == len(exs):
    res = scorer.evaluate(onnx.load(OUT), task, run_examples=True); c = res.get("cost")
    print("cost", c, "ready", res.get("ready"),
          ("| %d -> gain +%.4f" % (OLD, math.log(OLD) - math.log(c))) if c else "cost=None")
