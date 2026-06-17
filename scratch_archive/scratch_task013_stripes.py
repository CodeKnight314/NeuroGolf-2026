"""task013: two single-cell seeds on the grid boundary define two parallel stripe lines;
the whole grid fills with the two colors interleaved, period = 2*(perpendicular gap), in the
increasing direction from the first seed. Both seeds on L/R edges -> horizontal stripes (col-
uniform); both on T/B edges -> vertical stripes (row-uniform). Variable size. 267/267 (probe).

WIN ANGLE: the pattern is a 1-D PROFILE on the repeat axis. Compute the periodic stripe pattern
from the column-profile (vertical case) AND the row-profile (horizontal case) with the SAME 1-D
code, then select by an isTB flag (transpose-unified). Only ONE 30x30 broadcast at the end."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs
COL = [1, 1, 1, 30]; ROW = [1, 1, 30, 1]; BIG2 = [1, 1, 30, 30]; SC = [1, 1, 1, 1]

# ---- constants ----
ini(np.arange(10), F32, "ar10")
ini(np.arange(30).reshape(1, 1, 1, 30).astype(np.float16), F16, "iotaC")
ini(np.arange(30).reshape(1, 1, 30, 1).astype(np.float16), F16, "iotaR")
for nm, v in [("one", 1), ("two", 2), ("big", 100), ("c99", 99), ("half", 0.5), ("zero", 0)]:
    ini(np.float16(v), F16, nm)
ini((np.arange(10) - 99).reshape(1, 10, 1, 1).astype(np.float16), F16, "palM99")
ini([1, 1, 1, 30], I64, "shC"); ini([1, 1, 30, 1], I64, "shR")
ini([3], I64, "axC"); ini([2], I64, "axR")

def genpat(pfx, prof, iota, axis, ax_in, S):
    mk = n("Greater", [prof, "half"], pfx+"mk", S, BOOL)
    mkf = n("Cast", [mk], pfx+"mkf", S, F16, to=F16)
    im = n("Mul", [iota, mkf], pfx+"im", S, F16)
    omm = n("Sub", ["one", mkf], pfx+"omm", S, F16)
    bigm = n("Mul", ["big", omm], pfx+"bigm", S, F16)
    mskd = n("Add", [im, bigm], pfx+"mskd", S, F16)
    c1 = n("ReduceMin", [mskd], pfx+"c1", SC, F16, axes=[axis], keepdims=1)
    c2 = n("ReduceMax", [im], pfx+"c2", SC, F16, axes=[axis], keepdims=1)
    d = n("Sub", [c2, c1], pfx+"d", SC, F16)
    dz = n("LessOrEqual", [d, "half"], pfx+"dz", SC, BOOL)   # d==0 (single-impulse discarded orient)
    dzf = n("Cast", [dz], pfx+"dzf", SC, F16, to=F16)
    dS = n("Add", [d, dzf], pfx+"dS", SC, F16)               # d_safe >=1, keeps Div finite
    eqc1 = n("Equal", [iota, c1], pfx+"eqc1", S, BOOL)
    eqc1f = n("Cast", [eqc1], pfx+"eqc1f", S, F16, to=F16)
    pa = n("Mul", [prof, eqc1f], pfx+"pa", S, F16)
    vA = n("ReduceSum", [pa, ax_in], pfx+"vA", SC, F16, keepdims=1)
    eqc2 = n("Equal", [iota, c2], pfx+"eqc2", S, BOOL)
    eqc2f = n("Cast", [eqc2], pfx+"eqc2f", S, F16, to=F16)
    pb = n("Mul", [prof, eqc2f], pfx+"pb", S, F16)
    vB = n("ReduceSum", [pb, ax_in], pfx+"vB", SC, F16, keepdims=1)
    rel = n("Sub", [iota, c1], pfx+"rel", S, F16)
    inR = n("GreaterOrEqual", [rel, "zero"], pfx+"inR", S, BOOL)
    inRf = n("Cast", [inR], pfx+"inRf", S, F16, to=F16)
    q = n("Div", [rel, dS], pfx+"q", S, F16)
    m = n("Floor", [q], pfx+"m", S, F16)
    md = n("Mul", [m, dS], pfx+"md", S, F16)
    isMul = n("Equal", [md, rel], pfx+"isMul", S, BOOL)
    isMulf = n("Cast", [isMul], pfx+"isMulf", S, F16, to=F16)
    lit = n("Mul", [inRf, isMulf], pfx+"lit", S, F16)
    mq = n("Div", [m, "two"], pfx+"mq", S, F16)
    m2 = n("Floor", [mq], pfx+"m2", S, F16)
    twom2 = n("Mul", ["two", m2], pfx+"twom2", S, F16)
    par = n("Sub", [m, twom2], pfx+"par", S, F16)
    even = n("Sub", ["one", par], pfx+"even", S, F16)
    dAB = n("Sub", [vA, vB], pfx+"dAB", SC, F16)
    sel0 = n("Mul", [dAB, even], pfx+"sel0", S, F16)
    colorSel = n("Add", [vB, sel0], pfx+"cs", S, F16)
    return n("Mul", [lit, colorSel], pfx+"pat", S, F16)

# ---- profiles (1-D) ----
n("Einsum", ["input", "ar10"], "cpRaw", [1, 30], F32, equation="bchw,c->bw")
n("Reshape", ["cpRaw", "shC"], "cpR4", COL, F32); n("Cast", ["cpR4"], "colProf", COL, F16, to=F16)
n("Einsum", ["input", "ar10"], "rpRaw", [1, 30], F32, equation="bchw,c->bh")
n("Reshape", ["rpRaw", "shR"], "rpR4", ROW, F32); n("Cast", ["rpR4"], "rowProf", ROW, F16, to=F16)
n("Einsum", ["input"], "ccRaw", [1, 30], F32, equation="bchw->bw")
n("Reshape", ["ccRaw", "shC"], "ccR4", COL, F32); n("Cast", ["ccR4"], "colCnt", COL, F16, to=F16)
n("Einsum", ["input"], "rcRaw", [1, 30], F32, equation="bchw->bh")
n("Reshape", ["rcRaw", "shR"], "rcR4", ROW, F32); n("Cast", ["rcR4"], "rowCnt", ROW, F16, to=F16)
n("ReduceMax", ["colCnt"], "Hh", SC, F16, axes=[3], keepdims=1)

# ---- isTB: no seed on an interior row ----
n("Greater", ["rowProf", "half"], "rsMk", ROW, BOOL); n("Cast", ["rsMk"], "rsMkf", ROW, F16, to=F16)
n("GreaterOrEqual", ["iotaR", "one"], "ge1", ROW, BOOL); n("Cast", ["ge1"], "ge1f", ROW, F16, to=F16)
n("Sub", ["Hh", "two"], "Hm2", SC, F16)
n("LessOrEqual", ["iotaR", "Hm2"], "le", ROW, BOOL); n("Cast", ["le"], "lef", ROW, F16, to=F16)
n("Mul", ["ge1f", "lef"], "intW", ROW, F16)
n("Mul", ["rsMkf", "intW"], "prodIS", ROW, F16)
n("ReduceSum", ["prodIS", "axR"], "intSeed", SC, F16, keepdims=1)
n("Less", ["intSeed", "half"], "isTBb", SC, BOOL); n("Cast", ["isTBb"], "isTBf", SC, F16, to=F16)

# ---- select profile by orientation, then ONE pattern computation (no NaN case) ----
n("Reshape", ["rowProf", "shC"], "rowProfC", COL, F16)       # row profile reinterpreted on col axis
n("Sub", ["one", "isTBf"], "nisTBf", SC, F16)
n("Mul", ["isTBf", "colProf"], "upA", COL, F16)
n("Mul", ["nisTBf", "rowProfC"], "upB", COL, F16)
n("Add", ["upA", "upB"], "unifProf", COL, F16)               # repeat-axis profile (always 2 impulses)
uP = genpat("u_", "unifProf", "iotaC", 3, "axC", COL)         # pattern along the repeat axis (1,1,1,30)
n("Reshape", [uP, "shR"], "uPR", ROW, F16)                   # same pattern placed along rows

# ---- combine (transpose-unified) + sentinel-via-(palette-99) re-onehot ----
n("Mul", ["isTBf", uP], "term1", COL, F16)
n("Mul", ["nisTBf", "uPR"], "term2", ROW, F16)
n("Sub", ["term1", "c99"], "t1m99", COL, F16)
n("Add", ["t1m99", "term2"], "pm99", BIG2, F16)              # 30x30 broadcast of (pattern-99)
n("Greater", ["colCnt", "half"], "colInb", COL, BOOL); n("Cast", ["colInb"], "colInf", COL, F16, to=F16)
n("Greater", ["rowCnt", "half"], "rowInb", ROW, BOOL); n("Cast", ["rowInb"], "rowInf", ROW, F16, to=F16)
n("Mul", ["colInf", "rowInf"], "IGf", BIG2, F16)            # in-grid mask
n("Mul", ["IGf", "pm99"], "igpm", BIG2, F16)                # in-grid: pattern-99; off-grid: 0
n("Equal", ["igpm", "palM99"], "output", [1, 10, 30, 30], BOOL)  # off-grid 0 matches no (ch-99)

g = H.make_graph(nodes, "t013", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True)
path = "/tmp/ng/task013_stripes.onnx"; onnx.save(m, path)

import onnxruntime as ort
task = json.load(open("neurogolf-2026/task013.json"))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
ok = 0
for e in exs:
    bm = scorer.convert_to_numpy(e)
    if bm is None: continue
    out = sess.run(["output"], {"input": bm["input"]})[0]
    if np.array_equal((out > 0.0).astype(np.float32), bm["output"]): ok += 1
print(f"ORT exact: {ok}/{len(exs)}")
r = scorer.evaluate(m, task, run_examples=True)
print("cost", r.get("cost"), "params", r.get("params"), "memory", r.get("memory"),
      "points", round(r.get("points", 0), 3), "ready", r.get("ready"))
