"""task154: reflect each colour-5 shape OUTSIDE the colour-2 box across the nearest
box edge INTO the interior (distance preserved); remove the outside 5s, keep the box.
Fixed 15x15 grid. Guarded-Gather reflection (task112 pattern). See notes/task154.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
N = 15
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs

ini(np.arange(1, 11).reshape(1, 10, 1, 1), F32, "wconv")
ini(np.arange(1, 11).reshape(1, 10, 1, 1), F16, "pal")
for nm, v in [("c0", 0.), ("c1", 1.), ("c3", 3.), ("c6", 6.), ("half", .5),
              ("big", 100.), ("two", 2.), ("hi", float(N - 1)), ("padlane", float(N))]:
    ini(np.float16(v), F16, nm)
ini(np.arange(N), F16, "iota")                  # (N,)
ini(np.arange(N).reshape(N, 1), F16, "iotaC")   # (N,1)
ini(np.arange(N).reshape(1, N), F16, "iotaR")   # (1,N)
ini([0, 0], I64, "cs0"); ini([N, N], I64, "csN"); ini([2, 3], I64, "cax23")
ini([N, N], I64, "shNN"); ini([1, 1, N, N], I64, "sh4")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")
ini([0, 0, 0, 1], I64, "padc")   # pad axis1 end +1 (for col reflect): (N,N)->(N,N+1)
ini([0, 0, 1, 0], I64, "padr")   # pad axis0 end +1 (for row reflect): (N,N)->(N+1,N)

# value plane cropped to NxN
n("Conv", ["input", "wconv"], "V4", [1, 1, 30, 30], F32)
n("Slice", ["V4", "cs0", "csN", "cax23"], "VN", [1, 1, N, N], F32)
n("Cast", ["VN"], "VNf", [1, 1, N, N], F16, to=F16)
n("Reshape", ["VNf", "shNN"], "V", [N, N], F16)

# box (colour2 -> V==3) bbox edges
n("Equal", ["V", "c3"], "box", [N, N], BOOL)
n("Cast", ["box"], "boxf", [N, N], F16, to=F16)
n("ReduceMax", ["boxf"], "row2", [N, 1], F16, axes=[1], keepdims=1)
n("ReduceMax", ["boxf"], "col2", [1, N], F16, axes=[0], keepdims=1)
n("Mul", ["iotaC", "row2"], "ir", [N, 1], F16)
n("ReduceMax", ["ir"], "bot", [], F16, axes=[0, 1], keepdims=0)
n("Sub", ["c1", "row2"], "nr2", [N, 1], F16); n("Mul", ["nr2", "big"], "nrb", [N, 1], F16)
n("Add", ["ir", "nrb"], "irm", [N, 1], F16); n("ReduceMin", ["irm"], "top", [], F16, axes=[0, 1], keepdims=0)
n("Mul", ["iotaR", "col2"], "ic", [1, N], F16)
n("ReduceMax", ["ic"], "right", [], F16, axes=[0, 1], keepdims=0)
n("Sub", ["c1", "col2"], "nc2", [1, N], F16); n("Mul", ["nc2", "big"], "ncb", [1, N], F16)
n("Add", ["ic", "ncb"], "icm", [1, N], F16); n("ReduceMin", ["icm"], "left", [], F16, axes=[0, 1], keepdims=0)

# colour-5 plane (V==6) split into the 4 outside regions
n("Equal", ["V", "c6"], "F", [N, N], BOOL)
n("Less", ["iotaC", "top"], "mtopR", [N, 1], BOOL)
n("Greater", ["iotaC", "bot"], "mbotR", [N, 1], BOOL)
n("GreaterOrEqual", ["iotaC", "top"], "geT", [N, 1], BOOL)
n("LessOrEqual", ["iotaC", "bot"], "leB", [N, 1], BOOL)
n("And", ["geT", "leB"], "minR", [N, 1], BOOL)
n("Less", ["iotaR", "left"], "mlefC", [1, N], BOOL)
n("Greater", ["iotaR", "right"], "mrigC", [1, N], BOOL)
n("And", ["F", "mtopR"], "Ftop", [N, N], BOOL)
n("And", ["F", "mbotR"], "Fbot", [N, N], BOOL)
n("And", ["F", "mlefC"], "And_FL", [N, N], BOOL)
n("And", ["And_FL", "minR"], "Fleft", [N, N], BOOL)
n("And", ["F", "mrigC"], "And_FR", [N, N], BOOL)
n("And", ["And_FR", "minR"], "Fright", [N, N], BOOL)

# guarded reflection index helper: idx = 2*edge - iota, out-of-[0,N-1] -> pad lane N
def refl_idx(edge, name):
    n("Mul", [edge, "two"], name + "_2e", [], F16)
    n("Sub", [name + "_2e", "iota"], name + "_raw", [N], F16)
    n("GreaterOrEqual", [name + "_raw", "c0"], name + "_g0", [N], BOOL)
    n("LessOrEqual", [name + "_raw", "hi"], name + "_g1", [N], BOOL)
    n("And", [name + "_g0", name + "_g1"], name + "_ok", [N], BOOL)
    n("Where", [name + "_ok", name + "_raw", "padlane"], name + "_idf", [N], F16)
    n("Cast", [name + "_idf"], name + "_id", [N], I64, to=I64)
    return name + "_id"

it = refl_idx("top", "it"); ib = refl_idx("bot", "ib")
il = refl_idx("left", "il"); ir2 = refl_idx("right", "ir2")

# reflect each region into interior (pad a zero lane, gather guarded indices)
n("Cast", ["Ftop"], "Ftopf", [N, N], F16, to=F16)
n("Pad", ["Ftopf", "padr"], "Ftopp", [N + 1, N], F16)
n("Gather", ["Ftopp", it], "RefTop", [N, N], F16, axis=0)
n("Cast", ["Fbot"], "Fbotf", [N, N], F16, to=F16)
n("Pad", ["Fbotf", "padr"], "Fbotp", [N + 1, N], F16)
n("Gather", ["Fbotp", ib], "RefBot", [N, N], F16, axis=0)
n("Cast", ["Fleft"], "Fleftf", [N, N], F16, to=F16)
n("Pad", ["Fleftf", "padc"], "Fleftp", [N, N + 1], F16)
n("Gather", ["Fleftp", il], "RefLeft", [N, N], F16, axis=1)
n("Cast", ["Fright"], "Frightf", [N, N], F16, to=F16)
n("Pad", ["Frightf", "padc"], "Frightp", [N, N + 1], F16)
n("Gather", ["Frightp", ir2], "RefRight", [N, N], F16, axis=1)

n("Add", ["RefTop", "RefBot"], "s1", [N, N], F16)
n("Add", ["RefLeft", "RefRight"], "s2", [N, N], F16)
n("Add", ["s1", "s2"], "ssum", [N, N], F16)
n("Greater", ["ssum", "half"], "out5", [N, N], BOOL)

# compose: box->3, reflected-5->6, else bg 1
n("Where", ["out5", "c6", "c1"], "tmp", [N, N], F16)
n("Where", ["box", "c3", "tmp"], "outV", [N, N], F16)
n("Reshape", ["outV", "sh4"], "oV4", [1, 1, N, N], F16)
n("Pad", ["oV4", "pad30"], "oVp", [1, 1, 30, 30], F16)
n("Equal", ["oVp", "pal"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t154", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task154_reflectin.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task154.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
def oh(g):
    g = np.array(g); a = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(g.shape[0]):
        for c in range(g.shape[1]): a[0, g[r, c], r, c] = 1.0
    return a
ok = 0; bad = []
for i, e in enumerate(ex):
    out = sess.run(None, {"input": oh(e["input"])})[0][0] > 0.0
    exp = np.array(e["output"]); eh = np.zeros((10, 30, 30), bool)
    for r in range(exp.shape[0]):
        for c in range(exp.shape[1]): eh[exp[r, c], r, c] = True
    if np.array_equal(out, eh): ok += 1
    elif len(bad) < 5: bad.append(i)
print(f"ORT exact: {ok}/{len(ex)}  fails {bad}")
res = scorer.evaluate(m, d, run_examples=True)
print(f"cost={res['cost']} points={res['points']:.3f} ready={res['ready']}")
