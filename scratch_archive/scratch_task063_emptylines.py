"""task063: variable size (3 sizes: 10/12/14, square), palette {0,2,8} in / {0,2,3,8} out.
Fill empty interior ROWS and COLUMNS with color 3: a cell (0) becomes 3 iff its row OR its column
has <=2 nonzero cells (i.e. only the border frame). Rule VERIFIED 266/266 (S-independent form).

CHEAP build on a 14x14 crop (max grid dim = 14):
- ONE crop einsum with pal=[1..10] -> Vp1 = (color+1) in-grid, 0 off-grid  (kills the need for an IG
  plane: the value+1 re-onehot makes off-grid 0 match no channel).
- isZeroIn = Equal(Vp1,1) (in-grid bg).  NZ = Greater(Vp1,1.5) (in-grid nonzero).
- rowFill = rowNZ<=2 ; colFill = colNZ<=2 ; fill = (rowFill|colFill) & isZeroIn.
- outval_p1 = Vp1 + 3*fill  (bg->1->ch0; filled bg->4->ch3; color c->c+1->ch c). off-grid 0 -> no channel.
- Pad(0) to 30x30, Equal(arange(1,11)) -> free output."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64, U8 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64, TP.UINT8
G = 14
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64, U8: np.uint8}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs
Q = [1, 1, G, G]; RW = [1, 1, G, 1]; CW = [1, 1, 1, G]

# ---- crop value+1 plane ----
ini(np.eye(G, 30, dtype=np.float32), F32, "E14")
ini(np.arange(1, 11).astype(np.float32), F32, "pal2")   # color+1 weights
ini(np.array([1.0]), F32, "onex")
n("Einsum", ["E14", "input", "E14", "pal2", "onex"], "Vp1f32", Q, F32, equation="ih,bchw,jw,c,x->bxij")
n("Cast", ["Vp1f32"], "Vp1", Q, F16, to=F16)

# ---- masks ----
for nm, v in [("one", 1.0), ("f1p5", 1.5), ("f2p5", 2.5), ("c3", 3.0)]:
    ini(np.float16(v), F16, nm)
ini([3], I64, "rax3"); ini([2], I64, "rax2")
n("Equal", ["Vp1", "one"], "izb", Q, BOOL); n("Cast", ["izb"], "isZeroIn", Q, F16, to=F16)
n("Greater", ["Vp1", "f1p5"], "nzb", Q, BOOL); n("Cast", ["nzb"], "NZf", Q, F16, to=F16)
n("ReduceSum", ["NZf", "rax3"], "rowNZ", RW, F16, keepdims=1)
n("ReduceSum", ["NZf", "rax2"], "colNZ", CW, F16, keepdims=1)
n("Less", ["rowNZ", "f2p5"], "rowFill", RW, BOOL); n("Less", ["colNZ", "f2p5"], "colFill", CW, BOOL)
n("Or", ["rowFill", "colFill"], "rocb", Q, BOOL); n("Cast", ["rocb"], "rocF", Q, F16, to=F16)
n("Mul", ["rocF", "isZeroIn"], "fill", Q, F16)

# ---- value+1 output ----
n("Mul", ["fill", "c3"], "v3", Q, F16); n("Add", ["Vp1", "v3"], "outp1", Q, F16)
n("Cast", ["outp1"], "outU", Q, U8, to=U8)
ini(np.uint8(0), U8, "p0")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.uint8), U8, "pal10")
ini([0, 0, 0, 0, 0, 0, 30 - G, 30 - G], I64, "padTo30")
n("Pad", ["outU", "padTo30", "p0"], "padded", [1, 1, 30, 30], U8, mode="constant")
n("Equal", ["padded", "pal10"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t63", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True)
path = "/tmp/ng/task063_emptylines.onnx"; onnx.save(m, path)

import onnxruntime as ort
task = json.load(open("neurogolf-2026/task063.json"))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
ok = 0; bad = []
for i, e in enumerate(exs):
    bm = scorer.convert_to_numpy(e)
    if bm is None: continue
    out = sess.run(["output"], {"input": bm["input"]})[0]
    if np.array_equal((out > 0.0).astype(np.float32), bm["output"]): ok += 1
    elif len(bad) < 5: bad.append(i)
print(f"ORT exact: {ok}/{len(exs)}  first-bad {bad}")
r = scorer.evaluate(m, task, run_examples=True)
print("cost", r.get("cost"), "params", r.get("params"), "memory", r.get("memory"),
      "points", round(r.get("points", 0), 3), "ready", r.get("ready"))
