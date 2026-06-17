"""T280 u8 output-frame demote (function-preserving, hidden-safe).

T280 is a connected-component / bounding-box geometric net (63499). Its bulk is ~30 [1,1,20,20]
f16 LABEL planes (values to 379 > 255 -> fp16 is their floor) and coordinate planes locked f16 by
sentinel-masked ReduceMin/Max producers. The only self-contained u8-safe cluster is the OUTPUT
FRAME: three Cast(bool->f16) planes ch0_out/ch2_out/ch3_out (probed [0,1]), the all-zero init
zero_ch, the Concat out20[1,4,20,20], the Pad constant ZERO. bool->u8 is guaranteed 0/1-lossless;
opset is already 17 (Pad input-form), so NO bump. Save 3*400 + 1600 = 2800B -> ~60699, +0.045.
"""
import onnx, numpy as np, os, sys, json
from onnx import TensorProto as TP, numpy_helper as nh

SRC = "work/best/task280.onnx"; OUT = "/tmp/ng/task280_u8frame.onnx"
os.makedirs("/tmp/ng", exist_ok=True)
m = onnx.load(SRC); g = m.graph
vi = {v.name: v for v in g.value_info}
inits = {t.name: t for t in g.initializer}

# 1) retarget the three frame Casts FLOAT16 -> UINT8
for nm in ("ch0_out", "ch2_out", "ch3_out"):
    cast = next(nd for nd in g.node if nd.output and nd.output[0] == nm)
    assert cast.op_type == "Cast"
    for a in cast.attribute:
        if a.name == "to": a.i = TP.UINT8
    vi[nm].type.tensor_type.elem_type = TP.UINT8

def reidx(name):
    return next(i for i, t in enumerate(g.initializer) if t.name == name)

# 2) recolor the all-zero init zero_ch f16 -> u8 (Concat needs uniform dtype)
z = nh.to_array(inits["zero_ch"]); assert z.max() == 0 and z.min() == 0
g.initializer[reidx("zero_ch")].CopyFrom(nh.from_array(z.astype(np.uint8), "zero_ch"))

# 3) out20 Concat output -> u8
vi["out20"].type.tensor_type.elem_type = TP.UINT8

# 4) Pad constant_value: ZERO is SHARED (15 Where branches + Greater), so DON'T recolor it.
#    Give the Pad its own u8 zero const (+1 param) and rewire the Pad's 3rd input.
g.initializer.append(nh.from_array(np.array(0, np.uint8), "ZERO_u8"))
pad = next(nd for nd in g.node if nd.op_type == "Pad" and "output" in nd.output)
pad.input[2] = "ZERO_u8"

# 5) graph output dtype -> u8
for o in g.output:
    if o.name == "output":
        o.type.tensor_type.elem_type = TP.UINT8

onnx.save(m, OUT); print("saved", OUT)

# --- verify over ALL examples ---
N = 280
task = json.load(open(f"neurogolf-2026/task{N:03d}.json"))
import onnxruntime as ort
sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
def onehot(grid):
    a = np.array(grid, np.int64); H, W = a.shape
    t = np.zeros((1, 10, 30, 30), np.float32)
    for c in range(10): t[0, c, :H, :W] = (a == c)
    return t
ok = tot = 0; firstbad = None
for split in ("train", "test", "arc-gen"):
    for ex in task.get(split, []):
        tot += 1
        out = sess.run(None, {"input": onehot(ex["input"])})[0]
        exp = np.array(ex["output"], np.int64); H, W = exp.shape
        eo = np.zeros((1, 10, 30, 30), bool)
        for c in range(10): eo[0, c, :H, :W] = (exp == c)
        if np.array_equal(out > 0.0, eo): ok += 1
        elif firstbad is None: firstbad = f"{split}#{tot}"
print(f"exact {ok}/{tot} firstbad={firstbad}")
sys.path.insert(0, "lab"); import scorer
r = scorer.evaluate(onnx.load(OUT), task, run_examples=True)
print("cost", r.get("cost"), "pts", r.get("points"), "ready", r.get("ready"), "err", r.get("error"))
