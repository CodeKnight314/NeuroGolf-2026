"""task159 u8-demote of the OUTPUT FRAME (the portable Pad-to-30 lever).
Value path is coordinate-arithmetic-locked (Einsum/ReduceSum group). The clean win is the
output frame: t90 = Add(t89,t88) holds an integer key plane in {0..209} (range-probed,
integer) on a [1,1,14,14] grid; Pad(t90, cval=100) -> t90_p [1,1,30,30] -> Equal(t90_p,
palette[0..9]) -> output. t90 in {0..209} < 256 -> u8-EXACT. Demote:
  Cast(t90 f16 -> u8) -> t90u8 [+196B]; Pad u8 (t90_p 1800B -> 900B); Equal(u8, palette u8).
Padded cells get cval=100 (u8-exact) which matches no channel 0..9 -> background, unchanged.
Net: t90_p -900B + t90u8 +196B = -704B (~+0.076). opset 14, NO bump. Byte-exact gate is safety."""
import onnx, numpy as np, sys, os, json
from onnx import TensorProto as TP, numpy_helper as nh, helper

SRC = "work/best/task159.onnx"
OUT = "/tmp/ng/task159_u8frame.onnx"
os.makedirs("/tmp/ng", exist_ok=True)
m = onnx.load(SRC); g = m.graph
vi = {v.name: v for v in g.value_info}

# palette i22 ([0..9]) -> u8 copy
i22 = nh.to_array([t for t in g.initializer if t.name == "i22"][0])
print("i22 palette:", i22.flatten().tolist())
assert i22.min() >= 0 and np.all(i22 == np.round(i22)) and i22.max() < 256
g.initializer.append(nh.from_array(i22.astype(np.uint8).reshape(i22.shape), "i22_u8"))

# pad constant i_cval100 (=100) -> u8 copy
cv = nh.to_array([t for t in g.initializer if t.name == "i_cval100"][0])
print("pad cval:", cv.flatten().tolist())
assert cv.min() >= 0 and np.all(cv == np.round(cv)) and cv.max() < 256
g.initializer.append(nh.from_array(cv.astype(np.uint8).reshape(cv.shape), "i_cval100_u8"))

# insert Cast(t90 f16 -> u8) right after t90's producer (the Add)
prod_idx = next(i for i, nd in enumerate(g.node) if nd.output and nd.output[0] == "t90")
g.node.insert(prod_idx + 1, helper.make_node("Cast", ["t90"], ["t90u8"], to=TP.UINT8))
g.value_info.append(helper.make_tensor_value_info("t90u8", TP.UINT8, [1, 1, 14, 14]))

# repoint Pad: data t90 -> t90u8, constant_value i_cval100 -> i_cval100_u8; retype t90_p -> u8
pad = next(nd for nd in g.node if nd.op_type == "Pad")
pad.input[:] = [{"t90": "t90u8", "i_cval100": "i_cval100_u8"}.get(x, x) for x in pad.input]
vi["t90_p"].type.tensor_type.elem_type = TP.UINT8

# final Equal(t90_p, i22) -> output : swap i22 -> i22_u8, delete f16 i22
eq = next(nd for nd in g.node if nd.op_type == "Equal" and "t90_p" in nd.input)
eq.input[:] = ["i22_u8" if x == "i22" else x for x in eq.input]
for t in [t for t in g.initializer if t.name == "i22"]:
    g.initializer.remove(t)

onnx.save(m, OUT); print("saved", OUT)

# --- verify over ALL examples ---
task = json.load(open("neurogolf-2026/task159.json"))
import onnxruntime as ort
try:
    sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
except Exception as e:
    print("SESSION FAIL:", e); sys.exit(0)
def onehot(grid):
    a = np.array(grid, np.int64); H, W = a.shape
    t = np.zeros((1, 10, 30, 30), np.float32)
    for c in range(10): t[0, c, :H, :W] = (a == c)
    return t
ok = tot = 0; firstbad = None
for split in ("train", "test", "arc-gen"):
    for ex in task.get(split, []):
        tot += 1
        try:
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
        except Exception as e:
            print(f"RUN FAIL @{split}#{tot}:", e); sys.exit(0)
        exp = np.array(ex["output"], np.int64); H, W = exp.shape
        eo = np.zeros((1, 10, 30, 30), bool)
        for c in range(10): eo[0, c, :H, :W] = (exp == c)
        if np.array_equal(out > 0.0, eo): ok += 1
        elif firstbad is None: firstbad = f"{split}#{tot}"
print(f"exact {ok}/{tot} firstbad={firstbad}")
sys.path.insert(0, "lab"); import scorer
r = scorer.evaluate(onnx.load(OUT), task, run_examples=True)
print("cost", r.get("cost"), "pts", r.get("points"), "ready", r.get("ready"), "err", r.get("error"))
