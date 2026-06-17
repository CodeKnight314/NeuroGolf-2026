"""task89 u8-demote of the OUTPUT FRAME (the portable Pad-to-30 lever).
The net is Conv-heavy (4 dynamic Convs) + a signed-weight Mul chain (t22=Sub(value,i6) goes
negative off-grid where the value plane is 0), so almost every f16 13x13 plane is f16-LOCKED:
Conv inputs (t26,t27,t33,t38,t39,t45) need float (no u8 Conv kernel) and Mul-by-signed-t23
needs float. The ONE clean win is the final value plane t51 in {0..10}:
  Cast(t51 f16 -> u8) -> Pad u8 (t52 1800B -> 900B) -> Equal(t52 u8, palette i3 u8) -> output.
Net: t52 -900B, + new t51u8 plane 169B = -731B (~+0.06). Byte-exact gate is the safety net
(a wrapped negative from an unexpected t51 value would fail verification, not ship)."""
import onnx, numpy as np, sys, os, json
from onnx import TensorProto as TP, numpy_helper as nh, helper

SRC = "work/best/task089.onnx"
OUT = "/tmp/ng/task089_u8frame.onnx"
os.makedirs("/tmp/ng", exist_ok=True)
m = onnx.load(SRC); g = m.graph
nodes = {nd.output[0]: nd for nd in g.node}
vi = {v.name: v for v in g.value_info}

# palette i3 -> u8 copy (must be non-neg small ints)
i3 = nh.to_array([t for t in g.initializer if t.name == "i3"][0])
print("i3 palette:", i3.flatten().tolist())
assert i3.min() >= 0 and np.all(i3 == np.round(i3)) and i3.max() < 256, ("i3 not u8-safe", i3.flatten())
g.initializer.append(nh.from_array(i3.astype(np.uint8), "i3u8"))

# insert Cast(t51 f16 -> u8) right after t51's producer (the final Add)
prod_idx = next(i for i, nd in enumerate(g.node) if nd.output and nd.output[0] == "t51")
g.node.insert(prod_idx + 1, helper.make_node("Cast", ["t51"], ["t51u8"], to=TP.UINT8))
g.value_info.append(helper.make_tensor_value_info("t51u8", TP.UINT8, [1, 1, 13, 13]))

# repoint Pad to read the u8 plane; retype its output t52 -> u8
pad = nodes["t52"]; assert pad.op_type == "Pad", pad.op_type
pad.input[:] = ["t51u8" if x == "t51" else x for x in pad.input]
vi["t52"].type.tensor_type.elem_type = TP.UINT8

# final Equal(t52, i3) -> output : swap i3 -> i3u8, delete i3
eq = next(nd for nd in g.node if nd.op_type == "Equal" and "t52" in nd.input)
eq.input[:] = ["i3u8" if x == "i3" else x for x in eq.input]
for t in [t for t in g.initializer if t.name == "i3"]:
    g.initializer.remove(t)

onnx.save(m, OUT); print("saved", OUT)

# --- verify over ALL examples ---
task = json.load(open("neurogolf-2026/task089.json"))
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
