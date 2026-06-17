"""task31 u8-demote of the OUTPUT FRAME (the portable Pad-to-30 lever).
Value path is Einsum-locked: Vp1 (f32 Einsum, free-input reader) -> Vp1h f16 -> trow=Einsum
-> shifted=Einsum -> outp1=Mul(shifted,ingridf) -> padded=Pad -> Equal(padded, palp1[1..10]).
Einsum has no u8 kernel, so Vp1h/Srow/Scol (Einsum inputs) and trow/shifted (Einsum outputs)
are f16-LOCKED. The clean win = the output frame: outp1 in {0..10} (range-probed) ->
Cast u8 -> Pad u8 (padded 1800B -> 900B) -> Equal(padded u8, palp1 u8).
Net: padded -900B, + new outp1u8 144B = -756B (~+0.135). Byte-exact gate is the safety net."""
import onnx, numpy as np, sys, os, json
from onnx import TensorProto as TP, numpy_helper as nh, helper

SRC = "work/best/task031.onnx"
OUT = "/tmp/ng/task031_u8frame.onnx"
os.makedirs("/tmp/ng", exist_ok=True)
m = onnx.load(SRC); g = m.graph
nodes = {nd.output[0]: nd for nd in g.node}
vi = {v.name: v for v in g.value_info}

# palette palp1 -> u8 copy
palp1 = nh.to_array([t for t in g.initializer if t.name == "palp1"][0])
print("palp1:", palp1.flatten().tolist())
assert palp1.min() >= 0 and np.all(palp1 == np.round(palp1)) and palp1.max() < 256
g.initializer.append(nh.from_array(palp1.astype(np.uint8).reshape(palp1.shape), "palp1_u8"))

# insert Cast(outp1 f16 -> u8) after outp1's producer (the Mul)
prod_idx = next(i for i, nd in enumerate(g.node) if nd.output and nd.output[0] == "outp1")
g.node.insert(prod_idx + 1, helper.make_node("Cast", ["outp1"], ["outp1u8"], to=TP.UINT8))
g.value_info.append(helper.make_tensor_value_info("outp1u8", TP.UINT8, [1, 1, 12, 12]))

# repoint Pad -> read u8 plane; retype padded -> u8
pad = nodes["padded"]; assert pad.op_type == "Pad", pad.op_type
pad.input[:] = ["outp1u8" if x == "outp1" else x for x in pad.input]
vi["padded"].type.tensor_type.elem_type = TP.UINT8

# final Equal(padded, palp1) -> output : swap palp1 -> palp1_u8, delete palp1
eq = next(nd for nd in g.node if nd.op_type == "Equal" and "padded" in nd.input)
eq.input[:] = ["palp1_u8" if x == "palp1" else x for x in eq.input]
for t in [t for t in g.initializer if t.name == "palp1"]:
    g.initializer.remove(t)

onnx.save(m, OUT); print("saved", OUT)

# --- verify over ALL examples ---
task = json.load(open("neurogolf-2026/task031.json"))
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
