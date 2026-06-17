"""Generic output-frame u8-demote (the portable Pad-to-30 lever).
For a net whose tail is  Equal(Pad(value_plane f16, cval), palette) -> output  at opset>=11:
the value plane holds integer color/key values in {0..255}; the Pad-to-30 frame is f16 (1800B
for a 30x30 frame). Demote ONLY the output frame (value path can stay f16-locked):
  Cast(value_plane f16 -> u8); Pad u8 (frame 1800B -> 900B); Equal(u8 frame, u8 palette).
Byte-identical (value plane is integer, u8 holds it exactly; cval re-cast u8). The gate is the
byte-exact safety net. Usage: python3 generic_u8frame.py <N>
"""
import onnx, numpy as np, sys, os, json
from onnx import TensorProto as TP, numpy_helper as nh, helper

N = int(sys.argv[1])
SRC = f"work/best/task{N:03d}.onnx"
OUT = f"/tmp/ng/task{N:03d}_u8frame.onnx"
os.makedirs("/tmp/ng", exist_ok=True)
m = onnx.load(SRC); g = m.graph
assert m.opset_import[0].version >= 11, "needs opset>=11 (Pad input-form); bump separately"
vi = {v.name: v for v in g.value_info}
inits = {t.name: t for t in g.initializer}
prod = {o: nd for nd in g.node for o in nd.output}
cons = {}
for nd in g.node:
    for i in nd.input:
        cons.setdefault(i, []).append(nd)

# find the output-frame Pad: f16 input, output -> Equal -> output
pad = None
for nd in g.node:
    if nd.op_type != "Pad":
        continue
    di = nd.input[0]
    if di in vi and vi[di].type.tensor_type.elem_type == TP.FLOAT16:
        tail = cons.get(nd.output[0], [])
        if any(c.op_type == "Equal" for c in tail):
            pad = nd; break
assert pad is not None, "no f16 Pad->Equal output frame found"
vp = pad.input[0]; po = pad.output[0]
eq = next(c for c in cons[po] if c.op_type == "Equal")
print(f"T{N}: value_plane={vp} pad_out={po} equal={eq.name or eq.output[0]} eq.inputs={list(eq.input)}")

# palette = the Equal input that is an initializer (the other is po)
pal_name = next(x for x in eq.input if x in inits)
pal = nh.to_array(inits[pal_name])
assert pal.min() >= 0 and np.all(pal == np.round(pal)) and pal.max() < 256, f"palette not u8-safe {pal.min()}..{pal.max()}"
g.initializer.append(nh.from_array(pal.astype(np.uint8).reshape(pal.shape), pal_name + "_u8"))

# Cast(vp f16 -> u8) right after vp's producer
pidx = next(i for i, nd in enumerate(g.node) if nd.output and nd.output[0] == vp)
g.node.insert(pidx + 1, helper.make_node("Cast", [vp], [vp + "_u8"], to=TP.UINT8))
sh = [d.dim_value for d in vi[vp].type.tensor_type.shape.dim]
g.value_info.append(helper.make_tensor_value_info(vp + "_u8", TP.UINT8, sh))

# repoint Pad data vp->vp_u8 ; constant_value (input[2]) f16 init -> u8 copy ; retype pad_out -> u8
newin = [vp + "_u8" if x == vp else x for x in pad.input]
if len(pad.input) >= 3 and pad.input[2] and pad.input[2] in inits:
    cvn = pad.input[2]; cv = nh.to_array(inits[cvn])
    assert cv.min() >= 0 and np.all(cv == np.round(cv)) and cv.max() < 256, "pad cval not u8-safe"
    g.initializer.append(nh.from_array(cv.astype(np.uint8).reshape(cv.shape), cvn + "_u8"))
    newin[2] = cvn + "_u8"
pad.input[:] = newin
vi[po].type.tensor_type.elem_type = TP.UINT8

# Equal: swap palette -> u8 copy ; delete old f16 palette if now unused
eq.input[:] = [pal_name + "_u8" if x == pal_name else x for x in eq.input]
if not any(pal_name in nd.input for nd in g.node):
    g.initializer.remove(inits[pal_name])

onnx.save(m, OUT); print("saved", OUT)

# --- verify over ALL examples ---
task = json.load(open(f"neurogolf-2026/task{N:03d}.json"))
import onnxruntime as ort
try:
    sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
except Exception as e:
    print("SESSION FAIL:", e); sys.exit(1)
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
            print(f"RUN FAIL @{split}#{tot}:", e); sys.exit(1)
        exp = np.array(ex["output"], np.int64); H, W = exp.shape
        eo = np.zeros((1, 10, 30, 30), bool)
        for c in range(10): eo[0, c, :H, :W] = (exp == c)
        if np.array_equal(out > 0.0, eo): ok += 1
        elif firstbad is None: firstbad = f"{split}#{tot}"
print(f"exact {ok}/{tot} firstbad={firstbad}")
sys.path.insert(0, "lab"); import scorer
r = scorer.evaluate(onnx.load(OUT), task, run_examples=True)
print("cost", r.get("cost"), "pts", r.get("points"), "ready", r.get("ready"), "err", r.get("error"))
