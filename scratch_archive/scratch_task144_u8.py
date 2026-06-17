"""task144 FULL u8 demote (tiny 8-node net, cost 430 -> the frame dominates).
Chain: top_bg/bot_bg = Slice(input)[f32 0/1]; Cast->f16; ch3 = Mul(top_bg,bot_bg) [0/1];
ch0 = Sub(one, ch3) [0/1, no underflow since ch3 in {0,1}]; inner_out = Concat(ch0,zero,zero,ch3);
output = Pad(inner_out). Pure 0/1 set-algebra -> fully u8-demotable. opset 12 -> 14 (Mul/Sub need
u8 @14; Slice & Pad are already input-form, no ReduceSum -> clean bump). Byte-exact gate is safety."""
import onnx, numpy as np, sys, os, json
from onnx import TensorProto as TP, numpy_helper as nh, helper

SRC = "work/best/task144.onnx"; OUT = "/tmp/ng/task144_u8.onnx"
os.makedirs("/tmp/ng", exist_ok=True)
m = onnx.load(SRC); g = m.graph

# opset 12 -> 14 (u8 arithmetic)
del m.opset_import[:]; m.opset_import.append(helper.make_opsetid("", 14))

# flip f16 inits -> u8 (one_h16_const, zero_channel_h16); both are 0/1 plane consts
for ini in list(g.initializer):
    if ini.data_type == TP.FLOAT16:
        a = nh.to_array(ini)
        assert a.min() >= 0 and np.all(a == np.round(a)) and a.max() < 256, f"{ini.name} not u8-safe"
        g.initializer.remove(ini)
        g.initializer.append(nh.from_array(a.astype(np.uint8).reshape(a.shape), ini.name))

# flip Cast(to=FLOAT16) -> Cast(to=UINT8); retype every f16 value_info -> u8
for nd in g.node:
    if nd.op_type == "Cast":
        for a in nd.attribute:
            if a.name == "to" and a.i == TP.FLOAT16:
                a.i = TP.UINT8
for v in g.value_info:
    if v.type.tensor_type.elem_type == TP.FLOAT16:
        v.type.tensor_type.elem_type = TP.UINT8
for o in g.output:
    if o.name == "output":
        o.type.tensor_type.elem_type = TP.UINT8

onnx.save(m, OUT); print("saved", OUT)

# --- verify over ALL examples ---
task = json.load(open("neurogolf-2026/task144.json"))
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
