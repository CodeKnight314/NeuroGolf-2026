"""task379 u8-demote of the 4 bool->f16 mask planes that feed ONLY ReduceSum count:
Mf,is9f,Mwf,is9wf [22,22] 968B f16 -> u8 484B (~1936B). Their ReduceSum outputs
wr,rc9,ww,cnt9 [22,1] become u8 (integer counts <=22). Consumers: Equal(count,count)
-> bool (fine) and Greater(count, half). half is a const threshold; for INTEGER counts
Greater(count, half) == Greater(count, floor(half)) whether half is int or half-integer,
so mint half_u8 = floor(half) and repoint the two Greaters. dot/bcf stay f16 (u8 Einsum/Conv
have no ORT kernel). Byte-exact gate is the safety net."""
import onnx, numpy as np, sys, os, json
from onnx import TensorProto as TP, numpy_helper as nh

SRC = "work/best/task379.onnx"
OUT = "/tmp/ng/task379_u8masks.onnx"
os.makedirs("/tmp/ng", exist_ok=True)
m = onnx.load(SRC); g = m.graph
nodes = {nd.output[0]: nd for nd in g.node}
vi = {v.name: v for v in g.value_info}

def set_cast(out_name, to):
    nd = nodes[out_name]; assert nd.op_type == "Cast", (out_name, nd.op_type)
    for a in nd.attribute:
        if a.name == "to": a.i = to
def set_vi(name, et): vi[name].type.tensor_type.elem_type = et

# 1) demote the 4 mask casts and their ReduceSum count outputs
for nm in ("Mf", "is9f", "Mwf", "is9wf"):
    set_cast(nm, TP.UINT8); set_vi(nm, TP.UINT8)
for nm in ("wr", "rc9", "ww", "cnt9"):
    set_vi(nm, TP.UINT8)

# 2) mint half_u8 = floor(half) and repoint the two Greaters
half_val = float(nh.to_array([t for t in g.initializer if t.name == "half"][0]).flatten()[0])
half_u8 = int(np.floor(half_val))
print(f"half={half_val} -> half_u8={half_u8}")
g.initializer.append(nh.from_array(np.array(half_u8, np.uint8), "half_u8"))
for out in ("wpos", "wwp"):
    nd = nodes[out]; assert nd.op_type == "Greater"
    nd.input[:] = ["half_u8" if x == "half" else x for x in nd.input]

onnx.save(m, OUT); print("saved", OUT)

# --- verify ---
task = json.load(open("neurogolf-2026/task379.json"))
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
