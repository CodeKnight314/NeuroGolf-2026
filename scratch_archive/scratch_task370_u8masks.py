"""Incremental: load the CURRENT best (already value-cascade u8-demoted, 25586) and demote the
two 0/1 mask casts t41,t43 (800B each as f16 20x20) -> u8, retyping the whole downstream
0/1-valued chain (ReduceMax/Reshape/Gather; ArgMax breaks it -> int64). Adds ~800B saving
(~+0.03) IF ORT has u8 ArgMax/Gather/ReduceMax kernels. Byte-exact gate is the safety net."""
import onnx, numpy as np, sys, os, json
from onnx import TensorProto as TP

SRC = "work/best/task370.onnx"          # current best = value-only u8 net
OUT = "/tmp/ng/task370_u8_masks.onnx"
os.makedirs("/tmp/ng", exist_ok=True)

m = onnx.load(SRC)
g = m.graph
nodes = {nd.output[0]: nd for nd in g.node}
vi = {v.name: v for v in g.value_info}

def set_cast(out_name, to):
    nd = nodes[out_name]; assert nd.op_type == "Cast"
    for a in nd.attribute:
        if a.name == "to": a.i = to
def set_vi(name, et):
    vi[name].type.tensor_type.elem_type = et

set_cast("t41", TP.UINT8); set_vi("t41", TP.UINT8)
set_cast("t43", TP.UINT8); set_vi("t43", TP.UINT8)
for nm in ("t44", "t45", "t47", "t48", "t52", "t53", "t55", "t56", "t60", "t64"):
    set_vi(nm, TP.UINT8)
onnx.save(m, OUT)
print("saved", OUT)

# --- verify ---
task = json.load(open("neurogolf-2026/task370.json"))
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
