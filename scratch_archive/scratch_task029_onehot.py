"""task029 OneHot-fold (same lever as t091): the selection matrices SR/SC for the terminal
Einsum('nkrw,nar,nbw->nkab', input, SR, SC) are built as
  SRt[1,30] --Reshape--> SRt3[1,30,1] --Equal(iotar[1,1,30])--> SR_b[1,30,30] bool --Cast--> SR f32.
The f32 SR/SC are Einsum-locked (f32 input), but the bool mask + reshape + iota are scaffolding for
"put a 1 at column SRt[a] of row a" == OneHot. Replace with
  SRt_i = Cast(SRt,int32); SR = OneHot(SRt_i, depth=30, values=f32[0,1], axis=-1)  -> f32[1,30,30].
Drops SR_b/SC_b (1800B) + SRt3/SCt3 reshapes + dead iotar/sh1301 inits; adds SRt_i/SCt_i int32 + tiny
consts. BYTE-IDENTICAL (SRt integer-valued f16, exact int32 cast; out-of-range sentinel +99 -> OneHot
zeros that row == Equal all-false). ORT OneHot(11) needs indices+depth same int dtype; int32 smallest.
"""
import onnx, numpy as np, sys, os
from onnx import helper, TensorProto as TP, numpy_helper as nh

SRC = "work/best/task029.onnx"
OUT = "/tmp/ng/task029_onehot.onnx"
os.makedirs("/tmp/ng", exist_ok=True)

m = onnx.load(SRC)
g = m.graph

REMOVE = {"SRt3", "SR_b", "SR", "SCt3", "SC_b", "SC"}
kept = [nd for nd in g.node if nd.output[0] not in REMOVE]
new_nodes = [
    helper.make_node("Cast", ["SRt"], ["SRt_i"], to=TP.INT32),
    helper.make_node("OneHot", ["SRt_i", "oh_depth", "oh_vals"], ["SR"], axis=-1),
    helper.make_node("Cast", ["SCt"], ["SCt_i"], to=TP.INT32),
    helper.make_node("OneHot", ["SCt_i", "oh_depth", "oh_vals"], ["SC"], axis=-1),
]
out_idx = next(i for i, nd in enumerate(kept) if nd.output[0] == "output")
kept[out_idx:out_idx] = new_nodes
del g.node[:]
g.node.extend(kept)

# add the two new consts BEFORE pruning so they survive the dead-init sweep
g.initializer.append(nh.from_array(np.array(30, dtype=np.int32), name="oh_depth"))
g.initializer.append(nh.from_array(np.array([0.0, 1.0], dtype=np.float32), name="oh_vals"))

# dynamic dead-init prune: drop any initializer no surviving node references
used = {i for nd in g.node for i in nd.input}
keep_init = [t for t in g.initializer if t.name in used]
dropped = sorted(t.name for t in g.initializer if t.name not in used)
del g.initializer[:]
g.initializer.extend(keep_init)
print("dropped dead inits:", dropped)

# value_info: drop removed intermediates, add the int index vectors (SR/SC vi kept)
DROP_VI = {"SRt3", "SR_b", "SCt3", "SC_b"}
keep_vi = [v for v in g.value_info if v.name not in DROP_VI]
del g.value_info[:]
g.value_info.extend(keep_vi)
g.value_info.extend([
    helper.make_tensor_value_info("SRt_i", TP.INT32, [1, 30]),
    helper.make_tensor_value_info("SCt_i", TP.INT32, [1, 30]),
])

onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node), "inits", len(g.initializer))

# ---- verify ----
import json
task = json.load(open("neurogolf-2026/task029.json"))
import onnxruntime as ort
sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])

def onehot(grid):
    a = np.array(grid, dtype=np.int64); H, W = a.shape
    t = np.zeros((1, 10, 30, 30), np.float32)
    for c in range(10):
        t[0, c, :H, :W] = (a == c)
    return t

ok = tot = 0
for split in ("train", "test", "arc-gen"):
    for ex in task.get(split, []):
        tot += 1
        out = sess.run(None, {"input": onehot(ex["input"])})[0]
        exp = np.array(ex["output"], dtype=np.int64); H, W = exp.shape
        eo = np.zeros((1, 10, 30, 30), bool)
        for c in range(10):
            eo[0, c, :H, :W] = (exp == c)
        if np.array_equal(out > 0.0, eo):
            ok += 1
        elif ok == tot - 1:
            print(f"  MISMATCH {split} #{tot}")
print(f"numpy/ORT exact: {ok}/{tot}")

sys.path.insert(0, "lab")
import scorer
r = scorer.evaluate(onnx.load(OUT), task, run_examples=True)
print("cost", r.get("cost"), "points", r.get("points"), "ready", r.get("ready"), "err", r.get("error"))
