"""task091 OneHot-fold: drop the bool SR_b/SC_b expand planes by building the f32 selection
matrices SR/SC directly with OneHot.

OLD: SRt[1,30] (per-row target input-row) --Reshape--> SRt3[1,30,1] --Equal(iotar[1,1,30])-->
     SR_b[1,30,30] bool (900B) --Cast f32--> SR[1,30,30] f32 (3600B). Same for SC.
     output = Einsum(input, SR, SC, "nkrw,nar,nbw->nkab")  (selection-matrix resample).

The f32 SR/SC are Einsum-locked to f32 (input is f32). But the bool intermediate is pure waste:
  SR[a,r] = 1.0 iff r == SRt[a] (for SRt[a] in [0,30); else all-0 since big=99 pushes invalid
  rows out of range) == OneHot(SRt[a], depth=30, values=[0,1]).
NEW: SRt_i = Cast(SRt, int64); SR = OneHot(SRt_i, depth=30, values=f32[0,1]) -> f32[1,30,30]
     directly. Drops SR_b/SC_b (1800B) + SRt3/SCt3 reshapes (120B) + iotar/sh1301 inits.
BYTE-IDENTICAL: SRt is integer-valued f16 (<=128, exact), Cast->int64 exact; OneHot of an
in-range idx == the Equal mask, out-of-range (>=99) -> all-0 == Equal all-false.
"""
import onnx, numpy as np, sys, os
from onnx import helper, TensorProto as TP, numpy_helper as nh

SRC = "work/best/task091.onnx"
OUT = "/tmp/ng/task091_onehot.onnx"
os.makedirs("/tmp/ng", exist_ok=True)

m = onnx.load(SRC)
g = m.graph

REMOVE = {"SRt3", "SR_b", "SR", "SCt3", "SC_b", "SC"}  # by single output name
kept = [nd for nd in g.node if nd.output[0] not in REMOVE]

# ORT's OneHot(11) kernel requires indices and depth to share the SAME int dtype; int32 is the
# smallest that has a kernel (uint8/float have none) -> int32 indices + int32 depth.
new_nodes = [
    helper.make_node("Cast", ["SRt"], ["SRt_i"], to=TP.INT32),
    helper.make_node("OneHot", ["SRt_i", "oh_depth", "oh_vals"], ["SR"], axis=-1),
    helper.make_node("Cast", ["SCt"], ["SCt_i"], to=TP.INT32),
    helper.make_node("OneHot", ["SCt_i", "oh_depth", "oh_vals"], ["SC"], axis=-1),
]
# insert just before the final Einsum (output) so the graph stays topo-sorted
out_idx = next(i for i, nd in enumerate(kept) if nd.output[0] == "output")
kept[out_idx:out_idx] = new_nodes
del g.node[:]
g.node.extend(kept)

# value_info: drop removed intermediates, add the two int index vectors (SR/SC vi kept)
DROP_VI = {"SRt3", "SR_b", "SCt3", "SC_b"}
keep_vi = [v for v in g.value_info if v.name not in DROP_VI]
del g.value_info[:]
g.value_info.extend(keep_vi)
g.value_info.extend([
    helper.make_tensor_value_info("SRt_i", TP.INT32, [1, 30]),
    helper.make_tensor_value_info("SCt_i", TP.INT32, [1, 30]),
])

# inits: drop dead iotar (only SR_b/SC_b) + sh1301 (only SRt3/SCt3); add OneHot depth+values
DEAD = {"iotar", "sh1301"}
keep_init = [t for t in g.initializer if t.name not in DEAD]
del g.initializer[:]
g.initializer.extend(keep_init)
g.initializer.append(nh.from_array(np.array(30, dtype=np.int32), name="oh_depth"))
g.initializer.append(nh.from_array(np.array([0.0, 1.0], dtype=np.float32), name="oh_vals"))

onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node), "inits", len(g.initializer))

# ---- verify ----
import json
task = json.load(open("neurogolf-2026/task091.json"))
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
