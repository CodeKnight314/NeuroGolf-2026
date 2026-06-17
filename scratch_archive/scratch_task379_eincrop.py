"""task379 crop-front: collapse Conv(input,wconv)->[1,1,30,30]->Slice->[22,22] into ONE
4-operand Einsum that computes the 22x22 value+1 plane directly (lever N flavor-a, the
task154 pattern). Executes the "don't-materialize-full-plane" escape my own notes flagged
for 379 but never ran. BYTE-IDENTICAL: the net already slices to a STATIC 22x22, and the
value+1 sum is exact (input is one-hot, wconv=[1..10] -> sum_c (c+1)*input = color+1 exactly).

Drops V4 [1,1,30,30] f32 (3600B) + VN [1,1,22,22] f32 (1936) + VNf u8 (484) and the Slice/
Cast/Reshape; adds VN22 [22,22] f32 (1936) + crop init (660 params). Net ~ -3424 -> +0.10.
"""
import onnx, numpy as np, sys, json, os
from onnx import helper as H, numpy_helper as NH, TensorProto as TP

SRC = "work/best/task379.onnx"; OUT = "/tmp/ng/task379_eincrop.onnx"
m = onnx.load(SRC); g = m.graph
N = 22

REMOVE = {"V4", "VN", "VNf", "V"}   # Conv, Slice, Cast, Reshape (V is rebuilt as Cast(VN22))
kept = [nd for nd in g.node if nd.output[0] not in REMOVE]

crop = np.zeros((N, 30), np.float32)
for k in range(N): crop[k, k] = 1.0
g.initializer.append(NH.from_array(np.arange(1, 11).astype(np.float32), "wconv_vec"))
g.initializer.append(NH.from_array(crop, "crop2230"))
new = [
    H.make_node("Einsum", ["input", "wconv_vec", "crop2230", "crop2230"], ["VN22"],
                equation="bcij,c,ki,lj->kl", name="ein_valcrop"),
    H.make_node("Cast", ["VN22"], ["V"], to=int(TP.UINT8), name="cast_V"),
]
allnodes = kept + new

# topological sort
avail = {i.name for i in g.initializer} | {i.name for i in g.input}
ordered, remaining = [], allnodes[:]
while remaining:
    prog = False
    for nd in list(remaining):
        if all((inp == "" or inp in avail) for inp in nd.input):
            ordered.append(nd); [avail.add(o) for o in nd.output]; remaining.remove(nd); prog = True
    if not prog:
        sys.exit("TOPO STUCK: %s" % {i for nd in remaining for i in nd.input if i and i not in avail})
del g.node[:]; g.node.extend(ordered)

# value_info: drop V4/VN/VNf; add VN22; V keeps its existing vi ([22,22] u8)
keep_vi = [v for v in g.value_info if v.name not in {"V4", "VN", "VNf", "VN22"}]
del g.value_info[:]; g.value_info.extend(keep_vi)
g.value_info.append(H.make_tensor_value_info("VN22", TP.FLOAT, [N, N]))

# prune orphan initializers (wconv, slice/reshape params no longer used)
used = {inp for nd in g.node for inp in nd.input}
keep_init = [i for i in g.initializer if i.name in used]
del g.initializer[:]; g.initializer.extend(keep_init)

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node), "inits", len(g.initializer))

# verify
sys.path.insert(0, "lab"); import scorer as SC; import onnxruntime as ort
task = json.load(open("neurogolf-2026/task379.json"))
exs = task.get("train",[]) + task.get("test",[]) + task.get("arc-gen",[])
sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
def onehot(grid):
    a = np.array(grid, np.int64); H_,W_ = a.shape
    o = np.zeros((1,10,30,30), np.float32)
    for r in range(H_):
        for c in range(W_): o[0, a[r,c], r, c] = 1.0
    return o
ok = 0
for ex in exs:
    out = sess.run(None, {"input": onehot(ex["input"])})[0]
    if np.array_equal(out > 0.0, onehot(ex["output"]) > 0.5): ok += 1
print("ORT byte-exact: %d/%d" % (ok, len(exs)))
ev = SC.evaluate(onnx.load(OUT), task, run_examples=True)
print("cost", ev.get("cost"), "points", round(ev["points"],4) if ev.get("points") else None,
      "ready", ev.get("ready"), "err", ev.get("error"))
