"""task218 ReduceSumSquare fusion (9336 -> ~7656, +0.2, byte-identical).

The net computes per-row/col "edge energy" = sum of squared adjacent differences:
  v45 = Conv(v36h, k_row[2,1])   # vertical adjacent difference, [1,1,20,21]
  v46 = Mul(v45, v45)            # square,                        [1,1,20,21]  <- 840B
  v47 = ReduceSum(v46, axis=3)   # per-row energy,                [1,1,20,1]
  (symmetric: v55 -> v56 -> v57 along axis 2,                    v56 840B)
The square+sum is exactly ReduceSumSquare. Fuse -> drop v46 and v56 (1680B).
Byte-identical: v45 is an exact integer color-difference in [-9,9] (k_row = +/-1
diff kernel on f16 colors 0..9), v45^2 <= 81, row-sum <= 21*81 = 1701 < 2048 ->
f16-exact whether squared-then-summed (original) or via ReduceSumSquare (probed
byte-exact in gate-mode ORT). The input-reader-f32 plane v36 (1764) + v36h (882)
is the irreducible wall and is left untouched.
"""
import onnx, numpy as np, sys, json, os
from onnx import helper as H, numpy_helper as NH, TensorProto as TP

SRC = "work/best/task218.onnx"
OUT = "/tmp/ng/task218_rss.onnx"
m = onnx.load(SRC); g = m.graph

REMOVE = {"v46", "v56", "v47", "v57"}   # 2 Mul (square) + 2 ReduceSum
kept = [nd for nd in g.node if nd.output[0] not in REMOVE]
new = [
    H.make_node("ReduceSumSquare", ["v45"], ["v47"], axes=[3], keepdims=1, name="rss_row"),
    H.make_node("ReduceSumSquare", ["v55"], ["v57"], axes=[2], keepdims=1, name="rss_col"),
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

# value_info: drop removed-square planes (v47/v57 keep their existing vi, same shape/dtype)
keep_vi = [v for v in g.value_info if v.name not in {"v46", "v56"}]
del g.value_info[:]; g.value_info.extend(keep_vi)

# prune orphan initializers
used = {inp for nd in g.node for inp in nd.input}
keep_init = [i for i in g.initializer if i.name in used]
del g.initializer[:]; g.initializer.extend(keep_init)

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node), "inits", len(g.initializer))

# verify: ORT byte-exact over all examples + scorer
sys.path.insert(0, "lab"); import scorer as SC; import onnxruntime as ort
task = json.load(open("neurogolf-2026/task218.json"))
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
