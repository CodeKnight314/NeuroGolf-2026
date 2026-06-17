"""task107 ray-paint fold: replace the Equal-expand ray masks with two ScatterElements.

OLD tail (4x [30,30] planes = 3600B):
  mc1 = Where(t86, t61, sent99)   [30,1] f16   (ray1 target col, 99 if not visible)
  mc2 = Where(t112, t62, sent99)  [30,1] f16
  e1  = Equal(i7[1,30], mc1)      [30,30] bool (expand col-target into 2D mask)
  e2  = Equal(i7[1,30], mc2)      [30,30] bool
  t115= Or(e1, e2)                [30,30] bool
  t116= Where(t115, 2u8, t46)     [30,30] u8
  output = Equal(t116, palette)

NEW tail (1 new [30,30] plane; reuses the ALREADY-clamped int32 paint cols t64/t90):
  g1 = GatherElements(t46, t64, axis=1) [30,1] u8   (existing value at ray1 col)
  u1 = Where(t86, 2u8, g1)              [30,1] u8   (2 if visible else existing -> no-op)
  s1 = ScatterElements(t46, t64, u1, axis=1) [30,30] u8
  g2 = GatherElements(s1, t90, axis=1)  [30,1] u8
  u2 = Where(t112, 2u8, g2)             [30,1] u8
  t116 = ScatterElements(s1, t90, u2, axis=1) [30,30] u8
  output = Equal(t116, palette)         (unchanged)

BYTE-IDENTICAL: t64=clamp(t61), and t86 (visibility) already includes the in-grid bounds
checks (t80/t81/t82) so when visible t61 in [0,5k)subset[0,29] => clamp is identity =>
same paint column as OLD. When NOT visible, u=existing value => scatter is a no-op =>
t46 preserved (OLD: Equal(c,99) all-False => no paint). Both rays painting the same cell
collapses to 2 in both. -e1,e2,t115 (2700) + s1 (900); -i7,sent99 inits (31 params).
"""
import onnx, numpy as np, sys
from onnx import helper, TensorProto as TP

SRC = "work/best/task107.onnx"
OUT = "/tmp/ng/task107_scatter.onnx"
import os; os.makedirs("/tmp/ng", exist_ok=True)

m = onnx.load(SRC)
g = m.graph

REMOVE_NODES = {"mc1", "mc2", "e1", "e2", "t115", "t116"}  # by their (single) output name
kept = [nd for nd in g.node if nd.output[0] not in REMOVE_NODES]

# new tail nodes (final scatter reuses the name "t116" so the output Equal node is untouched)
new_nodes = [
    helper.make_node("GatherElements", ["t46", "t64"], ["g1"], axis=1),
    helper.make_node("Where", ["t86", "i12u", "g1"], ["u1"]),
    helper.make_node("ScatterElements", ["t46", "t64", "u1"], ["s1"], axis=1),
    helper.make_node("GatherElements", ["s1", "t90"], ["g2"], axis=1),
    helper.make_node("Where", ["t112", "i12u", "g2"], ["u2"]),
    helper.make_node("ScatterElements", ["s1", "t90", "u2"], ["t116"], axis=1),
]
# insert the new tail just before the output Equal node so the graph stays topo-sorted
out_idx = next(i for i, nd in enumerate(kept) if nd.output[0] == "output")
kept[out_idx:out_idx] = new_nodes
del g.node[:]
g.node.extend(kept)

# value_info: drop removed, add new (t116 keeps its existing [30,30] u8 vi)
DROP_VI = {"mc1", "mc2", "e1", "e2", "t115"}
keep_vi = [v for v in g.value_info if v.name not in DROP_VI]
del g.value_info[:]
g.value_info.extend(keep_vi)
def vi(name, dims):
    return helper.make_tensor_value_info(name, TP.UINT8, dims)
g.value_info.extend([
    vi("g1", [30, 1]), vi("u1", [30, 1]), vi("s1", [30, 30]),
    vi("g2", [30, 1]), vi("u2", [30, 1]),
])

# drop now-dead initializers i7 (used only by e1/e2) and sent99 (only by mc1/mc2)
DEAD_INITS = {"i7", "sent99"}
keep_init = [t for t in g.initializer if t.name not in DEAD_INITS]
del g.initializer[:]
g.initializer.extend(keep_init)

onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node), "inits", len(g.initializer))

# ---- verify ----
import json
task = json.load(open("neurogolf-2026/task107.json"))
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
        got = out > 0.0
        if np.array_equal(got, eo):
            ok += 1
        elif ok == tot - 1:
            print(f"  MISMATCH {split} #{tot}")
print(f"numpy/ORT exact: {ok}/{tot}")

sys.path.insert(0, "lab")
import scorer
r = scorer.evaluate(onnx.load(OUT), task, run_examples=True)
print("cost", r.get("cost"), "points", r.get("points"), "ready", r.get("ready"), "err", r.get("error"))
