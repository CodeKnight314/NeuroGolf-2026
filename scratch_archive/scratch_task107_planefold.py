"""task107 structural plane-count fold (12069 -> ~8500, +0.34, byte-identical).

Two byte-identical folds on the already-u8-golfed net:
  (A) RAY-FOLD (-2 [30,30] planes): the two ray diagonals are Equal(coliota,t61)
      then And with a [30,1] visibility mask (t86/t112). Pre-mask the per-row
      target column Where(vis, t61, 99) at [30,1], folding the And INTO the Equal:
      drops t87,t88,t113,t114 (4 planes) -> e1,e2 (2 planes). vis rows that are
      invisible get col=99 (not in coliota 0..29) => Equal all-false. Rays only
      fire in-bounds so this is exact.
  (B) OOG-FOLD (-2 [30,30] planes): the out-of-grid sentinel is Or([30,1],[1,30])
      ->[30,30] (t119) + Where (t120). Fold it into the upscale INDEX: pad the
      [5,5] u8 value source to [6,6] with sentinel 255, and route OOG coords
      (coord>=5k) to index 5 (the sentinel row/col). The shared index t44 covers
      BOTH Gather axes, so one Where(oog,5,t44) handles row- and col-OOG. Rays are
      structurally in-bounds (masks require row<5k AND diag-col<5k) so they never
      land on an OOG cell => exact. Drops t117,t118,t119,t120; output = Equal(t116).
"""
import onnx, numpy as np, subprocess, sys, json
from onnx import helper as H, numpy_helper as NH, TensorProto as TP

SRC = "work/best/task107.onnx"
OUT = "/tmp/ng/task107_planefold.onnx"
m = onnx.load(SRC)
g = m.graph

REMOVE = {"t45","t46","t87","t88","t113","t114","t115","t117","t118","t119","t120","output"}
kept = [nd for nd in g.node if nd.output[0] not in REMOVE]

# --- new initializers ---
def ini(arr, name):
    g.initializer.append(NH.from_array(np.asarray(arr), name))
ini(np.array([0,0,1,1], np.int64), "pads_oog")     # rank-2 pad: [b0,b1,e0,e1] -> [6,6]
ini(np.uint8(255), "cval255")                        # 0-d u8 sentinel
ini(np.array([5], np.int32), "five_i32")             # OOG index target (row/col 5)
ini(np.array([99], np.float16), "sent99")            # invisible-ray col (not in 0..29)

# --- new nodes (order resolved by topo sort below) ---
new = [
    H.make_node("Pad", ["t39","pads_oog","cval255"], ["t39p"], name="pad_val"),
    H.make_node("GreaterOrEqual", ["i6","t57"], ["oog2d"], name="oog_ge"),
    H.make_node("Reshape", ["oog2d","i19"], ["oog30"], name="oog_rs"),   # i19=[30]
    H.make_node("Where", ["oog30","five_i32","t44"], ["new_idx"], name="oog_idx"),
    H.make_node("Gather", ["t39p","new_idx"], ["t45"], axis=0, name="gat0"),
    H.make_node("Gather", ["t45","new_idx"], ["t46"], axis=1, name="gat1"),
    H.make_node("Where", ["t86","t61","sent99"], ["mc1"], name="raymc1"),
    H.make_node("Where", ["t112","t62","sent99"], ["mc2"], name="raymc2"),
    H.make_node("Equal", ["i7","mc1"], ["e1"], name="rayeq1"),
    H.make_node("Equal", ["i7","mc2"], ["e2"], name="rayeq2"),
    H.make_node("Or", ["e1","e2"], ["t115"], name="rayor"),
    # t116 = Where(t115, i12u, t46) is KEPT (recomputed from rebuilt t115/t46)
    H.make_node("Equal", ["t116","i5u"], ["output"], name="finaleq"),
]

allnodes = kept + new

# --- topological sort ---
avail = {i.name for i in g.initializer} | {i.name for i in g.input}
ordered, remaining = [], allnodes[:]
while remaining:
    prog = False
    for nd in list(remaining):
        if all((inp == "" or inp in avail) for inp in nd.input):
            ordered.append(nd)
            for o in nd.output: avail.add(o)
            remaining.remove(nd); prog = True
    if not prog:
        miss = {inp for nd in remaining for inp in nd.input if inp and inp not in avail}
        sys.exit("TOPO STUCK, missing: %s" % miss)
del g.node[:]; g.node.extend(ordered)

# --- value_info surgery ---
def vinfo(name, et, shape):
    return H.make_tensor_value_info(name, et, shape)
new_vi = [
    ("t39p", TP.UINT8, [6,6]), ("oog2d", TP.BOOL, [30,1]), ("oog30", TP.BOOL, [30]),
    ("new_idx", TP.INT32, [30]), ("t45", TP.UINT8, [30,6]), ("t46", TP.UINT8, [30,30]),
    ("mc1", TP.FLOAT16, [30,1]), ("mc2", TP.FLOAT16, [30,1]),
    ("e1", TP.BOOL, [30,30]), ("e2", TP.BOOL, [30,30]), ("t115", TP.BOOL, [30,30]),
]
# Drop VIs for removed tensors AND for every name we re-add (avoid duplicates,
# which the scorer's uniqueness check rejects -> memory unmeasurable).
drop_vi = {"t87","t88","t113","t114","t117","t118","t119","t120"} | {nm for nm,_,_ in new_vi}
keep_vi = [v for v in g.value_info if v.name not in drop_vi]
del g.value_info[:]
g.value_info.extend(keep_vi)
for nm, et, sh in new_vi:
    g.value_info.extend([vinfo(nm, et, sh)])

# --- prune orphan initializers ---
used = {inp for nd in g.node for inp in nd.input}
keep_init = [i for i in g.initializer if i.name in used]
del g.initializer[:]; g.initializer.extend(keep_init)

onnx.checker.check_model(m)
import os; os.makedirs("/tmp/ng", exist_ok=True)
onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node), "inits", len(g.initializer))

# ---- verify: ORT byte-exact over all examples + scorer ----
sys.path.insert(0, "lab")
import scorer as SC
import onnxruntime as ort
task = json.load(open("neurogolf-2026/task107.json"))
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
    inp = onehot(ex["input"])
    out = sess.run(None, {"input": inp})[0]
    pred = (out > 0.0)
    exp = onehot(ex["output"]) > 0.5
    if np.array_equal(pred, exp): ok += 1
print("ORT byte-exact: %d/%d" % (ok, len(exs)))
ev = SC.evaluate(onnx.load(OUT), task, run_examples=True)
print("cost", ev["cost"], "points", round(ev["points"],4), "ready", ev.get("ready"))
