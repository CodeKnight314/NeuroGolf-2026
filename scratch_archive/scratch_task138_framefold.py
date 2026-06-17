"""task138 structural plane-count fold (lever O): drop the border-ring masks.

The banked net (24188, dtype-floored per r168) restores borders via:
  t95 = And(t63, t60)         # OPEN interior rectangle  [26,26] bool
  t96 = Not(t95)              # [26,26] bool
  t97 = And(t94, t96)         # border ring = frame(t94) AND NOT interior  [26,26]
  t98 = Where(t97, t20, t87)  # border -> raw value t20, else -> beam assembly t87
  t99 = Where(t94, t98, i16)  # in-frame -> t98, else -> sentinel

Within the frame, border = frame AND NOT interior, so selecting raw on the border
and beam elsewhere is byte-identically Where(interior, beam, raw):
  t98' = Where(t95, t87, t20)   # interior -> beam t87, else (border/outside) -> raw t20
  t99  = Where(t94, t98', i16)  # unchanged
Proof (3 regions, t95 subset t94):
  outside frame: orig t98=Where(F,..)=t87, fold t98'=Where(F,..)=t20  -> both discarded by t99 (->i16)
  border (t94 & ~t95): orig t98=Where(T,t20,t87)=t20; fold t98'=Where(F,t87,t20)=t20  SAME
  interior (t95):      orig t97=And(T,~T)=F -> t98=t87; fold t98'=Where(T,t87,t20)=t87  SAME
Byte-identical. Drops t96 (Not) + t97 (And) = -1352B. Function-preserving -> hidden-safe.
Surgical edit of work/best/task138.onnx (keeps every other plane/dtype exactly).
"""
import onnx, numpy as np, sys, json, os
from onnx import helper as H, TensorProto as TP

SRC = "work/best/task138.onnx"
OUT = "/tmp/ng/task138_framefold.onnx"
m = onnx.load(SRC)
g = m.graph

# locate the three nodes by their output name
def find(out):
    for nd in g.node:
        if out in nd.output:
            return nd
    raise KeyError(out)

n_not = find("t96")   # Not(t95) -> t96
n_and = find("t97")   # And(t94, t96) -> t97
n_w98 = find("t98")   # Where(t97, t20, t87) -> t98
assert n_not.op_type == "Not" and list(n_not.input) == ["t95"], n_not
assert n_and.op_type == "And" and list(n_and.input) == ["t94", "t96"], n_and
assert n_w98.op_type == "Where" and list(n_w98.input) == ["t97", "t20", "t87"], n_w98

# rewire t98: Where(t97, t20, t87) -> Where(t95, t87, t20)  (flip cond + swap branches)
del n_w98.input[:]
n_w98.input.extend(["t95", "t87", "t20"])

# drop the two now-dead nodes
g.node.remove(n_not)
g.node.remove(n_and)

# drop their value_info (scorer counts named intermediates; dead names must go)
keep_vi = [vi for vi in g.value_info if vi.name not in ("t96", "t97")]
del g.value_info[:]
g.value_info.extend(keep_vi)

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node), "(was 91)")

# ---- verify byte-identical 266/266 + cost ----
sys.path.insert(0, "lab"); import scorer as SC; import onnxruntime as ort
task = json.load(open("neurogolf-2026/task138.json"))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
def onehot(grid):
    a = np.array(grid, np.int64); h, w = a.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for c in range(10):
        x[0, c, :h, :w] = (a[:h, :w] == c)
    return x
right = 0
for ex in exs:
    out = sess.run(None, {"input": onehot(ex["input"])})[0]
    if np.array_equal(out > 0.0, onehot(ex["output"]) > 0.5): right += 1
print("exact %d/%d" % (right, len(exs)))
res = SC.evaluate(m, task, run_examples=True)
print("cost", res.get("cost"), "points", res.get("points"), "ready", res.get("ready"))
