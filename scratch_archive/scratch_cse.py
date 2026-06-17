"""Generic function-preserving CSE: merge nodes with identical (op_type, inputs, attributes).
Rewire every consumer (and graph output) of a duplicate's output to the canonical output, drop the
duplicate node + its value_info. Byte-exact (identical deterministic computation). Usage: scratch_cse.py <task>
"""
import onnx, sys, json, os
from onnx import helper as H, TensorProto as TP

T = sys.argv[1]
SRC = f"work/best/task{int(T):03d}.onnx"; OUT = f"/tmp/ng/task{int(T):03d}_cse.onnx"
m = onnx.load(SRC); g = m.graph

# ---- find duplicates ----
seen = {}; remap = {}  # dup_out -> canonical_out
for nd in g.node:
    if nd.op_type == "Constant":
        continue
    key = (nd.op_type, tuple(nd.input), tuple(sorted((a.name, a.SerializeToString()) for a in nd.attribute)))
    if key in seen:
        remap[nd.output[0]] = seen[key]
    else:
        seen[key] = nd.output[0]
print(f"{len(remap)} duplicate nodes to merge")
if not remap:
    print("nothing to do"); sys.exit(0)

# resolve chains (dup of a dup)
def canon(x):
    while x in remap: x = remap[x]
    return x
remap = {d: canon(d) for d in remap}

# ---- rewire consumers + graph outputs; remove dup-producing nodes ----
dup_outs = set(remap)
keep = []
for nd in g.node:
    if nd.output[0] in dup_outs and nd.op_type != "Constant":
        continue  # drop the duplicate producer
    for i, nm in enumerate(nd.input):
        if nm in remap: nd.input[i] = remap[nm]
    keep.append(nd)
del g.node[:]; g.node.extend(keep)
for o in g.output:
    assert o.name not in remap, "graph output was a duplicate (unexpected)"

# ---- drop value_info for removed dup tensors ----
keep_vi = [v for v in g.value_info if v.name not in dup_outs]
del g.value_info[:]; g.value_info.extend(keep_vi)

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node))

sys.path.insert(0, "lab"); import scorer as SC
task = json.load(open(f"neurogolf-2026/task{int(T):03d}.json"))
ro = SC.evaluate(onnx.load(SRC), task, run_examples=True)
rn = SC.evaluate(m, task, run_examples=True)
print("OLD cost", ro.get("cost"), "ready", ro.get("ready"))
print("NEW cost", rn.get("cost"), "points", rn.get("points"), "ready", rn.get("ready"))
