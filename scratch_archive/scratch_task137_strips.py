"""t137 P2 strip-rebuild: the occupancy plane p32 = ReduceMax(input, axes=[1]) -> [1,1,30,30]
f32 (3600B, the single largest tensor) has ONE consumer: Greater(p32, half32) -> ingrid bool.
in-grid[h,w] = (max_c input[c,h,w] > 0.5) is 1 iff cell (h,w) is inside the grid. Because the
grid is a top-left GHxGW rectangle, in-grid[h,w] <=> (row h occupied) AND (col w occupied),
EXACTLY for any grid dims. So rebuild ingrid from two 1-D presence strips:
  pr = ReduceMax(input,[1,3]) [1,1,30,1]; pc = ReduceMax(input,[1,2]) [1,1,1,30];
  ingrid = And(Greater(pr,h), Greater(pc,h))  (broadcast to [1,1,30,30]).
Drops the 3600B f32 plane for 300B of strips. Byte-identical on ALL inputs (pure separable-
rectangle identity, no grid-size assumption -> hidden-safe). t137 is NOT WALL. opset 11, no Einsum.
"""
import onnx, sys, json, os
import numpy as np
from onnx import helper as H, numpy_helper as nh, TensorProto as TP

SRC = "work/best/task137.onnx"; OUT = "/tmp/ng/task137_strips.onnx"
m = onnx.load(SRC); g = m.graph

# --- drop p32 producer (ReduceMax->p32) and the old ingrid producer (Greater(p32)->ingrid) ---
keep = [nd for nd in g.node if nd.output and nd.output[0] not in ("p32", "ingrid")]
# locate where the old Greater->ingrid sat so the new block lands before the Where consuming ingrid
ins_at = next(i for i, nd in enumerate(g.node) if nd.output and nd.output[0] == "ingrid")
# index of that node within `keep` is the count of kept nodes preceding it
n_before = sum(1 for nd in g.node[:ins_at] if nd.output and nd.output[0] not in ("p32", "ingrid"))

block = [
    H.make_node("ReduceMax", ["input"], ["pr"], name="rm_pr", axes=[1, 3], keepdims=1),
    H.make_node("ReduceMax", ["input"], ["pc"], name="rm_pc", axes=[1, 2], keepdims=1),
    H.make_node("Greater", ["pr", "half32"], ["rowg"], name="gt_rowg"),
    H.make_node("Greater", ["pc", "half32"], ["colg"], name="gt_colg"),
    H.make_node("And", ["rowg", "colg"], ["ingrid"], name="and_ingrid"),
]
new_nodes = keep[:n_before] + block + keep[n_before:]
del g.node[:]; g.node.extend(new_nodes)

# --- value_info: drop p32 (gone); declare the new strips + ingrid correctly ---
keep_vi = [v for v in g.value_info if v.name not in ("p32", "pr", "pc", "rowg", "colg", "ingrid")]
del g.value_info[:]; g.value_info.extend(keep_vi)
g.value_info.append(H.make_tensor_value_info("pr", TP.FLOAT, [1, 1, 30, 1]))
g.value_info.append(H.make_tensor_value_info("pc", TP.FLOAT, [1, 1, 1, 30]))
g.value_info.append(H.make_tensor_value_info("rowg", TP.BOOL, [1, 1, 30, 1]))
g.value_info.append(H.make_tensor_value_info("colg", TP.BOOL, [1, 1, 1, 30]))
g.value_info.append(H.make_tensor_value_info("ingrid", TP.BOOL, [1, 1, 30, 30]))

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "opset", m.opset_import[0].version, "nodes", len(g.node))

sys.path.insert(0, "lab"); import scorer as SC
task = json.load(open("neurogolf-2026/task137.json"))
ro = SC.evaluate(onnx.load(SRC), task, run_examples=True)
rn = SC.evaluate(m, task, run_examples=True)
print("OLD cost", ro.get("cost"), "points", ro.get("points"), "ready", ro.get("ready"))
print("NEW cost", rn.get("cost"), "points", rn.get("points"), "ready", rn.get("ready"))
