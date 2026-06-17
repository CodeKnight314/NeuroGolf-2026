"""t196 crop-front: the 1x1 ARANGE value-plane Conv produces vshift30 [1,1,30,30] f32 (3600B)
but only [0:15,0:15] (vshift15) is sliced out. Fold Conv+Slice into ONE Einsum
'nchw,c,hp,wq,x->nxpq'. Requires Einsum (opset>=12) -> bump opset 11->14 (grader-accepted;
t196's ops Conv/Slice/Greater/Less/Equal/Cast/Or/Where/Sub/Mul/Add/Pad are all byte-stable 11->14).
Byte-identical (reproduces the exact channel-collapse-then-crop). NOT a WALL task.
"""
import onnx, sys, json, os
import numpy as np
from onnx import helper as H, numpy_helper as nh, TensorProto as TP

SRC = "work/best/task196.onnx"; OUT = "/tmp/ng/task196_cropfront.onnx"
m = onnx.load(SRC); g = m.graph
inits = {i.name: nh.to_array(i) for i in g.initializer}

# bump opset 11 -> 14 for Einsum
for op in m.opset_import:
    if op.domain in ("", "ai.onnx"):
        op.version = 14

arange = inits["ARANGE_1_10"].reshape(-1).astype(np.float32)   # [10]
crop = np.eye(30, dtype=np.float32)[:, :15]                      # [30,15], rows/cols 0..14
ones1 = np.array([1.0], dtype=np.float32)
g.initializer.append(nh.from_array(arange, "t196_arange10"))
g.initializer.append(nh.from_array(crop, "t196_crop"))
g.initializer.append(nh.from_array(ones1, "t196_ones1"))

# drop Conv(vshift30) + Slice(vshift15)
keep = [nd for nd in g.node if nd.output and nd.output[0] not in ("vshift30", "vshift15")]
del g.node[:]
einsum = H.make_node("Einsum", ["input", "t196_arange10", "t196_crop", "t196_crop", "t196_ones1"],
                     ["vshift15"], name="cf_vshift", equation="nchw,c,hp,wq,x->nxpq")
g.node.extend([einsum] + keep)

orphans = {"ARANGE_1_10", "crop_starts", "crop_ends_v", "crop_axes", "crop_steps"}
kept = [i for i in g.initializer if i.name not in orphans]
del g.initializer[:]; g.initializer.extend(kept)

keep_vi = [v for v in g.value_info if v.name != "vshift30"]
del g.value_info[:]; g.value_info.extend(keep_vi)
if not any(v.name == "vshift15" for v in g.value_info):
    g.value_info.append(H.make_tensor_value_info("vshift15", TP.FLOAT, [1, 1, 15, 15]))

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "opset", m.opset_import[0].version, "nodes", len(g.node))

sys.path.insert(0, "lab"); import scorer as SC
task = json.load(open("neurogolf-2026/task196.json"))
ro = SC.evaluate(onnx.load(SRC), task, run_examples=True)
rn = SC.evaluate(m, task, run_examples=True)
print("OLD cost", ro.get("cost"), "points", ro.get("points"), "ready", ro.get("ready"))
print("NEW cost", rn.get("cost"), "points", rn.get("points"), "ready", rn.get("ready"))
