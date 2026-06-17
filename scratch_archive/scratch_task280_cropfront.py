"""t280 crop-front: fold ReduceSum(input,ch)->[1,1,30,30] f32 + static Slice[0:20,0:20]
into ONE 4-operand Einsum producing active_f20 [1,1,20,20] directly. Byte-identical
(reproduces the exact ReduceSum-then-Slice arithmetic; no grid-size assumption -> hidden-safe
even though t280 is WALL). Drops the 3600B full-30x30 plane. opset 17.
"""
import onnx, sys, json, os
import numpy as np
from onnx import helper as H, numpy_helper as nh, TensorProto as TP

SRC = "work/best/task280.onnx"; OUT = "/tmp/ng/task280_cropfront.onnx"
m = onnx.load(SRC); g = m.graph

# --- new inits: crop = eye(30)[:, :20] (selects rows/cols 0..19), shared both axes; dummy ones[1] ---
crop = np.eye(30, dtype=np.float32)[:, :20]            # [30,20], crop[h,p]=1 iff h==p
ones1 = np.array([1.0], dtype=np.float32)              # [1]
g.initializer.append(nh.from_array(crop, "crop_3020"))
g.initializer.append(nh.from_array(ones1, "ones1_f32"))

# --- drop the two folded nodes (ReduceSum->active_full_f, Slice->active_f20) ---
keep = [nd for nd in g.node if nd.output and nd.output[0] not in ("active_full_f", "active_f20")]
del g.node[:]
# Einsum computes occupancy summed over channels c, cropped h,w to 20, with dummy x=1 channel -> [1,1,20,20]
einsum = H.make_node("Einsum", ["input", "crop_3020", "crop_3020", "ones1_f32"],
                     ["active_f20"], name="cf_active", equation="nchw,hp,wq,x->nxpq")
g.node.extend([einsum] + keep)   # Einsum first (only needs input + inits)

# --- drop now-orphan inits ---
orphans = {"starts_20hw", "ends_20hw", "axes_ch"}
kept_inits = [i for i in g.initializer if i.name not in orphans]
del g.initializer[:]; g.initializer.extend(kept_inits)

# --- value_info: remove active_full_f (gone); ensure active_f20 stays declared exactly once ---
vis = {v.name: v for v in g.value_info}
keep_vi = [v for v in g.value_info if v.name != "active_full_f"]
del g.value_info[:]; g.value_info.extend(keep_vi)
have_af20 = any(v.name == "active_f20" for v in g.value_info)
if not have_af20:
    g.value_info.append(H.make_tensor_value_info("active_f20", TP.FLOAT, [1, 1, 20, 20]))

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node), "inits", len(g.initializer))

sys.path.insert(0, "lab"); import scorer as SC
task = json.load(open("neurogolf-2026/task280.json"))
ro = SC.evaluate(onnx.load(SRC), task, run_examples=True)
rn = SC.evaluate(m, task, run_examples=True)
print("OLD cost", ro.get("cost"), "points", ro.get("points"), "ready", ro.get("ready"))
print("NEW cost", rn.get("cost"), "points", rn.get("points"), "ready", rn.get("ready"))
PY = None
