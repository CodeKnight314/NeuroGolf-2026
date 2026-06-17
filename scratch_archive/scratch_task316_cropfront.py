"""t316 crop-front: a spatial [10,1] column Conv produces color_cols_raw [1,1,21,30] f32
(2520B) but only row 0, cols 0..9 ([1,1,1,10]) is sliced out. Fold Conv+Slice into ONE Einsum
by ZERO-PADDING the kernel to full input height (30) so it contracts the size-30 h-axis:
  color_col[q] = sum_{c,h} input[c,h,q] * Wk_full[c,h]   (Wk_full[c,h]=W[0,c,h,0] for h<10 else 0)
Byte-identical (reproduces the exact Conv-then-Slice for output row 0). opset 17.
"""
import onnx, sys, json, os
import numpy as np
from onnx import helper as H, numpy_helper as nh, TensorProto as TP

SRC = "work/best/task316.onnx"; OUT = "/tmp/ng/task316_cropfront.onnx"
m = onnx.load(SRC); g = m.graph
inits = {i.name: nh.to_array(i) for i in g.initializer}

W = inits["col_kernel"]            # [1,10,10,1] -> Wk[c,k]=W[0,c,k,0]
Wk = W[0, :, :, 0]                 # [10,10]
Wk_full = np.zeros((10, 30), dtype=np.float32)
Wk_full[:, :10] = Wk.astype(np.float32)   # [10,30], zero beyond kernel height -> exact for output row 0
cropq = np.eye(30, dtype=np.float32)[:, :10]   # [30,10], selects cols 0..9
ones1 = np.array([1.0], dtype=np.float32)      # [1] dummy for the two size-1 output axes
g.initializer.append(nh.from_array(Wk_full, "t316_Wkfull"))
g.initializer.append(nh.from_array(cropq, "t316_cropq"))
g.initializer.append(nh.from_array(ones1, "t316_ones1"))

# drop the Conv (color_cols_raw) and Slice (color_col)
keep = [nd for nd in g.node if nd.output and nd.output[0] not in ("color_cols_raw", "color_col")]
del g.node[:]
einsum = H.make_node("Einsum", ["input", "t316_Wkfull", "t316_cropq", "t316_ones1", "t316_ones1"],
                     ["color_col"], name="cf_colcol", equation="nchw,ch,wq,x,p->nxpq")
g.node.extend([einsum] + keep)

# drop orphan inits (col_kernel, st_col, en_col dedicated; axes_all is SHARED -> keep)
orphans = {"col_kernel", "st_col", "en_col"}
kept = [i for i in g.initializer if i.name not in orphans]
del g.initializer[:]; g.initializer.extend(kept)

# value_info: remove color_cols_raw; keep color_col exactly once
keep_vi = [v for v in g.value_info if v.name != "color_cols_raw"]
del g.value_info[:]; g.value_info.extend(keep_vi)
if not any(v.name == "color_col" for v in g.value_info):
    g.value_info.append(H.make_tensor_value_info("color_col", TP.FLOAT, [1, 1, 1, 10]))

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node), "inits", len(g.initializer))

sys.path.insert(0, "lab"); import scorer as SC
task = json.load(open("neurogolf-2026/task316.json"))
ro = SC.evaluate(onnx.load(SRC), task, run_examples=True)
rn = SC.evaluate(m, task, run_examples=True)
print("OLD cost", ro.get("cost"), "points", ro.get("points"), "ready", ro.get("ready"))
print("NEW cost", rn.get("cost"), "points", rn.get("points"), "ready", rn.get("ready"))
