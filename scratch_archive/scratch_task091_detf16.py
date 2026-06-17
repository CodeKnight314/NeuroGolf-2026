"""t091 detection-chain f16 demote. The dominant cost (SR/SC [1,30,30] f32 = 7200B) is
einsum-extract-WALLED (forced f32 by the terminal Einsum('nkrw,nar,nbw->nkab',input,SR,SC) which
reads f32 input). But the ~18 [1,30] f32 detection planes (rocc/ir/rmsk/SRt/... 120B each) are
DOWNSTREAM INTERMEDIATES, not input-readers: the only f32-pinned nodes are rsum/csum (input-reader
einsums) at the front and SR/SC at the back. The whole middle (Min/Mul/ReduceMax/ReduceMin/Add/Sub/
GreaterOrEqual/Equal) has f16 kernels (no island fragmentation) and carries only small ints
(counts<=30, sentinel 99, indices<=159 << 2048) => f16 is BYTE-EXACT. Demote the chain f16:
~2160B [1,30] -> 1080B, +2 boundary casts (rsum16/csum16 60B ea). Net ~ -1100B, ~+0.10.
Function-preserving (integer-exact f16) => hidden-safe; t091 is NOT WALL. opset unchanged.
"""
import onnx, sys, json, os
import numpy as np
from onnx import helper as H, numpy_helper as nh, TensorProto as TP

SRC = "work/best/task091.onnx"; OUT = "/tmp/ng/task091_detf16.onnx"
m = onnx.load(SRC); g = m.graph
F16 = TP.FLOAT16

# detection-chain intermediates to demote f32 -> f16 (NOT rsum/csum readers, NOT SR/SC, NOT bool)
DEMOTE = {
    "rocc", "cocc", "ir", "r1raw", "ic", "c1", "rinv", "rpush", "rmsk", "r0raw",
    "cinv", "cpush", "cmsk", "c0", "r1", "r0", "r1p", "Hb", "c1p", "Wb",
    "SRo", "SRge", "SRpush", "SRoa", "SRt", "SRt3",
    "SCo", "SCge", "SCpush", "SCoa", "SCt", "SCt3",
}
# constant inits consumed PURELY by the f16 chain -> retype to f16
CONST_F16 = {"one", "iota1", "big", "aidx", "iotar"}

# 1) retype the constant initializers to f16
new_inits = []
for init in g.initializer:
    if init.name in CONST_F16:
        arr = nh.to_array(init).astype(np.float16)
        new_inits.append(nh.from_array(arr, init.name))
    else:
        new_inits.append(init)
del g.initializer[:]; g.initializer.extend(new_inits)

# 2) rewire the two Min nodes onto f16 casts of the readers; 3) flip SRge/SCge Cast -> f16
for nd in g.node:
    if nd.op_type == "Min" and nd.input[0] == "rsum":
        nd.input[0] = "rsum16"
    if nd.op_type == "Min" and nd.input[0] == "csum":
        nd.input[0] = "csum16"
    if nd.op_type == "Cast" and nd.output[0] in ("SRge", "SCge"):
        for a in nd.attribute:
            if a.name == "to":
                a.i = int(F16)

# insert rsum16 = Cast(rsum), csum16 = Cast(csum) right before the first Min consumer
cast_r = H.make_node("Cast", ["rsum"], ["rsum16"], name="cast_rsum16", to=int(F16))
cast_c = H.make_node("Cast", ["csum"], ["csum16"], name="cast_csum16", to=int(F16))
idx = next(i for i, nd in enumerate(g.node) if nd.op_type == "Min")
g.node.insert(idx, cast_c)
g.node.insert(idx, cast_r)   # order: rsum16 then csum16, both before the Mins

# 4) value_info: retype demoted tensors to f16; add the two new cast outputs
rsum_vi = next((v for v in g.value_info if v.name == "rsum"), None)
rshape = [d.dim_value for d in rsum_vi.type.tensor_type.shape.dim] if rsum_vi else [1, 30]
for vi in g.value_info:
    if vi.name in DEMOTE:
        vi.type.tensor_type.elem_type = F16
for nm in ("rsum16", "csum16"):
    g.value_info.append(H.make_tensor_value_info(nm, F16, rshape))

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "opset", m.opset_import[0].version, "nodes", len(g.node))

sys.path.insert(0, "lab"); import scorer as SC
task = json.load(open("neurogolf-2026/task091.json"))
ro = SC.evaluate(onnx.load(SRC), task, run_examples=True)
rn = SC.evaluate(m, task, run_examples=True)
print("OLD cost", ro.get("cost"), "points", ro.get("points"), "ready", ro.get("ready"))
print("NEW cost", rn.get("cost"), "points", rn.get("points"), "ready", rn.get("ready"))
