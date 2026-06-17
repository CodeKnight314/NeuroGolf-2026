"""t025 detection-chain f16 demote — 3rd einsum-extract-wall sibling (after t091/t029, r212 vein).
The FULL-chain demote hit the r212 PrecisionFreeCast clash: demoting t30/t32 to f16 makes their
Einsum consumers t33/t34/t36/t37 ('vc,c->v') f16, and those feed f16 Adds (t35/t38) -> ORT
InsertedPrecisionFreeCast LOAD failure in the profiled/sanitized session (the t068-071 Einsums
were ALREADY f16->Sum and fine; only the newly-demoted ones clash).

FIX (t029 v2 pattern): the win is t30/t32 ([10,30] f32 1200B EACH); the rest of the chain is tiny.
So demote ONLY t30/t32 to f16 + i0/i1 (their Einsum weights), let the 3 consumers (t33/t34 Einsum,
t36/t37 Einsum, t39 ReduceMax) produce f16, then BRIDGE each output back to f32 with a clean Cast
so the arith tail (t35/t38 Add, t40 Reshape) stays f32 -- no f16-Einsum->f16-arith boundary.

WALLED f32 (untouched): input-readers t16/t17/t25/t26/t57/t58, selector t52, consts i6/i8 and the
whole t35.. tail. BYTE-EXACT: t30/t32 carry only 0.0/1.0 (Cast of a bool Equal); their Einsum
'vc,c->v' contractions are small-int sums (<=30) f16-exact; bridged back to f32 immediately.
Saves ~1116B (t30/t32 1200 + t33/34/36/37 f16 80 - 5 bridge casts ~164) ~ +0.04. t025 not WALL.
"""
import onnx, sys, json, os
import numpy as np
from onnx import helper as H, numpy_helper as nh, TensorProto as TP

SRC = "work/best/task025.onnx"; OUT = "/tmp/ng/task025_detf16.onnx"
m = onnx.load(SRC); g = m.graph
F16 = TP.FLOAT16; F32 = TP.FLOAT

CONST_F16 = {"i0", "i1"}              # the 'vc,c->v' Einsum weights (must match f16 t30/t32)
CAST_FLIP = {"t30", "t32"}           # bool->f32 Cast -> bool->f16
ISLAND = {"t30", "t32", "t33", "t34", "t36", "t37", "t39"}   # become f16
# f16 island output -> clean f32 bridge; rewire the f32-tail consumer onto the bridge
BRIDGE = {"t33": "t33b", "t34": "t34b", "t36": "t36b", "t37": "t37b", "t39": "t39b"}

# capture original shapes (dim lists) of bridged tensors before retyping
shape_of = {}
for vi in g.value_info:
    if vi.name in BRIDGE:
        shape_of[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]

# 1) retype the constant initializers
new_inits = []
for init in g.initializer:
    if init.name in CONST_F16:
        new_inits.append(nh.from_array(nh.to_array(init).astype(np.float16), init.name))
    else:
        new_inits.append(init)
del g.initializer[:]; g.initializer.extend(new_inits)

# 2) flip t30/t32 Cast `to` -> f16
for nd in g.node:
    if nd.op_type == "Cast" and nd.output and nd.output[0] in CAST_FLIP:
        for a in nd.attribute:
            if a.name == "to":
                a.i = int(F16)

# 3) rewire the f32-tail consumers onto the bridge names (t35=Add(t33,t34), t38=Add(t36,t37),
#    t40=Reshape(t39,i15)) -- only these consume island outputs
for nd in g.node:
    if nd.output and nd.output[0] in BRIDGE:
        continue  # don't touch the producers
    for j, inp in enumerate(nd.input):
        if inp in BRIDGE:
            nd.input[j] = BRIDGE[inp]

# 4) insert a clean f32 Cast right after each island producer
new_nodes = []
for nd in g.node:
    new_nodes.append(nd)
    if nd.output and nd.output[0] in BRIDGE:
        src = nd.output[0]
        new_nodes.append(H.make_node("Cast", [src], [BRIDGE[src]], name="c_" + BRIDGE[src], to=int(F32)))
del g.node[:]; g.node.extend(new_nodes)

# 5) value_info: retype the island to f16; declare the f32 bridges
for vi in g.value_info:
    if vi.name in ISLAND:
        vi.type.tensor_type.elem_type = F16
for src, dst in BRIDGE.items():
    g.value_info.append(H.make_tensor_value_info(dst, F32, shape_of[src]))

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "opset", m.opset_import[0].version, "nodes", len(g.node))

sys.path.insert(0, "lab"); import scorer as SC
task = json.load(open("neurogolf-2026/task025.json"))
ro = SC.evaluate(onnx.load(SRC), task, run_examples=True)
rn = SC.evaluate(m, task, run_examples=True)
print("OLD cost", ro.get("cost"), "points", ro.get("points"), "ready", ro.get("ready"))
print("NEW cost", rn.get("cost"), "points", rn.get("points"), "ready", rn.get("ready"), "err", rn.get("error"))
