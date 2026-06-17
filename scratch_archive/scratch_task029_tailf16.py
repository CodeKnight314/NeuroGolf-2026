"""t029 SR/SC index-construction tail f16 demote (sibling of t091). Structure is identical:
detection chain (rc/cc/ro/co/iro/ico/...) is ALREADY f16; the SR/SC index-construction tail is
still f32 (r1m/c1m/Hm/Wm = Cast(Einsum(valid,...) f16 -> f32!), or0/offr/Hi/.../SRge/SRpush/SRoa/
SRt/SRt3 + SC twin). The 4 r1m..Wm Casts needlessly UP-cast already-f16 einsum outputs to f32, and
the whole tail then runs f32. Demote the tail to f16: flip those 4 Casts + SRge/SCge Casts to f16,
retype consts two/big/aidx/iotar -> f16. SR/SC terminal Casts stay f32 (einsum-extract-walled).
BYTE-EXACT: in-range target indices (offr+aidx <= ~58) are f16-exact; sentinel-pushed rows
(+big) only need to stay outside [0,29] for Equal(SRt3,iotar)=False, which f16 rounding preserves
regardless of big's magnitude (same argument as t091, which verified 266/266). t029 not WALL.
~1248B f32 tail -> ~624B, ~+0.04. Function-preserving => hidden-safe.
"""
import onnx, sys, json, os
import numpy as np
from onnx import helper as H, numpy_helper as nh, TensorProto as TP

SRC = "work/best/task029.onnx"; OUT = "/tmp/ng/task029_tailf16.onnx"
m = onnx.load(SRC); g = m.graph
F16 = TP.FLOAT16

# f32 tail tensors -> f16. KEEP r1m/c1m/Hm/Wm as f32 (the f16-Einsum->f32-Cast boundary ORT
# already handles); insert clean f32->f16 casts after them so the tail still runs f16.
DEMOTE = {
    "or0", "offr", "oc0", "offc", "Hi", "Wi",
    "SRo", "SRge", "SRpush", "SRoa", "SRt", "SRt3",
    "SCo", "SCge", "SCpush", "SCoa", "SCt", "SCt3",
}
# consts consumed purely by the f16 tail
CONST_F16 = {"two", "big", "aidx", "iotar"}
# Cast nodes whose OUTPUT must become f16 (the GreaterOrEqual->Cast in the tail)
CAST_TO_F16 = {"SRge", "SCge"}
# rewire: scalar f32 -> add a f32->f16 cast, consumers use the *16 name
SCALAR_CAST = {"r1m": "r1m16", "c1m": "c1m16", "Hm": "Hm16", "Wm": "Wm16"}

# 1) retype the constant initializers
new_inits = []
for init in g.initializer:
    if init.name in CONST_F16:
        new_inits.append(nh.from_array(nh.to_array(init).astype(np.float16), init.name))
    else:
        new_inits.append(init)
del g.initializer[:]; g.initializer.extend(new_inits)

# 2) flip the SRge/SCge Cast `to` attrs to f16 (SR/SC terminal + r1m..Wm casts untouched = f32)
for nd in g.node:
    if nd.op_type == "Cast" and nd.output[0] in CAST_TO_F16:
        for a in nd.attribute:
            if a.name == "to":
                a.i = int(F16)

# 2b) rewire tail consumers of the f32 scalars onto fresh f32->f16 casts
for nd in g.node:
    for j, inp in enumerate(nd.input):
        if inp in SCALAR_CAST and nd.output and nd.output[0] in DEMOTE:
            nd.input[j] = SCALAR_CAST[inp]
# insert the 4 scalar casts right after Wm is produced (all 4 scalars exist by then)
wm_idx = next(i for i, nd in enumerate(g.node) if nd.output and nd.output[0] == "Wm")
new_casts = [H.make_node("Cast", [src], [dst], name="c_" + dst, to=int(F16))
             for src, dst in SCALAR_CAST.items()]
for k, c in enumerate(new_casts):
    g.node.insert(wm_idx + 1 + k, c)

# 3) value_info: retype the demoted tail tensors to f16; declare the 4 scalar casts
for vi in g.value_info:
    if vi.name in DEMOTE:
        vi.type.tensor_type.elem_type = F16
for dst in SCALAR_CAST.values():
    g.value_info.append(H.make_tensor_value_info(dst, F16, [1]))

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "opset", m.opset_import[0].version, "nodes", len(g.node))

sys.path.insert(0, "lab"); import scorer as SC
task = json.load(open("neurogolf-2026/task029.json"))
ro = SC.evaluate(onnx.load(SRC), task, run_examples=True)
rn = SC.evaluate(m, task, run_examples=True)
print("OLD cost", ro.get("cost"), "points", ro.get("points"), "ready", ro.get("ready"))
print("NEW cost", rn.get("cost"), "points", rn.get("points"), "ready", rn.get("ready"))
