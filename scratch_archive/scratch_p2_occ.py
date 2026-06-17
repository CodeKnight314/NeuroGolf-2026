"""Generalized lever-P2 strip-rebuild for a Conv(input, ones) occupancy plane.

A [1,1,30,30] f32 plane = Conv(input, ones[1,10,1,1]) sums the one-hot channels -> exactly 1 at every
in-grid cell, 0 in the zero-padding. Its sole consumer is Cast->u8 (the in-grid mask). Since an ARC grid
is always a solid origin rectangle [0:H,0:W], the mask is separable:
    in_grid[r,c] = row_present[r] AND col_present[c]
Rebuild the u8 mask from two 1-D presence strips (drops the 3600B f32 plane, adds ~300B):
    row_has = ReduceMax(input, axes=[1,3]) f32 [1,1,30,1];  col_has = ReduceMax(input, axes=[1,2]) [1,1,1,30]
    mask = Mul(Cast(row_has->u8), Cast(col_has->u8))  -> u8 [1,1,30,30]   (== old occupancy)
Function-preserving on EVERY valid one-hot -> hidden-safe even on WALL/variable-grid tasks.

Usage: python3 scratch_p2_occ.py <task> <conv_out> <cast_out> <weight_init>
"""
import onnx, numpy as np, sys, json, os
from onnx import helper as H, numpy_helper as NH, TensorProto as TP

T, CONV_OUT, CAST_OUT, WNAME = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
SRC = f"work/best/task{T}.onnx"; OUT = f"/tmp/ng/task{T}_p2occ.onnx"
m = onnx.load(SRC); g = m.graph
I = {t.name: NH.to_array(t) for t in g.initializer}

n_conv = next(nd for nd in g.node if nd.output[0] == CONV_OUT)
assert n_conv.op_type == "Conv" and list(n_conv.input) == ["input", WNAME]
assert np.array_equal(I[WNAME].ravel(), np.ones(I[WNAME].size)) and I[WNAME].size <= 10, "weight must be all-ones"
cons_conv = [nd for nd in g.node if CONV_OUT in nd.input]
assert [c.op_type for c in cons_conv] == ["Cast"] and cons_conv[0].output[0] == CAST_OUT
n_cast = cons_conv[0]
assert [a.i for a in n_cast.attribute if a.name == "to"] == [TP.UINT8]
wshared = sum(1 for nd in g.node if WNAME in nd.input) == 1
conv_idx = list(g.node).index(n_conv)
print(f"verified: {CONV_OUT}=Conv(input,ones) occupancy; sole consumer Cast->u8 {CAST_OUT}; weight-unique={wshared}")

g.node.remove(n_conv); g.node.remove(n_cast)
if wshared:
    g.initializer.remove(next(t for t in g.initializer if t.name == WNAME))

new = [
    H.make_node("ReduceMax", ["input"], [f"{CAST_OUT}_rh"], name=f"{CAST_OUT}_rh", axes=[1, 3], keepdims=1),
    H.make_node("ReduceMax", ["input"], [f"{CAST_OUT}_ch"], name=f"{CAST_OUT}_ch", axes=[1, 2], keepdims=1),
    H.make_node("Cast", [f"{CAST_OUT}_rh"], [f"{CAST_OUT}_rhu"], name=f"{CAST_OUT}_rhu", to=TP.UINT8),
    H.make_node("Cast", [f"{CAST_OUT}_ch"], [f"{CAST_OUT}_chu"], name=f"{CAST_OUT}_chu", to=TP.UINT8),
    H.make_node("Mul", [f"{CAST_OUT}_rhu", f"{CAST_OUT}_chu"], [CAST_OUT], name=f"{CAST_OUT}_mul"),
]
for k, nd in enumerate(new):
    g.node.insert(conv_idx + k, nd)

drop = {CONV_OUT, f"{CAST_OUT}_rh", f"{CAST_OUT}_ch", f"{CAST_OUT}_rhu", f"{CAST_OUT}_chu"}
keep_vi = [v for v in g.value_info if v.name not in drop]
del g.value_info[:]; g.value_info.extend(keep_vi)
g.value_info.append(H.make_tensor_value_info(f"{CAST_OUT}_rh", TP.FLOAT, [1, 1, 30, 1]))
g.value_info.append(H.make_tensor_value_info(f"{CAST_OUT}_ch", TP.FLOAT, [1, 1, 1, 30]))
g.value_info.append(H.make_tensor_value_info(f"{CAST_OUT}_rhu", TP.UINT8, [1, 1, 30, 1]))
g.value_info.append(H.make_tensor_value_info(f"{CAST_OUT}_chu", TP.UINT8, [1, 1, 1, 30]))
if not any(v.name == CAST_OUT for v in g.value_info):
    g.value_info.append(H.make_tensor_value_info(CAST_OUT, TP.UINT8, [1, 1, 30, 30]))

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node))

sys.path.insert(0, "lab"); import scorer as SC
task = json.load(open(f"neurogolf-2026/task{T}.json"))
res_old = SC.evaluate(onnx.load(SRC), task, run_examples=True)
res_new = SC.evaluate(m, task, run_examples=True)
print("OLD cost", res_old.get("cost"), "ready", res_old.get("ready"))
print("NEW cost", res_new.get("cost"), "points", res_new.get("points"), "ready", res_new.get("ready"))
