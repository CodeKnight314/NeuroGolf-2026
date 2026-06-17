"""task32 f16-demote of the downstream value/gravity planes (lever K).

Banked net (2299): Einsum(input)->ng_enc f32 [1,6,6] (input-reader, FORCED f32) -> Reshape
-> encoded; then 11 f32 [1,1,6,6] planes (78% of mem) carry only small ints: value plane
color+1 in {0..10}, occupancy {0,1}, nonzero {0,1}, cumsum/counts/row-indices <=6. All
f16-EXACT (ints <=2048). Demote every DOWNSTREAM f32 plane to f16 (halves 144B->72B); keep
ng_enc f32 (Einsum output) and insert ONE Cast(ng_enc->f16) before the Reshape; keep
target_r_int i32 (ScatterElements index) and the bool planes. The bool re-onehot tail
(decoded_b 360B -> Pad) is already optimal (6x6x10 bool < a 30x30 padded value plane).

Risk: H_f = Sqrt(n_sq) in f16 -- a 1-ULP slip on a perfect square would break the int-cast
of the gravity row index. n_sq = N^2 in {1,4,9,16,25,36}; f16 sqrt of a perfect square should
be the exact integer. The 266/266 byte-exact check is the oracle; if it fails, hedge n_sq/H_f
to f32. Function-preserving on all inputs -> hidden-safe (variable-N is fine).
"""
import onnx, numpy as np, sys, json, os
from onnx import helper as H, numpy_helper as NH, TensorProto as TP

SRC = "work/best/task032.onnx"
OUT = "/tmp/ng/task032_f16.onnx"
m = onnx.load(SRC); g = m.graph

F16_INTERS = {"encoded", "in_grid", "nonzero_mask", "cum_nz_above", "cum_masked",
              "target_r_zero_or_out", "target_r_nz", "target_r_f", "output_encoded",
              "K_col", "HmK", "n_sq", "H_minus_1", "H_f"}
F16_INITS = {"conv_w", "zero_data", "row_idx_f", "one_f"}
# untouched: ng_enc (f32, Einsum out), target_r_int (i32 index), cond_nz_b/decoded_b (bool),
#            ng_arange/ng_eye (f32 Einsum operands), int64 shape/axis inits.

# 1) retype the chosen intermediates -> f16
for vi in g.value_info:
    if vi.name in F16_INTERS:
        vi.type.tensor_type.elem_type = TP.FLOAT16

# 1b) any Cast node WRITING a demoted tensor must change its `to` attr to FLOAT16
#     (Cast output dtype is set by the attribute, not the input). The target_r_int Cast
#     (-> i32 scatter index) is NOT in F16_INTERS, so it is left as INT32.
for nd in g.node:
    if nd.op_type == "Cast" and nd.output[0] in F16_INTERS:
        for at in nd.attribute:
            if at.name == "to":
                at.i = int(TP.FLOAT16)

# 2) convert the chosen initializers -> f16 (same element count -> params unchanged)
new_inits = []
for t in g.initializer:
    if t.name in F16_INITS:
        a = NH.to_array(t).astype(np.float16)
        new_inits.append(NH.from_array(a, t.name))
    else:
        new_inits.append(t)
del g.initializer[:]; g.initializer.extend(new_inits)

# 3) insert Cast(ng_enc f32 -> ng_enc_h f16) right after the Einsum; rewire Reshape to read it
rsh = next(nd for nd in g.node if nd.op_type == "Reshape" and nd.input[0] == "ng_enc")
assert rsh.output[0] == "encoded", rsh
rsh.input[0] = "ng_enc_h"
new_nodes = []
for nd in g.node:
    new_nodes.append(nd)
    if nd.op_type == "Einsum" and nd.output[0] == "ng_enc":
        new_nodes.append(H.make_node("Cast", ["ng_enc"], ["ng_enc_h"], name="ng_enc_h", to=int(TP.FLOAT16)))
del g.node[:]; g.node.extend(new_nodes)
g.value_info.append(H.make_tensor_value_info("ng_enc_h", TP.FLOAT16, [1, 6, 6]))

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node))

# ---- numpy sanity: f16 sqrt of the perfect squares we expect ----
for nsq in (1, 4, 9, 16, 25, 36):
    hf = np.sqrt(np.float16(nsq)); print("  sqrt_f16(%2d) = %s (int=%d)" % (nsq, hf, int(hf)))

# ---- verify byte-identical 266/266 + cost ----
sys.path.insert(0, "lab"); import scorer as SC; import onnxruntime as ort
task = json.load(open("neurogolf-2026/task032.json"))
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
