"""task169 — recolor 4-conn color-5 blobs by (5 - cellcount). 10x10, 266/266.
Surgical edit of work/best/task169.onnx (cost 8040). Keep the u8 flood-max segmentation
(t11..t25 = blob-id per cell, already optimal u8); REBUILD the bincount+recolor tail with four
orthogonal byte-identical levers:

 (1) REORDER Cast/Reshape: the banked tail does t25(u8)->Cast f32(t26)->Cast i64(t27 [1,1,10,10])
     ->Reshape i64 [100,1] (t28). Instead Reshape t25->[100,1] (u8) THEN Cast->i64 => drops t26
     (400B f32) AND t27 (800B i64); only a 100B u8 reshape added.
 (2) DROP t32: the banked net Reshapes t28->[100] (t32 i64 800B) just to Gather. Gather directly
     with the [100,1] scatter-index t28 (output [100,1]) and reshape after => t32 gone (-800B).
 (3) u8 BINCOUNT: counts <= 100 (10x10 grid) so the whole ScatterND-add base / updates / gathered
     count go u8 (i4 [101], t30, t31, t33, t34) instead of f32 (-~1200B); the banked t35=Cast(t34
     f32->u8) becomes redundant (t34 already u8) and is dropped. (Fall back to f16 if ORT lacks a
     u8 ScatterND(reduction=add) kernel.)
 (4) TAIL COLLAPSE (lever I): the banked tail Equal's the [1,1,10,10] value to a [1,10,10,10] bool
     (t38 1000B) then bool-Pads to output. Instead Pad the u8 VALUE t37 (cval=99 sentinel, not in
     palette 0..9) to [1,1,30,30] u8 (900B) THEN Equal(palette)->output (free). Byte-identical:
     inside-grid 0-cells -> ch0 lights (= background), padded 99 -> all channels false (= old
     default-0 bool pad). Drops t38.

The banked net already does u8 Sub(5,count) (t35->t36), so count<=5 is an EXISTING hidden-verified
assumption — this rebuild is byte-identical, just cheaper. Predicted 8040 -> ~4737 (+~0.52).
"""
import onnx, numpy as np, sys, json, os
from onnx import helper as H, numpy_helper as NH, TensorProto as TP

SRC = "work/best/task169.onnx"; OUT = "/tmp/ng/task169_u8bincount.onnx"
USE_U8 = True  # set False to fall back to f16 bincount
m = onnx.load(SRC); g = m.graph
I = {t.name: NH.to_array(t) for t in g.initializer}

# ---- verify the banked tail structure my rewrite depends on ----
n_t25 = next(nd for nd in g.node if nd.output[0] == "t25")
assert n_t25.op_type == "Mul"                                  # t25 = Mul(t24, t12) = final flood ids
n_scat = next(nd for nd in g.node if nd.output[0] == "t31")
assert n_scat.op_type == "ScatterND" and n_scat.attribute[0].s == b"add"
assert np.array_equal(I["i5"], [100, 1]) and np.array_equal(I["i6"], [100])
assert np.array_equal(I["i7"], [1, 1, 10, 10])
assert I["i8"].dtype == np.uint8 and I["i8"][0] == 5
assert I["i10"].dtype == np.uint8 and np.array_equal(I["i10"].ravel(), np.arange(10))
assert np.array_equal(I["i9"], [0, 0, 0, 0, 0, 0, 20, 20])     # pad reused for [1,1,10,10]->[1,1,30,30]
print("banked tail verified")

# ---- remove every node from t26 onward (the old bincount+recolor+onehot tail) ----
old_tail_outs = {"t26", "t27", "t28", "t30", "t31", "t32", "t33", "t34", "t35", "t36", "t37", "t38", "output"}
keep_nodes = [nd for nd in g.node if nd.output[0] not in old_tail_outs]
del g.node[:]; g.node.extend(keep_nodes)

BT = TP.UINT8 if USE_U8 else TP.FLOAT16
np_bt = np.uint8 if USE_U8 else np.float16

# ---- retype the scatter base i4 [101] -> u8/f16 zeros ----
g.initializer.remove(next(t for t in g.initializer if t.name == "i4"))
g.initializer.append(NH.from_array(np.zeros(101, np_bt), "i4"))
# pad sentinel constant (99, not in palette 0..9)
g.initializer.append(NH.from_array(np.array(99, np.uint8), "cval99"))

# ---- new tail nodes ----
new = [
    H.make_node("Reshape", ["t25", "i5"], ["rt"], name="rt"),               # u8 [100,1]
    H.make_node("Cast", ["rt"], ["t28"], name="t28_cast", to=TP.INT64),     # i64 [100,1] scatter idx
    H.make_node("Reshape", ["t12", "i6"], ["t30"], name="t30"),             # u8 [100] updates (mask)
    H.make_node("ScatterND", ["i4", "t28", "t30"], ["t31"], name="t31", reduction="add"),  # [101]
    H.make_node("Gather", ["t31", "t28"], ["t33"], name="t33", axis=0),     # [100,1] gathered count
    H.make_node("Reshape", ["t33", "i7"], ["t34"], name="t34"),             # [1,1,10,10]
    H.make_node("Sub", ["i8", "t34"], ["t36"], name="t36"),                 # 5 - count  (u8)
    H.make_node("Mul", ["t36", "t12"], ["t37"], name="t37"),                # re-mask color5
    H.make_node("Pad", ["t37", "i9", "cval99"], ["pv"], name="pv"),         # [1,1,30,30] u8
    H.make_node("Equal", ["pv", "i10"], ["output"], name="reonehot"),       # -> bool [1,10,30,30] free
]
if not USE_U8:
    # f16 updates need a f16 mask; insert a Cast(t12 u8 -> f16) feeding t30, and a Cast t34->u8 before Sub
    new[2] = H.make_node("Cast", ["t12"], ["t12f"], name="t12f", to=TP.FLOAT16)
    new.insert(3, H.make_node("Reshape", ["t12f", "i6"], ["t30"], name="t30"))
    # t34 is f16 now; Sub needs u8 -> cast
    new[7] = H.make_node("Cast", ["t34"], ["t34u"], name="t34u", to=TP.UINT8)
    new.insert(8, H.make_node("Sub", ["i8", "t34u"], ["t36"], name="t36"))
g.node.extend(new)

# ---- drop now-unused initializers ----
used = set()
for nd in g.node: used.update(nd.input)
keep = [t for t in g.initializer if t.name in used]
dropped = [t.name for t in g.initializer if t.name not in used]
del g.initializer[:]; g.initializer.extend(keep)
print("dropped inits:", dropped)

# ---- value_info: drop stale entries for changed/removed tensors, declare fresh ----
removed_vi = old_tail_outs | {"rt", "pv", "t12f", "t34u"}
keep_vi = [v for v in g.value_info if v.name not in removed_vi]
del g.value_info[:]; g.value_info.extend(keep_vi)
g.value_info.append(H.make_tensor_value_info("rt", BT if False else TP.UINT8, [100, 1]))
g.value_info.append(H.make_tensor_value_info("t28", TP.INT64, [100, 1]))
g.value_info.append(H.make_tensor_value_info("t30", BT, [100]))
g.value_info.append(H.make_tensor_value_info("t31", BT, [101]))
g.value_info.append(H.make_tensor_value_info("t33", BT, [100, 1]))
g.value_info.append(H.make_tensor_value_info("t34", BT, [1, 1, 10, 10]))
g.value_info.append(H.make_tensor_value_info("t36", TP.UINT8, [1, 1, 10, 10]))
g.value_info.append(H.make_tensor_value_info("t37", TP.UINT8, [1, 1, 10, 10]))
g.value_info.append(H.make_tensor_value_info("pv", TP.UINT8, [1, 1, 30, 30]))
if not USE_U8:
    g.value_info.append(H.make_tensor_value_info("t12f", TP.FLOAT16, [1, 1, 10, 10]))
    g.value_info.append(H.make_tensor_value_info("t34u", TP.UINT8, [1, 1, 10, 10]))
# output stays bool [1,10,30,30]
go = next(o for o in g.output if o.name == "output")
go.type.tensor_type.elem_type = TP.BOOL

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node), "inits", len(g.initializer))

# ---- verify byte-identical 266/266 + cost ----
sys.path.insert(0, "lab"); import scorer as SC; import onnxruntime as ort
task = json.load(open("neurogolf-2026/task169.json"))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
def onehot(grid):
    a = np.array(grid, np.int64); h, w = a.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for c in range(10): x[0, c, :h, :w] = (a[:h, :w] == c)
    return x
right = 0
for ex in exs:
    out = sess.run(None, {"input": onehot(ex["input"])})[0]
    if np.array_equal(out > 0.0, onehot(ex["output"]) > 0.5): right += 1
print("exact %d/%d" % (right, len(exs)))
res = SC.evaluate(m, task, run_examples=True)
print("cost", res.get("cost"), "points", res.get("points"), "ready", res.get("ready"))
