"""task24 FULL u8-demote of the set-algebra chain (5973 -> ~4323, +0.32).
The net is pure 0/1 mask algebra: 4 ReduceMax(one-hot input) -> {0,1} occupancy planes (f32,
free-input readers => stay f32), Cast->f16, then Slice/Add/Sub/Mul/Concat set ops, output =
Mul(R,C) (free). range_probe: every f16 plane is 0/1 integer => u8-safe IN DATA.

The ONE underflow trap: not_bg = Sub(one, bg_plus_g) where bg_plus_g = Add(blue_row, green_row)
can be 2 (a row with BOTH blue and green) -> not_bg = -1. In f16 that -1 makes output<=0 (not
lit); naive u8 Sub would WRAP 1-2 to 255 (lit) -> DIFFERENT function on a hidden both-colors row.
range_probe shows bg<=1 in all local data, but to be byte-identical on ALL inputs we REWRITE
not_bg = Equal(bg_plus_g, 0) (=="neither blue nor green"): identical to f16 at bg in {0,1}, and at
bg=2 gives 0 -> output not lit, matching f16's -1 -> not lit. Truly function-preserving.
not_red = Sub(one, red_col) is kept (red_col<=1, no underflow). The 4 ReduceMax Casts flip
f16->u8; every downstream f16 plane is retyped u8. Byte-exact gate is the safety net."""
import onnx, numpy as np, sys, os, json
from onnx import TensorProto as TP, numpy_helper as nh, helper

SRC = "work/best/task024.onnx"
OUT = "/tmp/ng/task024_u8.onnx"
os.makedirs("/tmp/ng", exist_ok=True)
m = onnx.load(SRC); g = m.graph
# opset 10 Mul/Add/Sub do NOT accept uint8 (added in opset 14). Bump to 14 (grader-accepted;
# Slice-as-inputs + ReduceMax-axes-attribute signatures are unchanged across 10->14).
del m.opset_import[:]
m.opset_import.append(helper.make_opsetid("", 14))
nodes = {nd.output[0]: nd for nd in g.node}
vi = {v.name: v for v in g.value_info}

def set_cast(out_name, to):
    nd = nodes[out_name]; assert nd.op_type == "Cast", (out_name, nd.op_type)
    for a in nd.attribute:
        if a.name == "to": a.i = to
def set_vi(name, et): vi[name].type.tensor_type.elem_type = et

# 1) the 4 ReduceMax-output Casts: f16 -> u8
for nm in ("all_row_h16", "all_col_h16", "row_occ_h16", "col_occ_h16"):
    set_cast(nm, TP.UINT8); set_vi(nm, TP.UINT8)

# 2) mint u8 consts
g.initializer.append(nh.from_array(np.array([1], np.uint8), "one_u8"))
g.initializer.append(nh.from_array(np.array([0], np.uint8), "zero_u8"))

# 3) not_red = Sub(one, red_col) -> repoint one -> one_u8 (safe, red_col<=1)
nodes["not_red"].input[:] = ["one_u8" if x == "one" else x for x in nodes["not_red"].input]

# 4) REWRITE not_bg: Sub(one, bg_plus_g) -> Equal(bg_plus_g, zero_u8) + Cast(bool->u8)
sub_idx = next(i for i, nd in enumerate(g.node) if nd.output and nd.output[0] == "not_bg")
del g.node[sub_idx]
eq = helper.make_node("Equal", ["bg_plus_g", "zero_u8"], ["not_bg_bool"])
cz = helper.make_node("Cast", ["not_bg_bool"], ["not_bg"], to=TP.UINT8)
g.node.insert(sub_idx, eq); g.node.insert(sub_idx + 1, cz)
g.value_info.append(helper.make_tensor_value_info("not_bg_bool", TP.BOOL, [1, 1, 30, 1]))

# 5) retype every remaining f16 plane -> u8
for nm in ("blue_row", "green_row", "red_col", "bg_plus_g", "not_bg", "not_bg_masked",
           "blue_masked", "green_masked", "not_red", "not_red_masked", "red_masked",
           "R", "C", "zero_row", "zero_col"):
    set_vi(nm, TP.UINT8)

# 6) drop the now-unused f16 'one'
for t in [t for t in g.initializer if t.name == "one"]:
    g.initializer.remove(t)

# 7) output = Mul(R,C) now infers u8 -> update the graph output decl (output is free; >0.0
#    thresholds u8 0/1 identically to f16 0/1)
for o in g.output:
    if o.name == "output":
        o.type.tensor_type.elem_type = TP.UINT8

onnx.save(m, OUT); print("saved", OUT)

# --- verify over ALL examples ---
task = json.load(open("neurogolf-2026/task024.json"))
import onnxruntime as ort
try:
    sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
except Exception as e:
    print("SESSION FAIL:", e); sys.exit(0)
def onehot(grid):
    a = np.array(grid, np.int64); H, W = a.shape
    t = np.zeros((1, 10, 30, 30), np.float32)
    for c in range(10): t[0, c, :H, :W] = (a == c)
    return t
ok = tot = 0; firstbad = None
for split in ("train", "test", "arc-gen"):
    for ex in task.get(split, []):
        tot += 1
        try:
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
        except Exception as e:
            print(f"RUN FAIL @{split}#{tot}:", e); sys.exit(0)
        exp = np.array(ex["output"], np.int64); H, W = exp.shape
        eo = np.zeros((1, 10, 30, 30), bool)
        for c in range(10): eo[0, c, :H, :W] = (exp == c)
        if np.array_equal(out > 0.0, eo): ok += 1
        elif firstbad is None: firstbad = f"{split}#{tot}"
print(f"exact {ok}/{tot} firstbad={firstbad}")
sys.path.insert(0, "lab"); import scorer
r = scorer.evaluate(onnx.load(OUT), task, run_examples=True)
print("cost", r.get("cost"), "pts", r.get("points"), "ready", r.get("ready"), "err", r.get("error"))
