"""task196: collapse the 4 fat 10-channel 15x15 planes to a SHIFTED value-plane recolor.

Banked opset-11 net (rectangle-border recolor 1->3): grids <=15x15, FIXED 15x15 crop.
- input_inner = Slice(input)  f32 [1,10,15,15] = 9000B (the killer) + input_inner__h16 4500
- col = Conv(input_inner__h16, Wc=[0,1,1..1]) = BINARY foreground mask (NOT a value plane)
- morphology on col (1-ch masks): n4cnt=Conv(col,cross); bad=(n4>2.5 or n4<1.5); 6x dilation
  flood; not_bad=1-bad6; rect_mask=col*not_bad   <- the HARD logic, kept byte-identical
- delta=rect_mask*delta_c (delta_c=[0,-1,0,1,..]); output_inner=onehot+delta (4500); Pad 15->30

Collapse keeps the morphology and only swaps HEAD (one-hot slice) + TAIL (onehot+delta assembly):
  HEAD: vshift30 = Conv(input, ARANGE[1..10]) f32 [1,1,30,30]=3600  -> value is (color+1) IN-grid,
        and 0 OUT-of-grid (input one-hot is all-zero beyond the true grid).  vshift15 = Slice.
        col = Cast(Greater(vshift15, 1.5), f16)  == identical 0/1 foreground mask (color>=1).
  TAIL: rect_mask in {0,1} fires on foreground rectangle cells (color 1 OR 3, both -> 3 because
        delta_c maps via ch1/ch3); out_vs = vshift + rect_mask*(4 - vshift)  (rect cell -> 4 =
        color 3 in shifted space). Pad 15->30 with 0; Equal(out_vs, palette=[1..10]) -> output.
The SHIFT makes 0 a FREE sentinel: out-of-grid cells (vshift 0, inside the crop AND in the pad)
match no palette entry -> all-zero, exactly like the original one-hot. byte-exact-preserving.
Replaces 22500B of 10-ch planes with 3600+900+~1.4KB.
"""
import json, sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP, numpy_helper

U8, F32, F16, BOOL = TP.UINT8, TP.FLOAT, TP.FLOAT16, TP.BOOL
m = onnx.load("work/best/task196.onnx")
g = m.graph
inits = {i.name: i for i in g.initializer}

# --- drop head + tail nodes (keep all morphology between col and rect_mask) ---
DROP_OUT = {"input_inner", "input_inner__h16", "col", "delta", "output_inner", "output"}
keep_nodes = [nd for nd in g.node if nd.output[0] not in DROP_OUT]

# --- drop now-unused initializers ---
for nm in ("Wc", "delta_c"):
    if nm in inits:
        g.initializer.remove(inits[nm])

# --- new initializers ---
g.initializer.append(numpy_helper.from_array(
    np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1), "ARANGE_1_10"))  # [1..10]
g.initializer.append(numpy_helper.from_array(np.float32(1.5), "ONE_PT5_F32"))
g.initializer.append(numpy_helper.from_array(
    np.array([1, 1, 15, 15], np.int64), "crop_ends_v"))
g.initializer.append(numpy_helper.from_array(np.float16(4.0), "FOUR_F16"))
g.initializer.append(numpy_helper.from_array(
    np.arange(1, 11, dtype=np.uint8).reshape(1, 10, 1, 1), "PALETTE_U"))  # channel c <-> value c+1

# --- new head: shifted value plane -> col (same 0/1 foreground mask the morphology expects) ---
head = [
    H.make_node("Conv", ["input", "ARANGE_1_10"], ["vshift30"],
                kernel_shape=[1, 1], pads=[0, 0, 0, 0]),
    H.make_node("Slice", ["vshift30", "crop_starts", "crop_ends_v", "crop_axes", "crop_steps"],
                ["vshift15"]),
    H.make_node("Greater", ["vshift15", "ONE_PT5_F32"], ["fg_bool"]),  # color>=1 <-> vshift>=2
    H.make_node("Cast", ["fg_bool"], ["col"], to=F16),
]

# --- new tail: shifted value-plane recolor (rect cell -> 4) -> Equal(palette[1..10]) ---
tail = [
    H.make_node("Cast", ["vshift15"], ["vs_h16"], to=F16),
    H.make_node("Sub", ["FOUR_F16", "vs_h16"], ["d4"]),       # 4 - vshift
    H.make_node("Mul", ["rect_mask", "d4"], ["rd"]),          # rect_mask*(4-vshift)
    H.make_node("Add", ["vs_h16", "rd"], ["out_vs"]),         # rect cell -> 4, else vshift
    H.make_node("Cast", ["out_vs"], ["out_vs_u8"], to=U8),
    H.make_node("Pad", ["out_vs_u8", "pad_to_external", "pad_zero_u8"], ["out_vs30"], mode="constant"),
    H.make_node("Equal", ["out_vs30", "PALETTE_U"], ["output"]),
]
g.initializer.append(numpy_helper.from_array(np.uint8(0), "pad_zero_u8"))

del g.node[:]
g.node.extend(head + keep_nodes + tail)

# --- value_info: drop removed, add new ---
vi = {v.name: v for v in g.value_info}
for nm in ("input_inner", "input_inner__h16", "col", "delta", "output_inner"):
    if nm in vi:
        g.value_info.remove(vi[nm])
def vinfo(nm, tp, shape):
    g.value_info.append(H.make_tensor_value_info(nm, tp, shape))
vinfo("vshift30", F32, (1, 1, 30, 30))
vinfo("vshift15", F32, (1, 1, 15, 15))
vinfo("fg_bool", BOOL, (1, 1, 15, 15))
vinfo("col", F16, (1, 1, 15, 15))
vinfo("vs_h16", F16, (1, 1, 15, 15))
vinfo("d4", F16, (1, 1, 15, 15))
vinfo("rd", F16, (1, 1, 15, 15))
vinfo("out_vs", F16, (1, 1, 15, 15))
vinfo("out_vs_u8", U8, (1, 1, 15, 15))
vinfo("out_vs30", U8, (1, 1, 30, 30))

# graph output was f32 (old Pad); Equal yields bool
g.output[0].type.tensor_type.elem_type = BOOL

onnx.checker.check_model(m)
onnx.save(m, "/tmp/ng/task196_vp.onnx")


def onehot(grid):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(grid); Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task196_vp.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task196.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            exp = onehot(ex["output"])
            if not (((out.astype(np.float32) > 0.0) == (exp > 0.0)).all()):
                bad += 1
                if bad <= 5:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task196_vp.onnx"), t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
