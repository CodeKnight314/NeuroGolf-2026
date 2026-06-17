"""task279: collapse the fat f32 Concat one-hot tail to a u8 value plane.

The banked opset-17 net runs an all-local MaxPool/Where morphology at 16x16,
then ASSEMBLES the output one-hot by Concat of 10 channels — but materializes
ch1_out, ch8_out, ch9 as f32 (1,1,30,30) = 3*3600B and two u8 30x30 pads just
to build a 3-color (1,8,9) one-hot. Input/output use only colors {1,8,9} (no 0),
so channel 0 is always zero (zero_ch).

Collapse: VP = 1*ch1_keep + 8*recolor + 9*ch9  (u8, 16x16, disjoint masks),
Pad 16->30 with 0, Equal(VP, palette) -> output, where palette[0]=99 (sentinel)
so out-of-grid/padded cells (VP=0) match NO channel = all-zero (= the old zero_ch
behavior). Also slice ch9 to 16x16 (grids are <=16) and drop the unused zero_ch
initializer (-900 params). Weights/morphology untouched -> byte-exact.
"""
import json, sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP, numpy_helper

U8, F32, BOOL = TP.UINT8, TP.FLOAT, TP.BOOL
m = onnx.load("work/best/task279.onnx")
g = m.graph
inits = {i.name: i for i in g.initializer}

# 1) slice ch9 to 16x16 instead of 30x30
en = numpy_helper.to_array(inits["en_ch9"]).copy()
en[2] = en[3] = 16
g.initializer.remove(inits["en_ch9"])
g.initializer.append(numpy_helper.from_array(en.astype(np.int64), "en_ch9"))

# 2) drop the fat tail nodes (Concat + the 4 casts/pads feeding it)
DROP = {"ch1_keep_pad_h", "ch8_pad_h", "ch1_out", "ch8_out", "output"}
keep_nodes = [n for n in g.node if n.output[0] not in DROP]

# 3) drop now-unused zero_ch initializer (-900 params)
g.initializer.remove(inits["zero_ch"])

# 4) new constants: scalars 8 and 9 (u8), palette [99,1,2,...,9] (1,10,1,1) u8
g.initializer.append(numpy_helper.from_array(np.uint8(8), "EIGHT_U"))
g.initializer.append(numpy_helper.from_array(np.uint8(9), "NINE_U"))
pal = np.array([99, 1, 2, 3, 4, 5, 6, 7, 8, 9], np.uint8).reshape(1, 10, 1, 1)
g.initializer.append(numpy_helper.from_array(pal, "PALETTE_U"))

# 5) new value-plane tail
newnodes = [
    H.make_node("Cast", ["ch9"], ["ch9_u8"], to=U8),
    H.make_node("Mul", ["recolor_2", "EIGHT_U"], ["m8"]),
    H.make_node("Mul", ["ch9_u8", "NINE_U"], ["m9"]),
    H.make_node("Add", ["ch1_keep_h", "m8"], ["s1"]),
    H.make_node("Add", ["s1", "m9"], ["vp16"]),
    H.make_node("Pad", ["vp16", "pads_to_30", "ZERO_U"], ["vp30"], mode="constant"),
    H.make_node("Equal", ["vp30", "PALETTE_U"], ["output"]),
]

del g.node[:]
g.node.extend(keep_nodes + newnodes)

# 6) value_info: fix ch9 shape, add new tensors, drop removed ones
vi = {v.name: v for v in g.value_info}
for nm in ("ch1_keep_pad_h", "ch8_pad_h", "ch1_out", "ch8_out"):
    if nm in vi:
        g.value_info.remove(vi[nm])
if "ch9" in vi:
    g.value_info.remove(vi["ch9"])
def vinfo(nm, tp, shape):
    g.value_info.append(H.make_tensor_value_info(nm, tp, shape))
vinfo("ch9", F32, (1, 1, 16, 16))
for nm in ("ch9_u8", "m8", "m9", "s1", "vp16"):
    vinfo(nm, U8, (1, 1, 16, 16))
vinfo("vp30", U8, (1, 1, 30, 30))

# graph output was f32 (old Concat); Equal yields bool
g.output[0].type.tensor_type.elem_type = BOOL

onnx.checker.check_model(m)
onnx.save(m, "/tmp/ng/task279_vp.onnx")


def onehot(grid):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(grid); Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task279_vp.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task279.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task279_vp.onnx"), t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
