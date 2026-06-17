"""task330: collapse the f32 Concat one-hot tail to a u8 value plane.

Banked opset-17 net: input is only {0,5} on a FIXED 10x10 grid; color-5 cells are
component-labeled (5-step MaxPool flood) + size-histogrammed; size-6 components ->
output color 2, other color-5 -> color 1, background color 0 stays 0. The net then
ASSEMBLES the one-hot by Concat(ch0, ch1_30, ch2_30, ZERO30*7), materializing THREE
f32 (1,1,30,30) planes (ch0 passthrough 3600 + two Pad-to-30 of 10x10 = 3600 ea =
10800B) + a ZERO30 f32 const (900 params).

Collapse: vp10 = 1*ch1_10 + 2*ch2_10 (u8, 10x10), Pad 10->30 with SENTINEL 99,
Equal(vp30, palette[0..9]) -> output. Background (in-grid color 0) is vp=0 -> palette[0]=0
-> channel 0 (= the old ch0 passthrough, since input is only {0,5} so color0==background).
Out-of-grid padded cells are vp=99 -> match NO channel -> all-zero. Drops all 3 f32 planes,
the ch0 slice, the Concat, and the unused ZERO30 const. Labeling untouched -> byte-exact.
"""
import json, sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP, numpy_helper

U8, F32, BOOL = TP.UINT8, TP.FLOAT, TP.BOOL
m = onnx.load("work/best/task330.onnx")
g = m.graph
inits = {i.name: i for i in g.initializer}

# drop the fat assembly tail: ch0 slice, two f32 pads, the Concat
DROP = {"ch0", "ch1_30", "ch2_30", "output"}
keep_nodes = [n for n in g.node if n.output[0] not in DROP]

# drop now-unused initializers (ZERO30 f32 1x1x30x30 = -900 params; ch0 slice consts)
for nm in ("ZERO30", "START_CH0_30", "END_CH0_30"):
    if nm in inits:
        g.initializer.remove(inits[nm])

# new constants
g.initializer.append(numpy_helper.from_array(np.float32(2.0), "TWO_F"))
g.initializer.append(numpy_helper.from_array(np.uint8(99), "SENT99"))
pal = np.arange(0, 10, dtype=np.uint8).reshape(1, 10, 1, 1)
g.initializer.append(numpy_helper.from_array(pal, "PALETTE_U"))

# value-plane tail (ch1_10 / ch2_10 are f32 0/1 masks, disjoint)
PAD = "PAD_TO30"  # existing [0,0,0,0,0,0,20,20]
newnodes = [
    H.make_node("Mul", ["ch2_10", "TWO_F"], ["m2"]),
    H.make_node("Add", ["ch1_10", "m2"], ["vp10f"]),
    H.make_node("Cast", ["vp10f"], ["vp10"], to=U8),
    H.make_node("Pad", ["vp10", PAD, "SENT99"], ["vp30"], mode="constant"),
    H.make_node("Equal", ["vp30", "PALETTE_U"], ["output"]),
]

del g.node[:]
g.node.extend(keep_nodes + newnodes)

# value_info: drop removed, add new
vi = {v.name: v for v in g.value_info}
for nm in ("ch0", "ch1_30", "ch2_30"):
    if nm in vi:
        g.value_info.remove(vi[nm])
def vinfo(nm, tp, shape):
    g.value_info.append(H.make_tensor_value_info(nm, tp, shape))
vinfo("m2", F32, (1, 1, 10, 10))
vinfo("vp10f", F32, (1, 1, 10, 10))
vinfo("vp10", U8, (1, 1, 10, 10))
vinfo("vp30", U8, (1, 1, 30, 30))

# graph output was f32 (Concat); Equal yields bool
g.output[0].type.tensor_type.elem_type = BOOL

onnx.checker.check_model(m)
onnx.save(m, "/tmp/ng/task330_vp.onnx")


def onehot(grid):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(grid); Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task330_vp.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task330.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task330_vp.onnx"), t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
