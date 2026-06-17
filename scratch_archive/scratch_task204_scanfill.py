"""task204: fill hollow-SQUARE-frame interiors (frame color 1) with 2 if
box side EVEN, 7 if ODD; frame kept, background/out-of-grid cleared.
Variable grids 10x10..20x20, palette {0,1}.

CRACK (268/268 numpy): the prior net was PARKED as "CC-hard" because a
naive 4-ray interior test BRIDGES separate rectangles. Fix = point-in-
polygon SCANLINE crossing parity: a 0-cell is interior iff the count of
VERTICAL-EDGE frame cells strictly to its left in that row is ODD. A
vertical-edge cell = frame with frame both above AND below (excludes the
horizontal top/bottom segments). All LOCAL ops, no CC, no flood.
Parity fill: run width W = rightFrameCol - leftFrameCol - 1, fill 7 if W
odd else 2. leftFrameCol/rightFrameCol via a single MaxPool each (large
asymmetric kernel = cumulative max; MaxPool is f16-safe locally, unlike
elementwise Max/Min). Work at 20x20, Pad value-plane to 30, Equal->output.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
F32 = TP.FLOAT
BOOL = TP.BOOL
I64 = TP.INT64
nodes, inits, vinfo = [], [], []
cnt_ = 0
W = 20


def ini(arr, dtype=np.float32, name=None):
    global cnt_
    nm = name or f"i{cnt_}"
    cnt_ += 1
    inits.append(onnx.numpy_helper.from_array(np.asarray(arr, dtype), nm))
    return nm


def n(op, ins, shape, tp=F32, out=None, **attrs):
    global cnt_
    nm = out or f"t{cnt_}"
    cnt_ += 1
    nodes.append(H.make_node(op, ins, [nm], **attrs))
    if nm != "output":
        vinfo.append(H.make_tensor_value_info(nm, tp, shape))
    return nm


# ---- constants ----
s_f = ini([0, 1, 0, 0], np.int64)          # slice frame: ch1, 20x20
e_f = ini([1, 2, W, W], np.int64)
s_b = ini([0, 0, 0, 0], np.int64)          # slice bg: ch0, 20x20
e_b = ini([1, 1, W, W], np.int64)
ax_sl = ini([0, 1, 2, 3], np.int64)
v3k = ini(np.ones((1, 1, 3, 1), np.float16), np.float16)   # vertical 3-sum conv
three = ini(np.float16(3.0), np.float16)
axW = ini([3], np.int64)                    # cumsum axis = W
colp1 = ini(np.arange(1, W + 1, dtype=np.float16).reshape(1, 1, 1, W), np.float16)  # 1..20
c21 = ini((W + 1 - np.arange(W)).astype(np.float16).reshape(1, 1, 1, W), np.float16)  # 21..2
two = ini(np.float16(2.0), np.float16)
five = ini(np.float16(5.0), np.float16)
tw21 = ini(np.float16(21.0), np.float16)
one = ini(np.float16(1.0), np.float16)
c99 = ini(np.float16(99.0), np.float16)
pal = ini(np.arange(0, 10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)
pad30 = ini([0, 0, 0, 0, 0, 0, 30 - W, 30 - W], np.int64)


def oddof(x):
    """parity of a small non-neg f16 int via Mod(x,2) -> 0/1 (one op)."""
    return n("Mod", [x, two], (1, 1, W, W), F16, fmod=1)


# ---- detection ----
Fp = n("Slice", ["input", s_f, e_f, ax_sl], (1, 1, W, W), F32)      # frame f32
B0 = n("Slice", ["input", s_b, e_b, ax_sl], (1, 1, W, W), F32)      # in-grid bg f32
Fph = n("Cast", [Fp], (1, 1, W, W), F16, to=F16)
B0h = n("Cast", [B0], (1, 1, W, W), F16, to=F16)
ingrid = n("Add", [Fph, B0h], (1, 1, W, W), F16)                    # 1 in-grid / 0 out
vsum = n("Conv", [Fph, v3k], (1, 1, W, W), F16, pads=[1, 0, 1, 0])  # vertical 3-sum
vert_b = n("Equal", [vsum, three], (1, 1, W, W), BOOL)
vert = n("Cast", [vert_b], (1, 1, W, W), F16, to=F16)               # vertical-edge cells
lcross = n("CumSum", [vert, axW], (1, 1, W, W), F16, exclusive=1)   # crossings strictly left
odd = oddof(lcross)                                                 # 1 if odd
interior = n("Mul", [B0h, odd], (1, 1, W, W), F16)                  # in-grid bg & odd

# ---- frame columns via MaxPool cumulative-max ----
vcol = n("Mul", [vert, colp1], (1, 1, W, W), F16)                   # frame->col+1 else 0
lfc = n("MaxPool", [vcol], (1, 1, W, W), F16, kernel_shape=[1, W],
        pads=[0, W - 1, 0, 0], strides=[1, 1])                      # = leftFrameCol0idx+1
vcolR = n("Mul", [vert, c21], (1, 1, W, W), F16)                    # frame->21-col else 0
rfcraw = n("MaxPool", [vcolR], (1, 1, W, W), F16, kernel_shape=[1, W],
           pads=[0, 0, 0, W - 1], strides=[1, 1])                   # = 21-rightFrameCol0idx
# run width Wd = rightCol - leftCol - 1 = 21 - rfcraw - lfc
Wd = n("Sub", [n("Sub", [tw21, rfcraw], (1, 1, W, W), F16), lfc], (1, 1, W, W), F16)
par = oddof(Wd)                                                     # 1 if box side odd
fill = n("Add", [n("Mul", [par, five], (1, 1, W, W), F16), two], (1, 1, W, W), F16)  # 7 odd / 2 even

# ---- value plane -> re-onehot ----
oob = n("Sub", [one, ingrid], (1, 1, W, W), F16)                    # 1 out-of-grid
sent = n("Mul", [oob, c99], (1, 1, W, W), F16)                      # 99 out-of-grid
intpart = n("Mul", [interior, fill], (1, 1, W, W), F16)             # 2/7 at interior
VP = n("Sum", [sent, Fph, intpart], (1, 1, W, W), F16)              # one variadic add
VP30 = n("Pad", [VP, pad30, c99], (1, 1, 30, 30), F16, mode="constant")
n("Equal", [VP30, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task204",
    [H.make_tensor_value_info("input", F32, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task204_scanfill.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task204_scanfill.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task204.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            exp = onehot(ex["output"])
            if not ((out.astype(np.float32) > 0.0) == (exp > 0.0)).all():
                bad += 1
                if bad <= 5:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task204_scanfill.onnx"), t, run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
