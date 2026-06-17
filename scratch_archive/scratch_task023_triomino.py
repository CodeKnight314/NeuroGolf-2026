"""task023: exact-cover decomposition of a 5-shape into 2x2 squares
(-> color 8) and 1x3/3x1 triominoes (-> color 2); unique cover found
by unit propagation (numpy-verified 266/266, max 5 rounds; build uses
6 for hidden margin). Semantics = banked 298-node CA.

Golf vs banked (60139): all three piece types live as CHANNELS of one
(3,1,3,3) kernel — candidate detection is a single Conv with
per-channel bias [-3.5,-2.5,-2.5] + Greater(0); coverage scatter is a
single ConvTranspose (3,1,3,3) (channel-summing); per-round all-f16
arithmetic (Clip/Mul/Sub) instead of banked's per-type triplicated
conv pyramids. 9x11 frame, V1-domain assembly (ing + 2*five + 6*sq),
Pad to 30, pal-Equal.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
F32 = TP.FLOAT
BOOL = TP.BOOL
nodes, inits, vinfo = [], [], []
cnt_ = 0
HH, WW = 9, 11
ROUNDS = 6


def ini(arr, dtype=np.float32, name=None):
    global cnt_
    nm = name or f"i{cnt_}"
    cnt_ += 1
    inits.append(onnx.numpy_helper.from_array(np.asarray(arr, dtype), nm))
    return nm


def n(op, ins, shape, tp=TP.FLOAT, out=None, **attrs):
    global cnt_
    nm = out or f"t{cnt_}"
    cnt_ += 1
    nodes.append(H.make_node(op, ins, [nm], **attrs))
    if nm != "output":
        vinfo.append(H.make_tensor_value_info(nm, tp, shape))
    return nm


W3 = np.zeros((3, 1, 3, 3), np.float16)
W3[0, 0, :2, :2] = 1            # 2x2 square
W3[1, 0, 0, :3] = 1             # 1x3 horizontal
W3[2, 0, :3, 0] = 1             # 3x1 vertical
w3 = ini(W3, np.float16)
bias = ini([-3.5, -2.5, -2.5], np.float16)
sq22 = ini(np.ones((1, 1, 2, 2), np.float16), np.float16)
zeroh = ini(np.float16(0.0), np.float16)
oneh = ini(np.float16(1.0), np.float16)
twoh = ini(np.float16(2.0), np.float16)
sixh = ini(np.float16(6.0), np.float16)
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
s5 = ini([0, 5, 0, 0], np.int64)
e5 = ini([1, 6, HH, WW], np.int64)
s0 = ini([0, 0, 0, 0], np.int64)
e0 = ini([1, 1, HH, WW], np.int64)
ax4 = ini([0, 1, 2, 3], np.int64)
pad30 = ini([0, 0, 0, 0, 0, 0, 30 - HH, 30 - WW], np.int64)

S3 = (1, 3, HH, WW)
S1 = (1, 1, HH, WW)

five_f = n("Slice", ["input", s5, e5, ax4], S1, F32)
five = n("Cast", [five_f], S1, F16, to=F16)
ch0_f = n("Slice", ["input", s0, e0, ax4], S1, F32)
ch0 = n("Cast", [ch0_f], S1, F16, to=F16)

craw = n("Conv", [five, w3, bias], S3, F16, pads=[0, 0, 2, 2])
candb = n("Greater", [craw, zeroh], S3, BOOL)
live = n("Cast", [candb], S3, F16, to=F16)

totasg = None
for r in range(ROUNDS):
    cnt = n("ConvTranspose", [live, w3], S1, F16, pads=[0, 0, 2, 2])
    unit = n("Cast", [n("Equal", [cnt, oneh], S1, BOOL)], S1, F16,
             to=F16)
    touch = n("Conv", [unit, w3], S3, F16, pads=[0, 0, 2, 2])
    asg = n("Min", [live, touch], S3, F16)
    totasg = asg if totasg is None else n("Max", [totasg, asg], S3, F16)
    if r < ROUNDS - 1:
        ncov = n("ConvTranspose", [asg, w3], S1, F16, pads=[0, 0, 2, 2])
        over = n("Conv", [ncov, w3], S3, F16, pads=[0, 0, 2, 2])
        dead = n("Min", [live, over], S3, F16)
        live = n("Sub", [live, dead], S3, F16)

sqa_f = n("Slice", [totasg, s0, e0, ax4], S1, F16)
sqcl = n("ConvTranspose", [sqa_f, sq22], S1, F16, pads=[0, 0, 1, 1])

ing = n("Add", [ch0, five], S1, F16)
v5 = n("Mul", [five, twoh], S1, F16)
v8 = n("Mul", [sqcl, sixh], S1, F16)
val = n("Add", [n("Add", [ing, v5], S1, F16), v8], S1, F16)
VO = n("Pad", [val, pad30], (1, 1, 30, 30), F16)
n("Equal", [VO, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task023",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task023_triomino.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task023_triomino.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task023.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 5:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task023_triomino.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()
