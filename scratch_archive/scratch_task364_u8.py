"""task364 u8 DTYPE GOLF (was 51856): the flood + decode chain carries only
small exact ints {0,1,2,6,10} and the row/col out-of-grid sentinel 100/200
(max V2 = 6+100+100 = 206 < 256), so cast the whole flood loop (12 planes) +
V/V1/V2 from f16 -> u8 (880B -> 440B each, ~6.6K). Morphology byte-identical.

The Conv-detection head (mask, NV/NH, 7-ch pair Convs) stays f16 (Conv I/O is
float). The seed-combine Max(turn,6*pair,10*branch) ALSO stays f16 because ORT
has NO uint8 elementwise Max kernel (probed NOT_IMPLEMENTED); we Cast(s)->u8 at
the f16->u8 boundary and use a u8 tree-mask M8 for the flood Mul. ORT u8 kernels
confirmed (probe): MaxPool/Mul/Add/Equal/GreaterOrEqual/Cast/Gather/Pad.

Rule unchanged from scratch_task364_topology.py: L->1, T->2, Z->6.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
BOOL = TP.BOOL
U8 = TP.UINT8
I32 = TP.INT32
nodes, inits, vinfo = [], [], []
cnt = 0


def ini(arr, dtype=np.float32, name=None):
    global cnt
    nm = name or f"i{cnt}"
    cnt += 1
    inits.append(onnx.numpy_helper.from_array(np.asarray(arr, dtype), nm))
    return nm


def n(op, ins, shape, tp=TP.FLOAT, out=None, **attrs):
    global cnt
    nm = out or f"t{cnt}"
    cnt += 1
    nodes.append(H.make_node(op, ins, [nm], **attrs))
    if nm != "output":
        vinfo.append(H.make_tensor_value_info(nm, tp, shape))
    return nm


HH, WW = 20, 22
ax23 = ini([2, 3], np.int64)
ax123 = ini([1, 2, 3], np.int64)
s3 = ini([3, 0, 0], np.int64); e3 = ini([4, HH, WW], np.int64)
kv = ini(np.array([[1], [0], [1]], np.float16).reshape(1, 1, 3, 1), np.float16)
kh = ini(np.array([1, 0, 1], np.float16).reshape(1, 1, 1, 3), np.float16)
chalf = ini([0.5], np.float16)
c25h = ini([2.5], np.float16)
iR = ini(np.arange(HH, dtype=np.float16).reshape(1, 1, HH, 1), np.float16)
iC = ini(np.arange(WW, dtype=np.float16).reshape(1, 1, 1, WW), np.float16)
padsb = ini([0, 0, 0, 0, 0, 0, 30 - HH, 30 - WW], np.int64)

# --- Conv detection head: unchanged, all f16 ---
M32 = n("Slice", ["input", s3, e3, ax123], (1, 1, HH, WW))
Mh = n("Cast", [M32], (1, 1, HH, WW), F16, to=F16)
Mb = n("Greater", [Mh, chalf], (1, 1, HH, WW), BOOL)
NV = n("Conv", [Mh, kv], (1, 1, HH, WW), F16, pads=[1, 0, 1, 0])
NH = n("Conv", [Mh, kh], (1, 1, HH, WW), F16, pads=[0, 1, 0, 1])
deg = n("Add", [NV, NH], (1, 1, HH, WW), F16)
nvnh = n("Mul", [NV, NH], (1, 1, HH, WW), F16)
t1b = n("Equal", [nvnh, ini([1.0], np.float16)], (1, 1, HH, WW), BOOL)
turnb = n("And", [t1b, Mb], (1, 1, HH, WW), BOOL)
turnf = n("Cast", [turnb], (1, 1, HH, WW), F16, to=F16)  # feeds Conv -> f16
brb = n("And", [n("Greater", [deg, c25h], (1, 1, HH, WW), BOOL), Mb],
        (1, 1, HH, WW), BOOL)
brf = n("Cast", [brb], (1, 1, HH, WW), F16, to=F16)

# Z witness: middle-segment end cells via two-sided pair Conv (f16, Conv I/O)
WD = np.zeros((7, 2, 1, 9), np.float16)
BD = np.zeros((7,), np.float16)
ch = 0
for dd in range(2, 6):
    for j in ({1} if dd == 2 else {1, dd - 1}):
        WD[ch, 0, 0, 4 - j] = 8
        WD[ch, 0, 0, 4 - j + dd] = 8
        for o in range(-j + 1, dd - j):
            WD[ch, 1, 0, 4 + o] = 1
        BD[ch] = -(16 + dd - 1)
        ch += 1
WDh = ini(WD, np.float16)
WDv = ini(WD.reshape(7, 2, 9, 1).copy(), np.float16)
BDi = ini(BD, np.float16)
cnh = ini([-0.5], np.float16)
c6h = ini([6.0], np.float16)
c10h = ini([10.0], np.float16)

stack = n("Concat", [turnf, Mh], (1, 2, HH, WW), F16, axis=1)
sH = n("Conv", [stack, WDh, BDi], (1, 7, HH, WW), F16, pads=[0, 4, 0, 4])
mH = n("ReduceMax", [sH], (1, 1, HH, WW), F16, axes=[1], keepdims=1)
sV = n("Conv", [stack, WDv, BDi], (1, 7, HH, WW), F16, pads=[4, 0, 4, 0])
mV = n("ReduceMax", [sV], (1, 1, HH, WW), F16, axes=[1], keepdims=1)
mx = n("Max", [mH, mV], (1, 1, HH, WW), F16)  # float Max OK
pairb = n("GreaterOrEqual", [mx, cnh], (1, 1, HH, WW), BOOL)
pairf = n("Cast", [pairb], (1, 1, HH, WW), F16, to=F16)

# seed combine: stays f16 (u8 elementwise Max has NO ort kernel)
m6 = n("Mul", [pairf, c6h], (1, 1, HH, WW), F16)
m10 = n("Mul", [brf, c10h], (1, 1, HH, WW), F16)
s_f16 = n("Max", [n("Max", [turnf, m6], (1, 1, HH, WW), F16), m10],
          (1, 1, HH, WW), F16)

# --- f16 -> u8 boundary: cast seeds + build a u8 tree-mask ---
M8 = n("Cast", [Mb], (1, 1, HH, WW), U8, to=U8)       # u8 {0,1} flood mask
s = n("Cast", [s_f16], (1, 1, HH, WW), U8, to=U8)     # seeds {0,1,6,10} u8

# --- flood loop in u8 (MaxPool + masked Mul), values stay in {0,1,6,10} ---
for _ in range(6):
    d = n("MaxPool", [s], (1, 1, HH, WW), U8, kernel_shape=[3, 3],
          pads=[1, 1, 1, 1])
    s = n("Mul", [d, M8], (1, 1, HH, WW), U8)

# --- decode in u8 ---
lut = ini(np.array([0, 1, 0, 0, 0, 0, 6, 0, 0, 0, 2], np.uint8), np.uint8)
pal = ini(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), np.uint8)
c100u = ini([100], np.uint8)

sidx = n("Cast", [s], (1, 1, HH, WW), I32, to=I32)
V = n("Gather", [lut, sidx], (1, 1, HH, WW), U8, axis=0)

rocc = n("ReduceMax", ["input"], (1, 1, 30, 1), axes=[1, 3], keepdims=1)
cocc = n("ReduceMax", ["input"], (1, 1, 1, 30), axes=[1, 2], keepdims=1)
Hn = n("ReduceSum", [rocc, ax23], (1, 1, 1, 1), keepdims=1)
Wn = n("ReduceSum", [cocc, ax23], (1, 1, 1, 1), keepdims=1)
Hh2 = n("Cast", [Hn], (1, 1, 1, 1), F16, to=F16)
Wh2 = n("Cast", [Wn], (1, 1, 1, 1), F16, to=F16)
rgb = n("GreaterOrEqual", [iR, Hh2], (1, 1, HH, 1), BOOL)
rgf = n("Cast", [rgb], (1, 1, HH, 1), U8, to=U8)
rg100 = n("Mul", [rgf, c100u], (1, 1, HH, 1), U8)
cgb = n("GreaterOrEqual", [iC, Wh2], (1, 1, 1, WW), BOOL)
cgf = n("Cast", [cgb], (1, 1, 1, WW), U8, to=U8)
cg100 = n("Mul", [cgf, c100u], (1, 1, 1, WW), U8)
V1 = n("Add", [V, rg100], (1, 1, HH, WW), U8)
V2 = n("Add", [V1, cg100], (1, 1, HH, WW), U8)
eq = n("Equal", [V2, pal], (1, 10, HH, WW), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task364",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task364_u8.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task364_u8.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task364.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task364_u8.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
