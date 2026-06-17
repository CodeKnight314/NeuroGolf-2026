"""task293: crossing-bar over/under swap (numpy-verified 267/267).
Grids 5x5..15x15. A horizontal bar (color A, full width) and a
vertical bar (color B, full height) cross. In the input one bar is
"over" (continuous through the crossing); the output fills the
crossing rectangle with the OTHER (under) bar's color, swapping which
bar looks continuous. Everything else unchanged.

Golf vs banked (23931): 15-frame V-plane only (no per-channel crop).
The two bar values = max and 2nd-max in-grid V; horizontal = the one
with the wider COLUMN span. crossing = Hrows x Vcols. under = the
bar NOT present at the crossing in the input. Two Where's.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
F32 = TP.FLOAT
I64 = TP.INT64
BOOL = TP.BOOL
nodes, inits, vinfo = [], [], []
cnt_ = 0
N = 15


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


E15 = ini(np.eye(N, 30, dtype=np.float32))
ar1_10 = ini(np.arange(1, 11, dtype=np.float32))
onex = ini([1.0])
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
oneh = ini(np.float16(1.0), np.float16)
halfh = ini(np.float16(0.5), np.float16)
c15h = ini(np.float16(1.5), np.float16)
zeroh = ini(np.float16(0.0), np.float16)
c14h = ini(np.float16(N - 1.0), np.float16)
iotaR = ini(np.arange(N, dtype=np.float16).reshape(1, 1, N, 1), np.float16)
iotaC = ini(np.arange(N, dtype=np.float16).reshape(1, 1, 1, N), np.float16)
pad30 = ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64)

S1 = (1, 1, N, N)
SS = (1, 1, 1, 1)
SR = (1, 1, N, 1)
SC = (1, 1, 1, N)

V = n("Einsum", [E15, "input", E15, ar1_10, onex], S1,
      equation="ih,bchw,jw,c,x->bxij")
Vh = n("Cast", [V], S1, F16, to=F16)

barb = n("Greater", [Vh, c15h], S1, BOOL)              # bar cells (color>=1)
Vmax = n("ReduceMax", [Vh], SS, F16, axes=[2, 3], keepdims=1)
belowmax = n("Where", [n("And", [barb, n("Less", [Vh, Vmax], S1, BOOL)],
                        S1, BOOL), Vh, zeroh], S1, F16)
Vsec = n("ReduceMax", [belowmax], SS, F16, axes=[2, 3], keepdims=1)  # 2nd color

maskMax = n("Cast", [n("Equal", [Vh, Vmax], S1, BOOL)], S1, F16, to=F16)
maskSec = n("Cast", [n("Equal", [Vh, Vsec], S1, BOOL)], S1, F16, to=F16)


def colspan(maskf):
    colAny = n("ReduceMax", [maskf], SC, F16, axes=[2], keepdims=1)
    cmax = n("ReduceMax", [n("Mul", [colAny, iotaC], SC, F16)], SS, F16,
             axes=[3], keepdims=1)
    cmin = n("Sub", [c14h, n("ReduceMax", [n("Mul", [colAny,
             n("Sub", [c14h, iotaC], SC, F16)], SC, F16)], SS, F16,
             axes=[3], keepdims=1)], SS, F16)
    return n("Sub", [cmax, cmin], SS, F16)


# horizontal bar = the color spanning the wider column extent
spanMax = colspan(maskMax)
spanSec = colspan(maskSec)
hIsMax = n("Greater", [spanMax, spanSec], SS, BOOL)
Hplane = n("Where", [hIsMax, maskMax, maskSec], S1, F16)
Vplane = n("Where", [hIsMax, maskSec, maskMax], S1, F16)
HcolorV = n("Where", [hIsMax, Vmax, Vsec], SS, F16)
VcolorV = n("Where", [hIsMax, Vsec, Vmax], SS, F16)

Hrows = n("ReduceMax", [Hplane], SR, F16, axes=[3], keepdims=1)
Vcols = n("ReduceMax", [Vplane], SC, F16, axes=[2], keepdims=1)
crossing = n("Mul", [Hrows, Vcols], S1, F16)           # H-row & V-col rect

# is the horizontal bar present at the crossing in the input? -> it's over
hAtCross = n("Greater", [n("ReduceSum", [n("Mul", [Hplane, crossing], S1,
             F16), ini([2, 3], np.int64)], SS, F16, keepdims=1), halfh],
             SS, BOOL)
underV = n("Where", [hAtCross, VcolorV, HcolorV], SS, F16)

crossb = n("Greater", [crossing, halfh], S1, BOOL)
VO = n("Where", [crossb, underV, Vh], S1, F16)
VOp = n("Pad", [VO, pad30], (1, 1, 30, 30), F16)
n("Equal", [VOp, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task293",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task293_barcross.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task293_barcross.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task293.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task293_barcross.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()
