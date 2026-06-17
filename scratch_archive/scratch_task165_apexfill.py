"""task165: apex-pattern fill (semantics = banked 26-node model,
re-plumbed): detect the 9-one 3x7 arch pattern on the fg mask
(threshold 8.5 after row-1 slice alignment); the apex cell's color =
shape color; noise color = (sum of present color values) - shape
color; fill = W_shift projection of the apex, smeared 17 rows down
(MaxPool 18x1), gated by fg-column triggers; repaint fill cells with
the noise color.

Golf vs banked (66654): 20x20 frame (all grids 20x20), V-plane +
scalar color values (no one-hot broadcasts, no u8 Where on
(1,10,30,30)), static in-grid mask drops out (it WAS the 20x20
region), pal-Equal assembly. Banked's row slices only dropped
out-of-grid rows; replicated with pads+post-slice (verified: apex
rows 18-19 never influence in-grid fill output).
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
N = 20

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


E20 = ini(np.eye(N, 30, dtype=np.float32))
arange10 = ini(np.arange(10, dtype=np.float32))
onex = ini([1.0])
halfh = ini(np.float16(0.5), np.float16)
c85 = ini(np.float16(8.5), np.float16)
zeroh = ini(np.float16(0.0), np.float16)
oneh = ini(np.float16(1.0), np.float16)
arangef = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
zerof = ini(np.float32(0.0))
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
WSHAPE = np.array([[0, 0, 1, 1, 1, 0, 0],
                   [0, 1, 1, 0, 1, 1, 0],
                   [1, 0, 0, 0, 0, 0, 1]], np.float16)
WSHIFT = np.array([[1, 0, 0, 0, 0, 0, 1],
                   [0, 1, 1, 0, 1, 1, 0],
                   [0, 0, 0, 1, 0, 0, 0]], np.float16)
wshape = ini(WSHAPE.reshape(1, 1, 3, 7), np.float16)
wshift = ini(WSHIFT.reshape(1, 1, 3, 7), np.float16)
sl1 = ini([1], np.int64)
sl20 = ini([20], np.int64)
sl0 = ini([0], np.int64)
ax2 = ini([2], np.int64)
ax23 = ini([2, 3], np.int64)
ax1 = ini([1], np.int64)
padout = ini([0, 0, 0, 0, 0, 0, 10, 10], np.int64)

V = n("Einsum", [E20, "input", E20, arange10, onex], (1, 1, N, N),
      equation="ih,bchw,jw,c,x->bxij")
Vh = n("Cast", [V], (1, 1, N, N), F16, to=F16)
nb = n("Greater", [Vh, halfh], (1, 1, N, N), BOOL)
nb16 = n("Cast", [nb], (1, 1, N, N), F16, to=F16)

nbs = n("Slice", [nb16, sl1, sl20, ax2], (1, 1, N - 1, N), F16)
cs = n("Conv", [nbs, wshape], (1, 1, N, N), F16,
       pads=[0, 3, 3, 3])
apexb = n("Greater", [cs, c85], (1, 1, N, N), BOOL)
apex16 = n("Cast", [apexb], (1, 1, N, N), F16, to=F16)

shapeval = n("ReduceMax", [n("Mul", [Vh, apex16], (1, 1, N, N), F16)],
             (), F16, keepdims=0)
counts = n("ReduceSum", ["input", ax23], (1, 10, 1, 1), F32,
           keepdims=1)
pres = n("Cast", [n("Greater", [counts, zerof], (1, 10, 1, 1), BOOL)],
         (1, 10, 1, 1), F32, to=F32)
psum = n("ReduceSum", [n("Mul", [pres, arangef], (1, 10, 1, 1), F32),
                       ax1], (1, 1, 1, 1), F32, keepdims=1)
psumh = n("Cast", [psum], (1, 1, 1, 1), F16, to=F16)
noiseh = n("Sub", [psumh, shapeval], (1, 1, 1, 1), F16)

sc = n("Conv", [apex16, wshift], (1, 1, N + 2, N), F16,
       pads=[4, 3, 0, 3])
scs = n("Slice", [sc, sl0, sl20, ax2], (1, 1, N, N), F16)
fill = n("MaxPool", [scs], (1, 1, N, N), F16, kernel_shape=[18, 1],
         pads=[17, 0, 0, 0])
fnb = n("Mul", [fill, nb16], (1, 1, N, N), F16)
ctrig = n("ReduceMax", [fnb], (1, 1, 1, N), F16, axes=[2], keepdims=1)
fb = n("Greater", [fill, zeroh], (1, 1, N, N), BOOL)
cb = n("Greater", [ctrig, zeroh], (1, 1, 1, N), BOOL)
fillb = n("And", [fb, cb], (1, 1, N, N), BOOL)

V2 = n("Where", [fillb, noiseh, Vh], (1, 1, N, N), F16)
V3 = n("Add", [V2, oneh], (1, 1, N, N), F16)
Vp = n("Pad", [V3, padout], (1, 1, 30, 30), F16)
n("Equal", [Vp, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task165",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task165_apexfill.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task165_apexfill.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task165.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task165_apexfill.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()
