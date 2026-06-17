"""task365 v2: pick the rect with most 2s; output = its crop.

Integral-image redesign (handoff in work/notes/task365.md):
- P (11,11) prefix-sum of 2s via ONE einsum "ih,bchw,jw,c->ij" with the
  tril selector L (11,30) used TWICE; rect 2-count = 4 corner reads
  combined by a sign-matrix einsum.
- occ (1,1,10,10) einsum (a 5th size-1 operand emits the extra axis);
  tl corners via a 2x2 Conv (occ - up - left > 0.5); <=3 slots via TopK
  on the position-weighted corner plane (task264 pattern).
- per-slot h/w from run boundaries: nextzero right/down = -runningmax
  (asymmetric-pad MaxPool of Where(occ,-100,-iota)), gathered per slot.
  br corners are NOT paired with tl corners (raster order mismatch).
- finish: V10 value-plane einsum -> f16 Pad (16,16) -> dynamic Slice
  (7,7) -> h/w NaN row/col sentinels -> Equal(chiota) -> free bool-Pad.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
I32 = TP.INT32
I64 = TP.INT64
BOOL = TP.BOOL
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


# selectors
E10 = ini(np.eye(10, 30, dtype=np.float32))                      # 300
Lm = np.zeros((11, 30), np.float32)
for i in range(11):
    Lm[i, :i] = 1.0
L = ini(Lm)                                                      # 330
e2 = ini(np.eye(10, dtype=np.float32)[2])
nz10 = ini([0.0] + [1.0] * 9)
onef = ini([1.0])
chio = ini(np.arange(10, dtype=np.float32))
chioh = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1),
            np.float16)
k22 = ini(np.array([[0, -1], [-1, 1]], np.float16).reshape(1, 1, 2, 2),
          np.float16)
wvec = ini(100.0 - np.arange(100, dtype=np.float16), np.float16)
negC = ini(-np.arange(10, dtype=np.float16).reshape(1, 1, 1, 10),
           np.float16)
negR = ini(-np.arange(10, dtype=np.float16).reshape(1, 1, 10, 1),
           np.float16)
iota7c = ini(np.arange(7, dtype=np.float32).reshape(7, 1))
iota7r = ini(np.arange(7, dtype=np.float32).reshape(1, 7))
S22 = ini(np.array([[1, -1], [-1, 1]], np.float32))
K3 = ini([3], np.int64)
halfh = ini([0.5], np.float16)
cm100h = ini([-100.0], np.float16)
c10 = ini([10.0])
cpt1 = ini([0.1])
c7 = ini([7.0])
nanh = ini([np.nan], np.float16)
sh100 = ini([100], np.int64)
sh3 = ini([3], np.int64)
sh31 = ini([3, 1], np.int64)
sh1131 = ini([1, 1, 3, 1], np.int64)
sh232 = ini([2, 3, 2], np.int64)
pads4 = ini([0, 0, 6, 6], np.int64)
padsO = ini([0, 0, 0, 0, 0, 0, 23, 23], np.int64)

# occupancy plane + tl-corner detection (f16 block — MaxPool/TopK f16 OK)
occ4 = n("Einsum", [E10, "input", E10, nz10, onef], (1, 1, 10, 10),
         equation="ih,bchw,jw,c,x->bxij")
occh = n("Cast", [occ4], (1, 1, 10, 10), F16, to=F16)
y = n("Conv", [occh, k22], (1, 1, 10, 10), F16, pads=[1, 1, 0, 0])
yflat = n("Reshape", [y, sh100], (100,), F16)
ysc = n("Mul", [yflat, wvec], (100,), F16)
nodes.append(H.make_node("TopK", [ysc, K3], ["vals", "idx"],
                         axis=0, largest=1, sorted=1))
vinfo.append(H.make_tensor_value_info("vals", F16, (3,)))
vinfo.append(H.make_tensor_value_info("idx", I64, (3,)))

# run boundaries: nextzero right/down via asymmetric-pad MaxPool
occb = n("Greater", [occh, halfh], (1, 1, 10, 10), BOOL)
zneg = n("Where", [occb, cm100h, negC], (1, 1, 10, 10), F16)
rmh = n("MaxPool", [zneg], (1, 1, 10, 10), F16, kernel_shape=[1, 10],
        pads=[0, 0, 0, 9])
znegv = n("Where", [occb, cm100h, negR], (1, 1, 10, 10), F16)
rmv = n("MaxPool", [znegv], (1, 1, 10, 10), F16, kernel_shape=[10, 1],
        pads=[0, 0, 9, 0])

# slot coords
idxf = n("Cast", ["idx"], (3,), to=TP.FLOAT)
r0f = n("Floor", [n("Mul", [idxf, cpt1], (3,))], (3,))
c0f = n("Sub", [idxf, n("Mul", [r0f, c10], (3,))], (3,))
validb = n("Greater", ["vals", halfh], (3,), BOOL)
validf = n("Cast", [validb], (3,), to=TP.FLOAT)

r0i = n("Cast", [r0f], (3,), I32, to=I32)
c04 = n("Reshape", [c0f, sh1131], (1, 1, 3, 1))
c0i4 = n("Cast", [c04], (1, 1, 3, 1), I32, to=I32)

gh1 = n("Gather", [rmh, r0i], (1, 1, 3, 10), F16, axis=2)
gh2 = n("GatherElements", [gh1, c0i4], (1, 1, 3, 1), F16, axis=3)
e1n = n("Cast", [n("Reshape", [gh2, sh3], (3,), F16)], (3,), to=TP.FLOAT)
e13 = n("Min", [n("Neg", [e1n], (3,)), c10], (3,))      # c1+1 per slot
gv1 = n("Gather", [rmv, r0i], (1, 1, 3, 10), F16, axis=2)
gv2 = n("GatherElements", [gv1, c0i4], (1, 1, 3, 1), F16, axis=3)
e2n = n("Cast", [n("Reshape", [gv2, sh3], (3,), F16)], (3,), to=TP.FLOAT)
e2v = n("Min", [n("Neg", [e2n], (3,)), c10], (3,))      # r1+1 per slot

# integral image of 2s + 4-corner box counts
P = n("Einsum", [L, "input", L, e2], (11, 11),
      equation="ih,bchw,jw,c->ij")
rows6f = n("Concat", [r0f, e2v], (6,), axis=0)
rows6i = n("Cast", [rows6f], (6,), I32, to=I32)
P6 = n("Gather", [P, rows6i], (6, 11), axis=0)
c0r2 = n("Reshape", [c0f, sh31], (3, 1))
e1r2 = n("Reshape", [e13, sh31], (3, 1))
ce = n("Concat", [c0r2, e1r2], (3, 2), axis=1)
cols6 = n("Concat", [ce, ce], (6, 2), axis=0)
cols6i = n("Cast", [cols6], (6, 2), I32, to=I32)
PE = n("GatherElements", [P6, cols6i], (6, 2), axis=1)
X = n("Reshape", [PE, sh232], (2, 3, 2))
cnt3 = n("Einsum", [X, S22], (3,), equation="abc,ac->b")

# winner + crop geometry
cntv = n("Mul", [cnt3, validf], (3,))
win = n("ArgMax", [cntv], (1,), I64, axis=0, keepdims=1)
R0f = n("Gather", [r0f, win], (1,), axis=0)
C0f = n("Gather", [c0f, win], (1,), axis=0)
h3 = n("Sub", [e2v, r0f], (3,))
w3 = n("Sub", [e13, c0f], (3,))
Hf = n("Gather", [h3, win], (1,), axis=0)
Wf = n("Gather", [w3, win], (1,), axis=0)
stf = n("Concat", [R0f, C0f], (2,), axis=0)
sti = n("Cast", [stf], (2,), I64, to=I64)
eni = n("Cast", [n("Add", [stf, c7], (2,))], (2,), I64, to=I64)

# finish: value plane -> f16 pad -> dynamic slice -> sentinels -> Equal
V10 = n("Einsum", [E10, "input", E10, chio], (10, 10),
        equation="ih,bchw,jw,c->ij")
Vh = n("Cast", [V10], (10, 10), F16, to=F16)
V16 = n("Pad", [Vh, pads4], (16, 16), F16)
crop = n("Slice", [V16, sti, eni], (7, 7), F16)
im = n("GreaterOrEqual", [iota7c, Hf], (7, 1), BOOL)
jm = n("GreaterOrEqual", [iota7r, Wf], (1, 7), BOOL)
c2 = n("Where", [im, nanh, crop], (7, 7), F16)
c3 = n("Where", [jm, nanh, c2], (7, 7), F16)
eq = n("Equal", [c3, chioh], (1, 10, 7, 7), BOOL)
n("Pad", [eq, padsO], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task365",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task365_integral.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task365_integral.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task365.json"))
    bad = tot_ = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            gg = np.array(ex["input"])
            if max(gg.shape) > 30:
                continue
            tot_ += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, kk)
    print(f"exact {tot_-bad}/{tot_}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task365_integral.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
