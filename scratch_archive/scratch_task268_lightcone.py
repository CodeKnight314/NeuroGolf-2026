"""task268: light cone through a box opening (numpy-verified 266/266).
Grids 5x5..10x10. A box outline of one color C has exactly one wall
gap (the opening). Output = input + fill the box interior with 4 +
emit a rectangular beam (opening width, to the grid edge) + two 45
diagonal cone rays from the opening's extreme cells, all painted 4
on EMPTY cells only.

Golf vs banked (18865): 10-frame V1 einsum. Opening = empty cells on
the bbox border; open side = argmax of 4 border gap-counts (one-hot
via ArgMax). Beam/cone are pure iota comparisons against the bbox
scalars + the two diagonals D1=r-c, D2=r+c. Painting masked to empty
in-grid cells auto-clips every ray to the true grid edge (out-of-
grid V=0 != empty's V=1).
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
N = 10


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


E10 = ini(np.eye(N, 30, dtype=np.float32))
ar1_10 = ini(np.arange(1, 11, dtype=np.float32))
onex = ini([1.0])
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
oneh = ini(np.float16(1.0), np.float16)
halfh = ini(np.float16(0.5), np.float16)
c5h = ini(np.float16(5.0), np.float16)        # color 4 -> V-value 5
c9h = ini(np.float16(9.0), np.float16)
iotaR = ini(np.arange(N, dtype=np.float16).reshape(1, 1, N, 1), np.float16)
iotaC = ini(np.arange(N, dtype=np.float16).reshape(1, 1, 1, N), np.float16)
ax2 = [2]
ax3 = [3]
ax123 = ini([1, 2, 3], np.int64)
sh1111 = ini([1, 1, 1, 1], np.int64)
pad30 = ini([0, 0, 0, 0, 0, 0, 20, 20], np.int64)

S1 = (1, 1, N, N)
SS = (1, 1, 1, 1)
SR = (1, 1, N, 1)
SC = (1, 1, 1, N)

V = n("Einsum", [E10, "input", E10, ar1_10, onex], S1,
      equation="ih,bchw,jw,c,x->bxij")
Vh = n("Cast", [V], S1, F16, to=F16)
Cval = n("ReduceMax", [Vh], SS, F16, axes=[2, 3], keepdims=1)
shapeb = n("Equal", [Vh, Cval], S1, BOOL)
shape16 = n("Cast", [shapeb], S1, F16, to=F16)
emptyb = n("Equal", [Vh, oneh], S1, BOOL)

# bbox extents
rowany = n("ReduceMax", [shape16], SR, F16, axes=ax3, keepdims=1)
colany = n("ReduceMax", [shape16], SC, F16, axes=ax2, keepdims=1)
r1f = n("ReduceMax", [n("Mul", [rowany, iotaR], SR, F16)], SS, F16,
        axes=ax2, keepdims=1)
r0f = n("Sub", [c9h, n("ReduceMax", [n("Mul", [rowany,
        n("Sub", [c9h, iotaR], SR, F16)], SR, F16)], SS, F16,
        axes=ax2, keepdims=1)], SS, F16)
c1f = n("ReduceMax", [n("Mul", [colany, iotaC], SC, F16)], SS, F16,
        axes=ax3, keepdims=1)
c0f = n("Sub", [c9h, n("ReduceMax", [n("Mul", [colany,
        n("Sub", [c9h, iotaC], SC, F16)], SC, F16)], SS, F16,
        axes=ax3, keepdims=1)], SS, F16)

# border = on bbox edge AND inside bbox
rEQr0 = n("Equal", [iotaR, r0f], SR, BOOL)
rEQr1 = n("Equal", [iotaR, r1f], SR, BOOL)
cEQc0 = n("Equal", [iotaC, c0f], SC, BOOL)
cEQc1 = n("Equal", [iotaC, c1f], SC, BOOL)
inR = n("And", [n("GreaterOrEqual", [iotaR, r0f], SR, BOOL),
                n("LessOrEqual", [iotaR, r1f], SR, BOOL)], SR, BOOL)
inC = n("And", [n("GreaterOrEqual", [iotaC, c0f], SC, BOOL),
                n("LessOrEqual", [iotaC, c1f], SC, BOOL)], SC, BOOL)
inbox = n("And", [inR, inC], S1, BOOL)
onEdge = n("Or", [n("Or", [rEQr0, rEQr1], SR, BOOL),
                  n("Or", [cEQc0, cEQc1], SC, BOOL)], S1, BOOL)
opening = n("And", [n("And", [onEdge, inbox], S1, BOOL), emptyb], S1, BOOL)
opening16 = n("Cast", [opening], S1, F16, to=F16)

# open side = argmax of the 4 border gap counts (one-hot)
rEQr0f = n("Cast", [rEQr0], SR, F16, to=F16)
rEQr1f = n("Cast", [rEQr1], SR, F16, to=F16)
cEQc0f = n("Cast", [cEQc0], SC, F16, to=F16)
cEQc1f = n("Cast", [cEQc1], SC, F16, to=F16)


def cnt(maskf):
    return n("ReduceSum", [n("Mul", [opening16, maskf], S1, F16), ax123],
             (1,), F16, keepdims=0)


cnt4 = n("Concat", [cnt(rEQr0f), cnt(rEQr1f), cnt(cEQc0f), cnt(cEQc1f)],
         (4,), F16, axis=0)
midx = n("ArgMax", [cnt4], (1,), I64, axis=0, keepdims=1)


def flagS(i):
    return n("Reshape", [n("Equal", [midx, ini([i], np.int64)], (1,), BOOL),
                         sh1111], SS, BOOL)


ftop, fbot, flft, frgt = flagS(0), flagS(1), flagS(2), flagS(3)

# opening span (cols for top/bot, rows for left/right)
openCols = n("ReduceMax", [opening16], SC, F16, axes=ax2, keepdims=1)
openRows = n("ReduceMax", [opening16], SR, F16, axes=ax3, keepdims=1)
hi_c = n("ReduceMax", [n("Mul", [openCols, iotaC], SC, F16)], SS, F16,
         axes=ax3, keepdims=1)
lo_c = n("Sub", [c9h, n("ReduceMax", [n("Mul", [openCols,
         n("Sub", [c9h, iotaC], SC, F16)], SC, F16)], SS, F16,
         axes=ax3, keepdims=1)], SS, F16)
hi_r = n("ReduceMax", [n("Mul", [openRows, iotaR], SR, F16)], SS, F16,
         axes=ax2, keepdims=1)
lo_r = n("Sub", [c9h, n("ReduceMax", [n("Mul", [openRows,
         n("Sub", [c9h, iotaR], SR, F16)], SR, F16)], SS, F16,
         axes=ax2, keepdims=1)], SS, F16)

D1 = n("Sub", [iotaR, iotaC], S1, F16)        # r - c
D2 = n("Add", [iotaR, iotaC], S1, F16)        # r + c

spanC = n("And", [n("GreaterOrEqual", [iotaC, lo_c], SC, BOOL),
                  n("LessOrEqual", [iotaC, hi_c], SC, BOOL)], SC, BOOL)
spanR = n("And", [n("GreaterOrEqual", [iotaR, lo_r], SR, BOOL),
                  n("LessOrEqual", [iotaR, hi_r], SR, BOOL)], SR, BOOL)


def diag(D, scal_op, a, b):
    return n("Equal", [D, n(scal_op, [a, b], SS, F16)], S1, BOOL)


# interior fill
interiorb = n("And", [n("And", [n("Greater", [iotaR, r0f], SR, BOOL),
                                n("Less", [iotaR, r1f], SR, BOOL)], SR, BOOL),
                      n("And", [n("Greater", [iotaC, c0f], SC, BOOL),
                                n("Less", [iotaC, c1f], SC, BOOL)], SC, BOOL)],
               S1, BOOL)

# TOP
beam_top = n("And", [spanC, n("Less", [iotaR, r1f], SR, BOOL)], S1, BOOL)
cone_top = n("And", [n("Less", [iotaR, r0f], SR, BOOL),
                     n("Or", [diag(D1, "Sub", r0f, lo_c),
                              diag(D2, "Add", r0f, hi_c)], S1, BOOL)], S1, BOOL)
paint_top = n("And", [n("Or", [beam_top, cone_top], S1, BOOL), ftop], S1, BOOL)
# BOT
beam_bot = n("And", [spanC, n("Greater", [iotaR, r0f], SR, BOOL)], S1, BOOL)
cone_bot = n("And", [n("Greater", [iotaR, r1f], SR, BOOL),
                     n("Or", [diag(D2, "Add", r1f, lo_c),
                              diag(D1, "Sub", r1f, hi_c)], S1, BOOL)], S1, BOOL)
paint_bot = n("And", [n("Or", [beam_bot, cone_bot], S1, BOOL), fbot], S1, BOOL)
# LEFT
beam_lft = n("And", [spanR, n("Less", [iotaC, c1f], SC, BOOL)], S1, BOOL)
cone_lft = n("And", [n("Less", [iotaC, c0f], SC, BOOL),
                     n("Or", [diag(D1, "Sub", lo_r, c0f),
                              diag(D2, "Add", hi_r, c0f)], S1, BOOL)], S1, BOOL)
paint_lft = n("And", [n("Or", [beam_lft, cone_lft], S1, BOOL), flft], S1, BOOL)
# RIGHT
beam_rgt = n("And", [spanR, n("Greater", [iotaC, c0f], SC, BOOL)], S1, BOOL)
cone_rgt = n("And", [n("Greater", [iotaC, c1f], SC, BOOL),
                     n("Or", [diag(D2, "Add", lo_r, c1f),
                              diag(D1, "Sub", hi_r, c1f)], S1, BOOL)], S1, BOOL)
paint_rgt = n("And", [n("Or", [beam_rgt, cone_rgt], S1, BOOL), frgt], S1, BOOL)

sideU = n("Or", [n("Or", [paint_top, paint_bot], S1, BOOL),
                 n("Or", [paint_lft, paint_rgt], S1, BOOL)], S1, BOOL)
paintb = n("And", [n("Or", [interiorb, sideU], S1, BOOL), emptyb], S1, BOOL)

VO = n("Where", [paintb, c5h, Vh], S1, F16)
VOp = n("Pad", [VO, pad30], (1, 1, 30, 30), F16)
n("Equal", [VOp, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task268",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task268_lightcone.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task268_lightcone.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task268.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task268_lightcone.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()
