"""task396: largest hollow-rect frame -> crop bbox, border := noise
color, interior keeps noise dots, rest 0 (ref /tmp/ng/solve396.py
266/266; corner+scan formulation stolen from the banked model).

- TL corners: nonzero cell with value-equal right AND down neighbors
  (only ring TL corners fire; noise dots are isolated).
- per corner: width/height by ArgMax scan along the gathered row/col
  for the first value != corner value (sentinel-extended); area
  select (big rect strictly dominates, mined).
- noise color = present-color-sum - frame color.
- dynamic crop: sentinel double-Gather from bottom/right-padded Vh;
  output mask = border (edges of HxW) OR noise cells, gated in-crop;
  V = noise * mask + in-crop(Occ'); pal-Equal.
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
N = 30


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


arangeW = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
arangef = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
zerof = ini(np.float32(0.0))
halfh = ini(np.float16(0.5), np.float16)
zeroh = ini(np.float16(0.0), np.float16)
oneh = ini(np.float16(1.0), np.float16)
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
desc900 = ini((901 - np.arange(900, dtype=np.float16)), np.float16)
k3 = ini([3], np.int64)
i30 = ini(np.int64(30), np.int64)
i1 = ini(np.int64(1), np.int64)
i0_ = ini(np.int64(0), np.int64)
iota30 = ini(np.arange(N, dtype=np.int64), np.int64)
iota31 = ini(np.arange(31, dtype=np.int64), np.int64)
iotaR = ini(np.arange(N, dtype=np.int64).reshape(1, 1, N, 1), np.int64)
iotaC = ini(np.arange(N, dtype=np.int64).reshape(1, 1, 1, N), np.int64)
sh900 = ini([900], np.int64)
padRB = ini([0, 0, 0, 0, 0, 0, 1, 1], np.int64)
padR1 = ini([0, 0, 0, 1], np.int64)
shsl = ini([0, 0, 1, 1, 0, 0, -1, -1], np.int64)

V = n("Conv", ["input", arangeW], (1, 1, N, N))
Vh = n("Cast", [V], (1, 1, N, N), F16, to=F16)

# shifted planes: value at (y,x+1) and (y+1,x); border pad with 0
i30v = ini([30], np.int64)
# frame color = strict majority nonzero color (mined 266/266)
maskch = ini(np.array([0,1,1,1,1,1,1,1,1,1], np.float32
                      ).reshape(1, 10, 1, 1))
counts0 = n("ReduceSum", ["input", ini([2, 3], np.int64)],
            (1, 10, 1, 1), F32, keepdims=1)
countsm = n("Mul", [counts0, maskch], (1, 10, 1, 1), F32)
fmax = n("ReduceMax", [countsm], (1, 1, 1, 1), F32, axes=[1],
         keepdims=1)
fone = n("Cast", [n("Equal", [countsm, fmax], (1, 10, 1, 1), BOOL)],
         (1, 10, 1, 1), F32, to=F32)
framev = n("Cast", [n("ReduceSum", [n("Mul", [fone, arangef],
           (1, 10, 1, 1), F32), ini([1], np.int64)], (1, 1, 1, 1),
           F32, keepdims=1)], (1, 1, 1, 1), F16, to=F16)
framev1 = n("Reshape", [framev, ini([1], np.int64)], (1,), F16)
Fb = n("Equal", [Vh, framev], (1, 1, N, N), BOOL)
F16p = n("Cast", [Fb], (1, 1, N, N), F16, to=F16)
KC = np.zeros((1, 1, 3, 3), np.float16)
KC[0, 0, 0, :] = 1; KC[0, 0, 1, 0] = 1; KC[0, 0, 2, 0] = 1
kcorn = ini(KC, np.float16)
ccnt = n("Conv", [F16p, kcorn], (1, 1, N, N), F16, pads=[0, 0, 2, 2])
corner = n("Equal", [ccnt, ini(np.float16(5.0), np.float16)],
           (1, 1, N, N), BOOL)
cflat = n("Reshape", [n("Cast", [corner], (1, 1, N, N), F16, to=F16),
                      sh900], (900,), F16)
scores = n("Mul", [cflat, desc900], (900,), F16)
tv, ti = "tv396", "ti396"
nodes.append(H.make_node("TopK", [scores, k3], [tv, ti], axis=0,
                         largest=1, sorted=1))
vinfo.append(H.make_tensor_value_info(tv, F16, (3,)))
vinfo.append(H.make_tensor_value_info(ti, I64, (3,)))
cnt_ += 1

Vpad = n("Pad", [Vh, padRB], (1, 1, N + 1, N + 1), F16)

cands = []
for k in range(3):
    ks = ini([k], np.int64)
    idx = n("Gather", [ti, ks], (1,), I64, axis=0)
    val = n("Gather", [tv, ks], (1,), F16, axis=0)
    valid = n("Cast", [n("Greater", [val, halfh], (1,), BOOL)], (1,),
              F16, to=F16)
    r = n("Div", [idx, i30], (1,), I64)
    c = n("Mod", [idx, i30], (1,), I64, fmod=0)
    cv = framev1
    rowv = n("Reshape", [n("Gather", [Vh, r], (1, 1, 1, N), F16,
                           axis=2), ini([30], np.int64)], (N,), F16)
    rowe = n("Pad", [rowv, ini([0, 1], np.int64)], (31,), F16)
    dif = n("Not", [n("Equal", [rowe, cv], (31,), BOOL)], (31,), BOOL)
    ge = n("GreaterOrEqual", [iota31, c], (31,), BOOL)
    m16 = n("Cast", [n("And", [dif, ge], (31,), BOOL)], (31,), F16,
            to=F16)
    xe = n("ArgMax", [m16], (1,), I64, axis=0, keepdims=1)
    W_ = n("Sub", [xe, c], (1,), I64)
    colv = n("Reshape", [n("Gather", [Vh, c], (1, 1, N, 1), F16,
                           axis=3), ini([30], np.int64)], (N,), F16)
    cole = n("Pad", [colv, ini([0, 1], np.int64)], (31,), F16)
    difc = n("Not", [n("Equal", [cole, cv], (31,), BOOL)], (31,), BOOL)
    gec = n("GreaterOrEqual", [iota31, r], (31,), BOOL)
    mc16 = n("Cast", [n("And", [difc, gec], (31,), BOOL)], (31,), F16,
             to=F16)
    ye = n("ArgMax", [mc16], (1,), I64, axis=0, keepdims=1)
    H_ = n("Sub", [ye, r], (1,), I64)
    area = n("Mul", [n("Cast", [W_], (1,), F16, to=F16),
                     n("Cast", [H_], (1,), F16, to=F16)], (1,), F16)
    areag = n("Mul", [area, valid], (1,), F16)
    cands.append(dict(r=r, c=c, W=W_, H=H_, cv=cv, area=areag))

a01 = n("Max", [cands[0]["area"], cands[1]["area"]], (1,), F16)
amax = n("Max", [a01, cands[2]["area"]], (1,), F16)
sels = [n("Cast", [n("Equal", [cands[k]["area"], amax], (1,), BOOL)],
           (1,), F16, to=F16) for k in range(3)]
# first-match priority: s0; s1*(1-s0); s2*(1-s0)*(1-s1)
n0 = n("Sub", [oneh, sels[0]], (1,), F16)
s1p = n("Mul", [sels[1], n0], (1,), F16)
n1 = n("Mul", [n0, n("Sub", [oneh, sels[1]], (1,), F16)], (1,), F16)
s2p = n("Mul", [sels[2], n1], (1,), F16)
prio = [sels[0], s1p, s2p]


def sel_i64(key):
    acc = None
    for k in range(3):
        t = n("Mul", [n("Cast", [cands[k][key]], (1,), F16, to=F16),
                      prio[k]], (1,), F16)
        acc = t if acc is None else n("Add", [acc, t], (1,), F16)
    return n("Cast", [acc], (1,), I64, to=I64)


R0 = sel_i64("r")
C0 = sel_i64("c")
WW = sel_i64("W")
HH = sel_i64("H")
fcv = framev1

counts = counts0
pres = n("Cast", [n("Greater", [counts, zerof], (1, 10, 1, 1), BOOL)],
         (1, 10, 1, 1), F32, to=F32)
psum = n("Cast", [n("ReduceSum", [n("Mul", [pres, arangef],
         (1, 10, 1, 1), F32), ini([1], np.int64)], (1, 1, 1, 1), F32,
         keepdims=1)], (1, 1, 1, 1), F16, to=F16)
noisev = n("Sub", [n("Reshape", [psum, ini([1], np.int64)], (1,),
                     F16), fcv], (1,), F16)

# dynamic crop: rows R0+iota, cols C0+iota, sentinel 30 (padded zero)
ur = n("Add", [R0, iota30], (N,), I64)
urc = n("Min", [ur, i30], (N,), I64)
uc = n("Add", [C0, iota30], (N,), I64)
ucc = n("Min", [uc, i30], (N,), I64)
g1 = n("Gather", [Vpad, urc], (1, 1, N, N + 1), F16, axis=2)
Cv = n("Gather", [g1, ucc], (1, 1, N, N), F16, axis=3)

rin = n("Less", [iotaR, n("Reshape", [HH, ini([1, 1, 1, 1],
        np.int64)], (1, 1, 1, 1), I64)], (1, 1, N, 1), BOOL)
cin = n("Less", [iotaC, n("Reshape", [WW, ini([1, 1, 1, 1],
        np.int64)], (1, 1, 1, 1), I64)], (1, 1, 1, N), BOOL)
inb = n("And", [rin, cin], (1, 1, N, N), BOOL)
hm1 = n("Sub", [HH, i1], (1,), I64)
wm1 = n("Sub", [WW, i1], (1,), I64)
redge = n("Or", [n("Equal", [iotaR, i0_], (1, 1, N, 1), BOOL),
                 n("Equal", [iotaR, n("Reshape", [hm1, ini([1, 1, 1,
                  1], np.int64)], (1, 1, 1, 1), I64)], (1, 1, N, 1),
                  BOOL)], (1, 1, N, 1), BOOL)
cedge = n("Or", [n("Equal", [iotaC, i0_], (1, 1, 1, N), BOOL),
                 n("Equal", [iotaC, n("Reshape", [wm1, ini([1, 1, 1,
                  1], np.int64)], (1, 1, 1, 1), I64)], (1, 1, 1, N),
                  BOOL)], (1, 1, 1, N), BOOL)
edge = n("Or", [redge, cedge], (1, 1, N, N), BOOL)
noiseat = n("Equal", [Cv, n("Reshape", [noisev, ini([1, 1, 1, 1],
            np.int64)], (1, 1, 1, 1), F16)], (1, 1, N, N), BOOL)
mask = n("And", [n("Or", [edge, noiseat], (1, 1, N, N), BOOL), inb],
         (1, 1, N, N), BOOL)
m16 = n("Cast", [mask], (1, 1, N, N), F16, to=F16)
inb16 = n("Cast", [inb], (1, 1, N, N), F16, to=F16)
V2 = n("Mul", [m16, n("Reshape", [noisev, ini([1, 1, 1, 1],
       np.int64)], (1, 1, 1, 1), F16)], (1, 1, N, N), F16)
V3 = n("Add", [V2, inb16], (1, 1, N, N), F16)
n("Equal", [V3, pal1], (1, 10, N, N), BOOL, out="output")

graph = H.make_graph(
    nodes, "task396",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task396_bigframe.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task396_bigframe.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task396.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task396_bigframe.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()
