"""task201: input has a frame (two vertical posts, colors A left / B right,
4-corner markers) and a separate two-color blob. Output (h x w+2) = frame
with the blob pasted between the posts, horizontally FLIPPED if needed so
each blob color faces its matching post. Verified 266/266.

- corners/posts: ch4 first/last ArgMax on the (1,10,30,1)/(1,10,1,30)
  ReduceMax profiles -> r0,r1,cL,cR; A/B = 40B dynamic-Slice color reads at
  (r0+1, cL/cR).
- blob bbox: nz profiles WITHOUT a ch0 plane (ReduceSum minus ch0 read by a
  (1,10,1,30)-ones Conv, cf task184), minus the frame's contribution
  (h at the post cols, 2 on rows r0..r1 via the interval trick).
- crop (1,10,5,6) fixed over-read; chiota Conv value plane; flip decision =
  cross-moment compare momA*cntB > momB*cntA with A/B channel Gathers on
  the crop; flip via index-vector Gather (clamped); junk over-read columns
  are overridden by the edge Wheres + sentinels.
- assembly on (1,1,8,8) f16: zero top/bottom rows, edge-value columns
  (4/A..A/4, 4/B..B/4, 100 below h) via broadcast Wheres; +100 sentinels;
  Equal at 8x8 + free bool-Pad.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
F32 = TP.FLOAT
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


K = 8
i4 = ini([4], np.int64)
ax123 = ini([1, 2, 3], np.int64)
ax23 = ini([2, 3], np.int64)
ax13 = ini([1, 3], np.int64)
ax12 = ini([1, 2], np.int64)
chiota = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
chiW = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
Wr0 = np.zeros((1, 10, 1, 30), np.float32); Wr0[0, 0, 0, :] = 1
Wc0 = np.zeros((1, 10, 30, 1), np.float32); Wc0[0, 0, :, 0] = 1
Wri = ini(Wr0); Wci = ini(Wc0)
i30r = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1))
i30c = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30))
c1f = ini([1.0]); c2f = ini([2.0]); chalf = ini([0.5]); zf = ini([0.0])
ci6 = ini(np.arange(6, dtype=np.float32).reshape(1, 1, 1, 6))
i6v = ini(np.arange(6, dtype=np.float32))
c5f = ini([5.0])
sh1 = ini([1], np.int64)
ext1056 = ini([10, 5, 6], np.int64)
zi = ini([0], np.int64)
iK8r = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
iK8c = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
c4h = ini([4.0], np.float16); zeroh = ini([0.0], np.float16)
c100h = ini([100.0], np.float16)
pads88 = ini([0, 0, 1, 1, 0, 0, 2, 1], np.int64)   # (1,1,5,6)->(1,1,8,8)
padsb = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

# frame from ch4 profiles
rprof = n("ReduceMax", ["input"], (1, 10, 30, 1), axes=[3], keepdims=1)
cprof = n("ReduceMax", ["input"], (1, 10, 1, 30), axes=[2], keepdims=1)
rA0 = n("ArgMax", [rprof], (1, 10, 1, 1), I64, axis=2, keepdims=1)
rA1 = n("ArgMax", [rprof], (1, 10, 1, 1), I64, axis=2, keepdims=1,
        select_last_index=1)
cA0 = n("ArgMax", [cprof], (1, 10, 1, 1), I64, axis=3, keepdims=1)
cA1 = n("ArgMax", [cprof], (1, 10, 1, 1), I64, axis=3, keepdims=1,
        select_last_index=1)


def chs(t):
    g = n("Gather", [t, i4], (1, 1, 1, 1), I64, axis=1)
    return n("Cast", [g], (1, 1, 1, 1), to=F32)


r0f = chs(rA0); r1f = chs(rA1); cLf = chs(cA0); cRf = chs(cA1)
hf = n("Add", [n("Sub", [r1f, r0f], (1, 1, 1, 1)), c1f], (1, 1, 1, 1))


def colorat(rf, cf):
    st = n("Concat", [zi,
                      n("Reshape", [n("Cast", [rf], (1, 1, 1, 1), I64,
                                      to=I64), sh1], (1,), I64),
                      n("Reshape", [n("Cast", [cf], (1, 1, 1, 1), I64,
                                      to=I64), sh1], (1,), I64)],
           (3,), I64, axis=0)
    en = n("Add", [st, ini([10, 1, 1], np.int64)], (3,), I64)
    sl = n("Slice", ["input", st, en, ax123], (1, 10, 1, 1))
    return n("ReduceSum", [n("Mul", [sl, chiota], (1, 10, 1, 1)),
                           ini([1], np.int64)], (1, 1, 1, 1), keepdims=1)


r0p1 = n("Add", [r0f, c1f], (1, 1, 1, 1))
Af = colorat(r0p1, cLf)
Bf = colorat(r0p1, cRf)

# nz profiles minus frame contribution
rs_all = n("ReduceSum", ["input", ax13], (1, 1, 30, 1), keepdims=1)
rs0 = n("Conv", ["input", Wri], (1, 1, 30, 1))
rownz = n("Sub", [rs_all, rs0], (1, 1, 30, 1))
btw = n("Mul", [n("Sub", [i30r, r0f], (1, 1, 30, 1)),
                n("Sub", [i30r, r1f], (1, 1, 30, 1))], (1, 1, 30, 1))
btwb = n("LessOrEqual", [btw, zf], (1, 1, 30, 1), BOOL)
btwf = n("Cast", [btwb], (1, 1, 30, 1), to=F32)
blobrow = n("Sub", [rownz, n("Mul", [btwf, c2f], (1, 1, 30, 1))],
            (1, 1, 30, 1))
cs_all = n("ReduceSum", ["input", ax12], (1, 1, 1, 30), keepdims=1)
cs0 = n("Conv", ["input", Wci], (1, 1, 1, 30))
colnz = n("Sub", [cs_all, cs0], (1, 1, 1, 30))
eL = n("Cast", [n("Equal", [i30c, cLf], (1, 1, 1, 30), BOOL)],
       (1, 1, 1, 30), to=F32)
eR = n("Cast", [n("Equal", [i30c, cRf], (1, 1, 1, 30), BOOL)],
       (1, 1, 1, 30), to=F32)
sub2 = n("Mul", [n("Add", [eL, eR], (1, 1, 1, 30)), hf], (1, 1, 1, 30))
blobcol = n("Sub", [colnz, sub2], (1, 1, 1, 30))

brc = n("Min", [blobrow, c1f], (1, 1, 30, 1))
bcc = n("Min", [blobcol, c1f], (1, 1, 1, 30))
b0 = n("ArgMax", [brc], (1, 1, 1, 1), I64, axis=2, keepdims=1)
d0 = n("ArgMax", [bcc], (1, 1, 1, 1), I64, axis=3, keepdims=1)
d1 = n("ArgMax", [bcc], (1, 1, 1, 1), I64, axis=3, keepdims=1,
       select_last_index=1)
b0i = n("Reshape", [b0, sh1], (1,), I64)
d0i = n("Reshape", [d0, sh1], (1,), I64)
d0f = n("Cast", [d0], (1, 1, 1, 1), to=F32)
d1f = n("Cast", [d1], (1, 1, 1, 1), to=F32)
wf = n("Add", [n("Sub", [d1f, d0f], (1, 1, 1, 1)), c1f], (1, 1, 1, 1))

st = n("Concat", [zi, b0i, d0i], (3,), I64, axis=0)
en = n("Add", [st, ext1056], (3,), I64)
crop = n("Slice", ["input", st, en, ax123], (1, 10, 5, 6))

# flip decision: momA*cntB > momB*cntA
Ai = n("Reshape", [n("Cast", [Af], (1, 1, 1, 1), I64, to=I64), sh1],
       (1,), I64)
Bi = n("Reshape", [n("Cast", [Bf], (1, 1, 1, 1), I64, to=I64), sh1],
       (1,), I64)
GA0 = n("Gather", [crop, Ai], (1, 1, 5, 6), axis=1)
GB0 = n("Gather", [crop, Bi], (1, 1, 5, 6), axis=1)
# mask to true blob extent: the fixed 5x6 over-read can include frame cells
bhf = n("Sub", [hf, c2f], (1, 1, 1, 1))
i5r = ini(np.arange(5, dtype=np.float32).reshape(1, 1, 5, 1))
mrf = n("Cast", [n("Less", [i5r, bhf], (1, 1, 5, 1), BOOL)], (1, 1, 5, 1),
        to=F32)
mcf = n("Cast", [n("Less", [ci6, wf], (1, 1, 1, 6), BOOL)], (1, 1, 1, 6),
        to=F32)
mboth = n("Mul", [mrf, mcf], (1, 1, 5, 6))
GA = n("Mul", [GA0, mboth], (1, 1, 5, 6))
GB = n("Mul", [GB0, mboth], (1, 1, 5, 6))
momA = n("ReduceSum", [n("Mul", [GA, ci6], (1, 1, 5, 6)), ax23],
         (1, 1, 1, 1), keepdims=1)
cntA = n("ReduceSum", [GA, ax23], (1, 1, 1, 1), keepdims=1)
momB = n("ReduceSum", [n("Mul", [GB, ci6], (1, 1, 5, 6)), ax23],
         (1, 1, 1, 1), keepdims=1)
cntB = n("ReduceSum", [GB, ax23], (1, 1, 1, 1), keepdims=1)
flipb = n("Greater", [n("Mul", [momA, cntB], (1, 1, 1, 1))],
          (1, 1, 1, 1), BOOL) if False else \
    n("Greater", [n("Mul", [momA, cntB], (1, 1, 1, 1)),
                  n("Mul", [momB, cntA], (1, 1, 1, 1))], (1, 1, 1, 1), BOOL)

# value plane + conditional flip
Vc = n("Conv", [crop, chiW], (1, 1, 5, 6))
Vch = n("Cast", [Vc], (1, 1, 5, 6), F16, to=F16)
wm1 = n("Sub", [wf, c1f], (1, 1, 1, 1))
fidx0 = n("Sub", [n("Reshape", [wm1, sh1], (1,)), i6v], (6,))
fidx = n("Clip", [fidx0, ini(0.0, np.float32), c5f], (6,))
iidx = n("Where", [n("Reshape", [flipb, sh1], (1,), BOOL), fidx, i6v],
         (6,))
iidxi = n("Cast", [iidx], (6,), I32, to=I32)
Vf = n("Gather", [Vch, iidxi], (1, 1, 5, 6), F16, axis=3)
blob88 = n("Pad", [Vf, pads88], (1, 1, K, K), F16)

# assembly
hh = n("Cast", [hf], (1, 1, 1, 1), F16, to=F16)
Wh = n("Cast", [n("Add", [wf, c2f], (1, 1, 1, 1))], (1, 1, 1, 1), F16,
       to=F16)
hm1 = n("Sub", [hh, ini([1.0], np.float16)], (1, 1, 1, 1), F16)
Wm1 = n("Sub", [Wh, ini([1.0], np.float16)], (1, 1, 1, 1), F16)
Ah = n("Cast", [Af], (1, 1, 1, 1), F16, to=F16)
Bh = n("Cast", [Bf], (1, 1, 1, 1), F16, to=F16)
r0b8 = n("Equal", [iK8r, zeroh], (1, 1, K, 1), BOOL)
rhb8 = n("Equal", [iK8r, hm1], (1, 1, K, 1), BOOL)
redge = n("Or", [r0b8, rhb8], (1, 1, K, 1), BOOL)
rgeb = n("GreaterOrEqual", [iK8r, hh], (1, 1, K, 1), BOOL)


def edgecol(colorh):
    e0 = n("Where", [redge, c4h, colorh], (1, 1, K, 1), F16)
    return n("Where", [rgeb, c100h, e0], (1, 1, K, 1), F16)


edgeL = edgecol(Ah)
edgeR = edgecol(Bh)
j0b = n("Equal", [iK8c, zeroh], (1, 1, 1, K), BOOL)
jWb = n("Equal", [iK8c, Wm1], (1, 1, 1, K), BOOL)
V1 = n("Where", [redge, zeroh, blob88], (1, 1, K, K), F16)
V2 = n("Where", [j0b, edgeL, V1], (1, 1, K, K), F16)
V3 = n("Where", [jWb, edgeR, V2], (1, 1, K, K), F16)
rgef = n("Cast", [rgeb], (1, 1, K, 1), F16, to=F16)
r100 = n("Mul", [rgef, c100h], (1, 1, K, 1), F16)
cgeb = n("GreaterOrEqual", [iK8c, Wh], (1, 1, 1, K), BOOL)
cgef = n("Cast", [cgeb], (1, 1, 1, K), F16, to=F16)
c100c = n("Mul", [cgef, c100h], (1, 1, 1, K), F16)
V4 = n("Add", [V3, r100], (1, 1, K, K), F16)
V5 = n("Add", [V4, c100c], (1, 1, K, K), F16)
eq = n("Equal", [V5, pal], (1, 10, K, K), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task201",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task201_frameblob.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task201_frameblob.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task201.json"))
    bad = tot_ = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            tot_ += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, kk)
    print(f"exact {tot_-bad}/{tot_}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task201_frameblob.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
