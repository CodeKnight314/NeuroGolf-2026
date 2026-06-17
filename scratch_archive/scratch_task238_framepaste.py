"""task238: an 8-shape (square bbox k in {3,4,5}) and a 4-color frame
(top/bottom = horizontal segments, left/right = vertical). Output (k+2)x(k+2):
the frame ring (corners 0) with the shape inside; each 8 takes the color of
its UNIQUE nearest frame side (Manhattan to the ring rows/cols), ties stay 8.
Verified 266/266 numpy + ORT.

Key reductions:
- nearest-side color C(ii,jj) via the 1-D min decomposition (cf task058):
  rm = min(ii, M-1-ii), cm = min(jj, M-1-jj); C = Where(rm<cm, rowcand,
  Where(cm<rm, colcand, 8)) with rowcand/colcand tiny 1-D Wheres
  (tc/bc/lc/rc by which half). The RING obeys the same formula (rm=0 edge),
  so V = Where(ring, C, S7*C), corners zeroed — no separate ring painter.
- side colors: per-channel r0/r1/c0/c1 ArgMaxes on the (1,10,30,1) profiles;
  horiz = (r0==r1), vert = (c0==c1); top = argmin r0 among horiz (+1000
  absent penalty), bottom = argmax, etc. All (1,10,1,1) arithmetic.
- shape: dynamic 3-axis Slice [8, r0_8, c0_8] fixed 5x5 over-read (only ch8
  is read -> junk-free), static Pad to the 7x7 canvas at offset (1,1).
- sentinels at ii>=M / jj>=M; Equal palette at 7x7 (490B) + free bool-Pad.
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


K = 7
ax23 = ini([2, 3], np.int64)
ax1i = ini([1], np.int64)
ax123 = ini([1, 2, 3], np.int64)
chiota = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
maskp = ini(np.array([0, 1, 1, 1, 1, 1, 1, 1, 0, 1], np.float32)
            .reshape(1, 10, 1, 1))
chalf = ini([0.5], np.float32)
c1f = ini([1.0]); c1000 = ini([1000.0]); c2f = ini([2.0])
i8c = ini([8], np.int64)
idx8 = ini([8], np.int64)
sh1 = ini([1], np.int64)
ext155 = ini([1, 5, 5], np.int64)
pads7 = ini([0, 0, 1, 1, 0, 0, 1, 1], np.int64)
iK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
ciK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
c8h = ini([8.0], np.float16)
zeroh = ini([0.0], np.float16)
c100h = ini([100.0], np.float16)
padsb = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

# --- per-channel bbox profiles ---
counts = n("ReduceSum", ["input", ax23], (1, 10, 1, 1), keepdims=1)
rprof = n("ReduceMax", ["input"], (1, 10, 30, 1), axes=[3], keepdims=1)
cprof = n("ReduceMax", ["input"], (1, 10, 1, 30), axes=[2], keepdims=1)
r0 = n("ArgMax", [rprof], (1, 10, 1, 1), I64, axis=2, keepdims=1)
r1 = n("ArgMax", [rprof], (1, 10, 1, 1), I64, axis=2, keepdims=1,
       select_last_index=1)
c0 = n("ArgMax", [cprof], (1, 10, 1, 1), I64, axis=3, keepdims=1)
c1 = n("ArgMax", [cprof], (1, 10, 1, 1), I64, axis=3, keepdims=1,
       select_last_index=1)
r0f = n("Cast", [r0], (1, 10, 1, 1), to=F32)
r1f = n("Cast", [r1], (1, 10, 1, 1), to=F32)
c0f = n("Cast", [c0], (1, 10, 1, 1), to=F32)
c1f_ = n("Cast", [c1], (1, 10, 1, 1), to=F32)

presb = n("Greater", [counts, chalf], (1, 10, 1, 1), BOOL)
presf = n("Cast", [presb], (1, 10, 1, 1), to=F32)
pm = n("Mul", [presf, maskp], (1, 10, 1, 1))
horizb = n("Equal", [r0f, r1f], (1, 10, 1, 1), BOOL)
horizf = n("Mul", [n("Cast", [horizb], (1, 10, 1, 1), to=F32), pm],
           (1, 10, 1, 1))
vertb = n("Equal", [c0f, c1f_], (1, 10, 1, 1), BOOL)
vertf = n("Mul", [n("Cast", [vertb], (1, 10, 1, 1), to=F32), pm],
          (1, 10, 1, 1))


def side_color(posf, self_, mode):
    """color of the channel with min/max pos among sel channels -> f16."""
    pen = n("Mul", [n("Sub", [c1f, self_], (1, 10, 1, 1)), c1000],
            (1, 10, 1, 1))
    if mode == "min":
        sc = n("Add", [n("Mul", [posf, self_], (1, 10, 1, 1)), pen],
               (1, 10, 1, 1))
        ext = n("ReduceMin", [sc], (1, 1, 1, 1), axes=[1], keepdims=1)
    else:
        sc = n("Sub", [n("Mul", [posf, self_], (1, 10, 1, 1)), pen],
               (1, 10, 1, 1))
        ext = n("ReduceMax", [sc], (1, 1, 1, 1), axes=[1], keepdims=1)
    sel = n("Equal", [sc, ext], (1, 10, 1, 1), BOOL)
    sf = n("Cast", [sel], (1, 10, 1, 1), to=F32)
    cv = n("ReduceSum", [n("Mul", [chiota, sf], (1, 10, 1, 1)), ax1i],
           (1, 1, 1, 1), keepdims=1)
    return n("Cast", [cv], (1, 1, 1, 1), F16, to=F16)


tch = side_color(r0f, horizf, "min")
bch = side_color(r0f, horizf, "max")
lch = side_color(c0f, vertf, "min")
rch = side_color(c0f, vertf, "max")

# --- 8-shape bbox + extraction ---
r08 = n("Gather", [r0, idx8], (1, 1, 1, 1), I64, axis=1)
c08 = n("Gather", [c0, idx8], (1, 1, 1, 1), I64, axis=1)
r0i = n("Reshape", [r08, sh1], (1,), I64)
c0i = n("Reshape", [c08, sh1], (1,), I64)
st = n("Concat", [i8c, r0i, c0i], (3,), I64, axis=0)
en = n("Add", [st, ext155], (3,), I64)
shp = n("Slice", ["input", st, en, ax123], (1, 1, 5, 5))
shph = n("Cast", [shp], (1, 1, 5, 5), F16, to=F16)
S7 = n("Pad", [shph, pads7], (1, 1, K, K), F16)

r0f8 = n("Gather", [r0f, idx8], (1, 1, 1, 1), axis=1)
r1f8 = n("Gather", [r1f, idx8], (1, 1, 1, 1), axis=1)
kkf = n("Add", [n("Sub", [r1f8, r0f8], (1, 1, 1, 1)), c1f], (1, 1, 1, 1))
M1f = n("Add", [kkf, c1f], (1, 1, 1, 1))                       # M-1
Mf = n("Add", [kkf, c2f], (1, 1, 1, 1))
M1h = n("Cast", [M1f], (1, 1, 1, 1), F16, to=F16)
Mh = n("Cast", [Mf], (1, 1, 1, 1), F16, to=F16)
hM1 = n("Mul", [M1h, ini([0.5], np.float16)], (1, 1, 1, 1), F16)  # (M-1)/2

# --- nearest-side color plane C on the 7x7 canvas ---
rrev = n("Sub", [M1h, iK], (1, 1, K, 1), F16)
rm = n("Min", [iK, rrev], (1, 1, K, 1), F16)
crev = n("Sub", [M1h, ciK], (1, 1, 1, K), F16)
cm = n("Min", [ciK, crev], (1, 1, 1, K), F16)
rltb = n("Less", [iK, hM1], (1, 1, K, 1), BOOL)
rgtb = n("Greater", [iK, hM1], (1, 1, K, 1), BOOL)
rc1 = n("Where", [rgtb, bch, c8h], (1, 1, K, 1), F16)
rowcand = n("Where", [rltb, tch, rc1], (1, 1, K, 1), F16)
cltb = n("Less", [ciK, hM1], (1, 1, 1, K), BOOL)
cgtb = n("Greater", [ciK, hM1], (1, 1, 1, K), BOOL)
cc1 = n("Where", [cgtb, rch, c8h], (1, 1, 1, K), F16)
colcand = n("Where", [cltb, lch, cc1], (1, 1, 1, K), F16)
rwins = n("Less", [rm, cm], (1, 1, K, K), BOOL)
cwins = n("Less", [cm, rm], (1, 1, K, K), BOOL)
Cin = n("Where", [cwins, colcand, c8h], (1, 1, K, K), F16)
C = n("Where", [rwins, rowcand, Cin], (1, 1, K, K), F16)

# --- compose: ring uses C directly, interior gated by the shape mask ---
Vin = n("Mul", [S7, C], (1, 1, K, K), F16)
redge = n("Equal", [rm, zeroh], (1, 1, K, 1), BOOL)
cedge = n("Equal", [cm, zeroh], (1, 1, 1, K), BOOL)
ringb = n("Or", [redge, cedge], (1, 1, K, K), BOOL)
cornb = n("And", [redge, cedge], (1, 1, K, K), BOOL)
V1 = n("Where", [ringb, C, Vin], (1, 1, K, K), F16)
V2 = n("Where", [cornb, zeroh, V1], (1, 1, K, K), F16)

rge = n("GreaterOrEqual", [iK, Mh], (1, 1, K, 1), BOOL)
rgef = n("Cast", [rge], (1, 1, K, 1), F16, to=F16)
r100 = n("Mul", [rgef, c100h], (1, 1, K, 1), F16)
cge = n("GreaterOrEqual", [ciK, Mh], (1, 1, 1, K), BOOL)
cgef = n("Cast", [cge], (1, 1, 1, K), F16, to=F16)
c100c = n("Mul", [cgef, c100h], (1, 1, 1, K), F16)
V3 = n("Add", [V2, r100], (1, 1, K, K), F16)
V4 = n("Add", [V3, c100c], (1, 1, K, K), F16)
eq = n("Equal", [V4, pal], (1, 10, K, K), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task238",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task238_framepaste.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task238_framepaste.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task238.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task238_framepaste.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
