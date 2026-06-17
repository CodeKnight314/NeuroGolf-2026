"""task370: diagonal motif re-stamping (numpy-verified 266/266).
3 colors: bg (majority), motif (always 0), accent (single seed cell).
Direction = sign(seed - motif bbox center) (always strictly diagonal);
c* = motif cell minimizing dr*r+dc*c (unique with tie-break r); delta
= seed - c* (always |dr|=|dc| in 2..5); output paints the motif shape
in accent color at k*delta, k=1.., cropped at bounds (only collision
ever is the seed itself -> unrestricted paint).

Golf vs banked (61869, 779 scalar nodes + ScatterND/TopK): 20-frame
einsum V1-plane; c* via masked linear-functional ArgMax (score =
32*(dr*r+dc*c)+r, exact f16); stamping via LOG-DOUBLING bool shifts:
S = motif; S |= shift(S, m*delta) for m=1,2,4,8 (covers k 0..15, k<=10
suffices since |delta|>=2); stamps = shift(S, delta). Each shift = 2
wrap-Gathers (Mod indices) + row/col validity vector Ands on BOOL
planes (400B each at 20-frame).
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
ar1_10 = ini(np.arange(1, 11, dtype=np.float32))
onex = ini([1.0])
ar10f = ini(np.arange(10, dtype=np.float16), np.float16)
ar10i = ini(np.arange(10, dtype=np.int64), np.int64)
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
zerof = ini(np.float32(0.0))
zeroh = ini(np.float16(0.0), np.float16)
oneh = ini(np.float16(1.0), np.float16)
negoneh = ini(np.float16(-1.0), np.float16)
c19h = ini(np.float16(19.0), np.float16)
c32h = ini(np.float16(32.0), np.float16)
c2000h = ini(np.float16(2000.0), np.float16)
c19i = ini(np.int64(19), np.int64)
c20i = ini(np.int64(20), np.int64)
ax23 = ini([2, 3], np.int64)
ax1 = ini([1], np.int64)
sh10 = ini([10], np.int64)
sh20 = ini([20], np.int64)
sh400 = ini([400], np.int64)
rev20 = ini(np.arange(N - 1, -1, -1, dtype=np.int64), np.int64)
ar20i = ini(np.arange(N, dtype=np.int64), np.int64)
iotaR = ini(np.arange(N, dtype=np.float16).reshape(1, 1, N, 1),
            np.float16)
iotaC = ini(np.arange(N, dtype=np.float16).reshape(1, 1, 1, N),
            np.float16)
pad30 = ini([0, 0, 0, 0, 0, 0, 10, 10], np.int64)

S1 = (1, 1, N, N)

V = n("Einsum", [E20, "input", E20, ar1_10, onex], S1,
      equation="ih,bchw,jw,c,x->bxij")
Vh = n("Cast", [V], S1, F16, to=F16)

# colors: bg = majority channel; accent = present, != bg, != 0
counts = n("Reshape", [n("ReduceSum", ["input", ax23], (1, 10, 1, 1),
                         F32, keepdims=1), sh10], (10,), F32)
bgidx = n("ArgMax", [counts], (1,), I64, axis=0, keepdims=1)
pres16 = n("Cast", [n("Greater", [counts, zerof], (10,), BOOL)],
           (10,), F16, to=F16)
nbg16 = n("Cast", [n("Not", [n("Equal", [ar10i, bgidx], (10,), BOOL)],
                     (10,), BOOL)], (10,), F16, to=F16)
accv = n("ReduceSum", [n("Mul", [n("Mul", [ar10f, pres16], (10,), F16),
                                 nbg16], (10,), F16), ini([0], np.int64)],
         (), F16, keepdims=0)
acc1 = n("Add", [accv, oneh], (), F16)

motifb = n("Equal", [Vh, oneh], S1, BOOL)
motif16 = n("Cast", [motifb], S1, F16, to=F16)
seed16 = n("Cast", [n("Equal", [Vh, acc1], S1, BOOL)], S1, F16, to=F16)


def firstidx(vec4, axes):
    red = n("ReduceMax", [vec4], None, F16, axes=axes, keepdims=1)
    flat = n("Reshape", [red, sh20], (N,), F16)
    a0i = n("ArgMax", [flat], (1,), I64, axis=0, keepdims=1)
    return flat, a0i


srflat, sri = firstidx(seed16, [3])
scflat, sci = firstidx(seed16, [2])
srf = n("Cast", [sri], (1,), F16, to=F16)
scf = n("Cast", [sci], (1,), F16, to=F16)

mrflat, r0i = firstidx(motif16, [3])
mcflat, c0i = firstidx(motif16, [2])


def lastf(flat):
    gat = n("Gather", [flat, rev20], (N,), F16, axis=0)
    return n("Cast", [n("Sub", [c19i, n("ArgMax", [gat], (1,), I64,
             axis=0, keepdims=1)], (1,), I64)], (1,), F16, to=F16)


r0f = n("Cast", [r0i], (1,), F16, to=F16)
c0f = n("Cast", [c0i], (1,), F16, to=F16)
r1f = lastf(mrflat)
c1f = lastf(mcflat)

drsf = n("Where", [n("Greater", [n("Sub", [n("Add", [srf, srf], (1,),
         F16), n("Add", [r0f, r1f], (1,), F16)], (1,), F16), zeroh],
         (1,), BOOL), oneh, negoneh], (1,), F16)
dcsf = n("Where", [n("Greater", [n("Sub", [n("Add", [scf, scf], (1,),
         F16), n("Add", [c0f, c1f], (1,), F16)], (1,), F16), zeroh],
         (1,), BOOL), oneh, negoneh], (1,), F16)

score = n("Add", [n("Mul", [iotaR, drsf], (1, 1, N, 1), F16),
                  n("Mul", [iotaC, dcsf], (1, 1, 1, N), F16)], S1, F16)
score2 = n("Add", [n("Mul", [score, c32h], S1, F16), iotaR], S1, F16)
masked = n("Where", [motifb, score2, c2000h], S1, F16)
negm = n("Neg", [masked], S1, F16)
flat400 = n("Reshape", [negm, sh400], (400,), F16)
fidx = n("ArgMax", [flat400], (1,), I64, axis=0, keepdims=1)
rstar = n("Div", [fidx, c20i], (1,), I64)
cstar = n("Mod", [fidx, c20i], (1,), I64)
dri = n("Sub", [sri, rstar], (1,), I64)
dci = n("Sub", [sci, cstar], (1,), I64)


def shift(S, ar, ac):
    arf = n("Cast", [ar], (1,), F16, to=F16)
    acf = n("Cast", [ac], (1,), F16, to=F16)
    idxr = n("Mod", [n("Sub", [ar20i, ar], (N,), I64), c20i], (N,), I64)
    idxc = n("Mod", [n("Sub", [ar20i, ac], (N,), I64), c20i], (N,), I64)
    G1 = n("Gather", [S, idxr], S1, BOOL, axis=2)
    rowok = n("And", [n("GreaterOrEqual", [iotaR, arf], (1, 1, N, 1),
                       BOOL),
                      n("LessOrEqual", [iotaR, n("Add", [arf, c19h],
                       (1,), F16)], (1, 1, N, 1), BOOL)],
              (1, 1, N, 1), BOOL)
    SA = n("And", [G1, rowok], S1, BOOL)
    G2 = n("Gather", [SA, idxc], S1, BOOL, axis=3)
    colok = n("And", [n("GreaterOrEqual", [iotaC, acf], (1, 1, 1, N),
                       BOOL),
                      n("LessOrEqual", [iotaC, n("Add", [acf, c19h],
                       (1,), F16)], (1, 1, 1, N), BOOL)],
              (1, 1, 1, N), BOOL)
    return n("And", [G2, colok], S1, BOOL)


S = motifb
ar_m, ac_m = dri, dci
for m in (1, 2, 4, 8):
    if m > 1:
        mi = ini(np.int64(m), np.int64)
        ar_m = n("Mul", [dri, mi], (1,), I64)
        ac_m = n("Mul", [dci, mi], (1,), I64)
    S = n("Or", [S, shift(S, ar_m, ac_m)], S1, BOOL)
stamps0 = shift(S, dri, dci)
ingb = n("Greater", [Vh, zeroh], S1, BOOL)
stamps = n("And", [stamps0, ingb], S1, BOOL)

VO20 = n("Where", [stamps, acc1, Vh], S1, F16)
VO = n("Pad", [VO20, pad30], (1, 1, 30, 30), F16)
n("Equal", [VO, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task370",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task370_diagstamp.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task370_diagstamp.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task370.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task370_diagstamp.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()
