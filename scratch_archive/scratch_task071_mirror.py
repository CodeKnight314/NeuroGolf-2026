"""task071: window-occluded shape restore (72044 -> ~17K).
Rule (verified 265/265 numpy, exact 16-canvas semantics): window color =
the solid-rect channel (bbox area == count); shape is mirror-symmetric
about its OWN vertical or horizontal axis (half-integer grid); axis
found by consistency: mirror(visible S) must avoid B = not-S-and-not-W;
tie-break = max |mirror cap W| coverage, v-axes before h-axes, ascending
a2 (ArgMax first-max). Output = S | mirror(S) (validity gives
mirror\\S subset W), colors+1 palette, Pad 16->30.
Tricks: Conv AS ANTI-DIAG CORRELATOR — antidiag(S^T B)[a2] via
Conv(X=B, W=flip(S), asym pads) since k+c=a2 is convolution; B itself
eliminated via Dv = Tv - conv(S,fS) - conv(W,fS) with Tv = sliding-sum
conv of colsum (ones kernel). Dynamic mirror via double Gather on
zero-padded 17x17 with clamped idx (slot 16 = zero). All grids 16x16
(same canvas gamble as task065's 15).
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


K = 16
A2 = 2 * K - 1  # 31
E16 = ini(np.eye(K, 30, dtype=np.float32))
chio = ini(np.arange(10, dtype=np.float32))
onef = ini([1.0])
c1f = ini([1.0])
chalf = ini([0.5])
m1f = ini([-1.0])
mhf = ini([-0.5])
c15hf = ini([15.5])
c16f = ini([float(K)])
c31f = ini([float(A2)])
c0h = ini([0.0], np.float16)
c1h = ini([1.0], np.float16)
chh = ini([0.5], np.float16)
nzc = ini((np.arange(10) >= 1).reshape(1, 10, 1, 1), bool)
ones16k = ini(np.ones((1, 1, 1, K), np.float32))
rev16 = ini(np.arange(K - 1, -1, -1), np.int64)
iotaf16 = ini(np.arange(K, dtype=np.float32))
idx016 = ini(np.arange(K), np.int64)
pal1h = ini((np.arange(10) + 1).astype(np.float16).reshape(1, 10, 1, 1),
            np.float16)
ax23 = ini([2, 3], np.int64)
ax2 = ini([2], np.int64)
ax3 = ini([3], np.int64)
sh10 = ini([10], np.int64)
sh1 = ini([1], np.int64)
shc31 = ini([1, 1, A2, 1], np.int64)
shr31 = ini([1, 1, 1, A2], np.int64)
pads17 = ini([0, 0, 0, 0, 0, 0, 1, 1], np.int64)
pads30 = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)

# --- window/shape channel detection: solid rect <=> bbox area == count
rocc = n("ReduceMax", ["input"], (1, 10, 30, 1), axes=[3], keepdims=1)
cocc = n("ReduceMax", ["input"], (1, 10, 1, 30), axes=[2], keepdims=1)
cntc = n("ReduceSum", ["input", ax23], (1, 10, 1, 1), keepdims=1)
nrows = n("ReduceSum", [rocc, ax2], (1, 10, 1, 1), keepdims=1)
ncols = n("ReduceSum", [cocc, ax3], (1, 10, 1, 1), keepdims=1)
area = n("Mul", [nrows, ncols], (1, 10, 1, 1))
solidb = n("Equal", [area, cntc], (1, 10, 1, 1), BOOL)
cposb = n("Greater", [cntc, chalf], (1, 10, 1, 1), BOOL)
winb = n("And", [n("And", [solidb, cposb], (1, 10, 1, 1), BOOL), nzc],
         (1, 10, 1, 1), BOOL)
shpb = n("And", [n("And", [n("Not", [solidb], (1, 10, 1, 1), BOOL),
                           cposb], (1, 10, 1, 1), BOOL), nzc],
         (1, 10, 1, 1), BOOL)
winf = n("Reshape", [n("Cast", [winb], (1, 10, 1, 1), to=TP.FLOAT), sh10],
         (10,))
shpf = n("Reshape", [n("Cast", [shpb], (1, 10, 1, 1), to=TP.FLOAT), sh10],
         (10,))

# --- S/W planes on 16-canvas
S16 = n("Einsum", [E16, "input", E16, shpf, onef], (1, 1, K, K),
        equation="ih,bchw,jw,c,x->bxij")
W16 = n("Einsum", [E16, "input", E16, winf, onef], (1, 1, K, K),
        equation="ih,bchw,jw,c,x->bxij")
fw = n("Gather", [S16, rev16], (1, 1, K, K), axis=3)
fh = n("Gather", [S16, rev16], (1, 1, K, K), axis=2)

# --- T = sliding-window sums of col/row sums (B eliminated)
colsum = n("Einsum", ["input", shpf, E16, onef, onef], (1, 1, 1, K),
           equation="bchw,c,jw,x,y->bxyj")
rowsum = n("Einsum", [E16, "input", shpf, onef, onef], (1, 1, 1, K),
           equation="ih,bchw,c,x,y->bxyi")
Tv = n("Conv", [colsum, ones16k], (1, 1, 1, A2), kernel_shape=[1, K],
       pads=[0, K - 1, 0, K - 1])
Th = n("Conv", [rowsum, ones16k], (1, 1, 1, A2), kernel_shape=[1, K],
       pads=[0, K - 1, 0, K - 1])

# --- anti-diagonal correlations via Conv (runtime weights)
SSv = n("Conv", [S16, fw], (1, 1, 1, A2), kernel_shape=[K, K],
        pads=[0, K - 1, 0, K - 1])
Cv = n("Conv", [W16, fw], (1, 1, 1, A2), kernel_shape=[K, K],
       pads=[0, K - 1, 0, K - 1])
SSh = n("Conv", [S16, fh], (1, 1, A2, 1), kernel_shape=[K, K],
        pads=[K - 1, 0, K - 1, 0])
Ch = n("Conv", [W16, fh], (1, 1, A2, 1), kernel_shape=[K, K],
       pads=[K - 1, 0, K - 1, 0])

Dv = n("Sub", [n("Sub", [Tv, SSv], (1, 1, 1, A2)), Cv], (1, 1, 1, A2))
validv = n("Less", [Dv, chalf], (1, 1, 1, A2), BOOL)
covv = n("Where", [validv, Cv, m1f], (1, 1, 1, A2))
Th4 = n("Reshape", [Th, shc31], (1, 1, A2, 1))
Dh = n("Sub", [n("Sub", [Th4, SSh], (1, 1, A2, 1)), Ch], (1, 1, A2, 1))
validh = n("Less", [Dh, chalf], (1, 1, A2, 1), BOOL)
covh = n("Where", [validh, Ch, m1f], (1, 1, A2, 1))
covh4 = n("Reshape", [covh, shr31], (1, 1, 1, A2))
allcov = n("Concat", [covv, covh4], (1, 1, 1, 2 * A2), axis=3)
a = n("ArgMax", [allcov], (1, 1, 1, 1), I64, axis=3, keepdims=1)
af = n("Cast", [a], (1, 1, 1, 1), to=TP.FLOAT)
orientb = n("Less", [af, c31f], (1, 1, 1, 1), BOOL)
a2f = n("Where", [orientb, af, n("Sub", [af, c31f], (1, 1, 1, 1))],
        (1, 1, 1, 1))
a2r = n("Reshape", [a2f, sh1], (1,))
orb1 = n("Reshape", [orientb, sh1], (1,), BOOL)

# --- mirror index vectors (OOR -> slot 16 = zero pad)
d = n("Sub", [a2r, iotaf16], (K,))
oor = n("Or", [n("Less", [d, mhf], (K,), BOOL),
               n("Greater", [d, c15hf], (K,), BOOL)], (K,), BOOL)
dcl = n("Where", [oor, c16f, d], (K,))
cidxf = n("Where", [orb1, dcl, iotaf16], (K,))
ridxf = n("Where", [orb1, iotaf16, dcl], (K,))
cidx = n("Cast", [cidxf], (K,), I32, to=I32)
ridx = n("Cast", [ridxf], (K,), I32, to=I32)

S16h = n("Cast", [S16], (1, 1, K, K), F16, to=F16)
Spp = n("Pad", [S16h, pads17], (1, 1, K + 1, K + 1), F16)
g1 = n("Gather", [Spp, cidx], (1, 1, K + 1, K), F16, axis=3)
mir = n("Gather", [g1, ridx], (1, 1, K, K), F16, axis=2)
addm = n("Add", [S16h, mir], (1, 1, K, K), F16)
Mb = n("Greater", [addm, chh], (1, 1, K, K), BOOL)

# --- in-grid mask on 16-canvas
roccA = n("ReduceMax", ["input"], (1, 1, 30, 1), axes=[1, 3], keepdims=1)
coccA = n("ReduceMax", ["input"], (1, 1, 1, 30), axes=[1, 2], keepdims=1)
r16 = n("Gather", [roccA, idx016], (1, 1, K, 1), axis=2)
c16g = n("Gather", [coccA, idx016], (1, 1, 1, K), axis=3)
rin = n("Greater", [r16, chalf], (1, 1, K, 1), BOOL)
cin = n("Greater", [c16g, chalf], (1, 1, 1, K), BOOL)
ingb = n("And", [rin, cin], (1, 1, K, K), BOOL)
ing01 = n("Where", [ingb, c1h, c0h], (1, 1, K, K), F16)

# --- colors+1 value plane, pad, palette
scs = n("Einsum", [shpf, chio, onef], (1,), equation="c,c,x->x")
scp1 = n("Add", [scs, c1f], (1,))
scp1h = n("Cast", [scp1], (1,), F16, to=F16)
V16 = n("Where", [Mb, scp1h, ing01], (1, 1, K, K), F16)
V30 = n("Pad", [V16, pads30], (1, 1, 30, 30), F16)
n("Equal", [V30, pal1h], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task071",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task071_mirror.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task071_mirror.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task071.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task071_mirror.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
