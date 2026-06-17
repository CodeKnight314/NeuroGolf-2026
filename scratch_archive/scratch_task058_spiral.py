"""task058: input all-zero NxN (N in [5,20]) -> spiral of 3s, pure function
of N. Verified 22/22 (closed form + ORT).

Closed form: m = min(r, c, N-1-r, N-1-c);
  wall = (m even) XOR (special & ~exception)
  special   = (c == m) & (r == m+1)        ring entry/exit cell
  exception = (N%4 == 2) & (m == (N-2)/2)  terminal 2x2 ring closes fully

Cheap encoding (the old dry-pass estimated ~17K at 30x30; this is ~9.5K):
- NEVER materialize the m plane. parity(m) = Where(rm<=cm, parity(rm),
  parity(cm)) with rm/cm the 1-D row/col min-pairs — one bool cmp + one f16
  Where. c==m decomposes into two 1-D LessOrEquals; r==m+1 (given c==m) is
  just the constant diagonal r==c+1. exception = And of two 1-D Equals
  against h' = Where(N%4==2, (N-2)/2, -5) (scalar gate folded into the
  compare value).
- no in-grid bound Ands: V = 3*wall + 100 sentinels self-erases outside the
  grid (nothing lands on pal values); Pad(value=100) f16; free Equal output.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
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


K = 20
ax123 = ini([1, 2, 3], np.int64)
iK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
ciK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
oneh = ini([1.0], np.float16)
twoh = ini([2.0], np.float16)
halfh = ini([0.5], np.float16)
c3h = ini([3.0], np.float16)
zeroh = ini([0.0], np.float16)
cm5h = ini([-5.0], np.float16)
c100h = ini([100.0], np.float16)
padsf = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
c100s = ini(np.float16(100.0), np.float16)
pal = ini(np.array([0, 201, 202, 3, 204, 205, 206, 207, 208, 209],
                   np.float16).reshape(1, 10, 1, 1), np.float16)

# N (input is the all-zero grid: ch0 one-hot counts every in-grid cell)
tot = n("ReduceSum", ["input", ax123], (1, 1, 1, 1), keepdims=1)
Nf = n("Sqrt", [tot], (1, 1, 1, 1))
Nh = n("Cast", [Nf], (1, 1, 1, 1), F16, to=F16)
N1h = n("Sub", [Nh, oneh], (1, 1, 1, 1), F16)
hN1 = n("Mul", [N1h, halfh], (1, 1, 1, 1), F16)        # (N-1)/2

# 1-D min pairs rm = min(r, N-1-r), cm = min(c, N-1-c)
rrev = n("Sub", [N1h, iK], (1, 1, K, 1), F16)
rm = n("Min", [iK, rrev], (1, 1, K, 1), F16)
crev = n("Sub", [N1h, ciK], (1, 1, 1, K), F16)
cm = n("Min", [ciK, crev], (1, 1, 1, K), F16)


def parity(v, shape):                                    # v - 2*floor(v/2)
    h2 = n("Mul", [v, halfh], shape, F16)
    fl = n("Floor", [h2], shape, F16)
    f2 = n("Mul", [fl, twoh], shape, F16)
    return n("Sub", [v, f2], shape, F16)


prow = parity(rm, (1, 1, K, 1))
pcol = parity(cm, (1, 1, 1, K))
cmpb = n("LessOrEqual", [rm, cm], (1, 1, K, K), BOOL)
pw = n("Where", [cmpb, prow, pcol], (1, 1, K, K), F16)   # parity of m
peb = n("Less", [pw, halfh], (1, 1, K, K), BOOL)         # m even

# special = (c==m) & (r==c+1); c==m <=> c<=min(r,N-1-r) and c<=(N-1)/2
LEcr = n("LessOrEqual", [ciK, rm], (1, 1, K, K), BOOL)
chb = n("LessOrEqual", [ciK, hN1], (1, 1, 1, K), BOOL)
ceqm = n("And", [LEcr, chb], (1, 1, K, K), BOOL)
cp1 = n("Add", [ciK, oneh], (1, 1, 1, K), F16)
diag = n("Equal", [iK, cp1], (1, 1, K, K), BOOL)
special = n("And", [ceqm, diag], (1, 1, K, K), BOOL)

# exception = (N%4==2) & (rm==h) & (cm==h), h=(N-2)/2; gate folded into h'
q4 = n("Mul", [Nh, ini([0.25], np.float16)], (1, 1, 1, 1), F16)
fq4 = n("Floor", [q4], (1, 1, 1, 1), F16)
fr4 = n("Sub", [q4, fq4], (1, 1, 1, 1), F16)
n42 = n("Equal", [fr4, halfh], (1, 1, 1, 1), BOOL)
hN2 = n("Sub", [hN1, halfh], (1, 1, 1, 1), F16)          # (N-2)/2
hp = n("Where", [n42, hN2, cm5h], (1, 1, 1, 1), F16)
req = n("Equal", [rm, hp], (1, 1, K, 1), BOOL)
ceq = n("Equal", [cm, hp], (1, 1, 1, K), BOOL)
nreq = n("Not", [req], (1, 1, K, 1), BOOL)
nceq = n("Not", [ceq], (1, 1, 1, K), BOOL)
orn = n("Or", [nreq, nceq], (1, 1, K, K), BOOL)
specx = n("And", [special, orn], (1, 1, K, K), BOOL)

wall = n("Xor", [peb, specx], (1, 1, K, K), BOOL)
V = n("Where", [wall, c3h, zeroh], (1, 1, K, K), F16)

rge = n("GreaterOrEqual", [iK, Nh], (1, 1, K, 1), BOOL)
rgef = n("Cast", [rge], (1, 1, K, 1), F16, to=F16)
r100 = n("Mul", [rgef, c100h], (1, 1, K, 1), F16)
cge = n("GreaterOrEqual", [ciK, Nh], (1, 1, 1, K), BOOL)
cgef = n("Cast", [cge], (1, 1, 1, K), F16, to=F16)
c100c = n("Mul", [cgef, c100h], (1, 1, 1, K), F16)
V1 = n("Add", [V, r100], (1, 1, K, K), F16)
V2 = n("Add", [V1, c100c], (1, 1, K, K), F16)
V30 = n("Pad", [V2, padsf, c100s], (1, 1, 30, 30), F16)
n("Equal", [V30, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task058",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task058_spiral.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task058_spiral.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task058.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task058_spiral.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
