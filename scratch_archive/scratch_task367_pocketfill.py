"""task367: fill (4) sealed rectangular zero-pockets (dims<=5) in {0,5}
pipe networks. Interior rects always fill; top/bottom-border pockets and
corner pockets never; left/right-border pockets fill unless a wall
extends colinearly past the ring's two inner corners. 266/266 numpy.

ONNX: per-cell violation seeds + 5x z-masked chebyshev spread (NO comps):
- notch vio: z & z@diag & (P@orth1 | P@orth2)  -> non-rect comps,
  unsealed corners, X-kissing pockets all die.
- run>=6 vio: one Conv (2ch, 1x6 & 6x1 kernels) == 6.
- top/bottom grid-edge zeros are seeds (T/B pockets never fill; corner
  pockets die via these too; L&R both-border impossible, grids >= 10).
- ext vio: bordL/R reach planes (4-step prefix spread) gate corner-cell
  tests: e.g. left-border TR corner (z, P above, P right): bad if
  P@(-2,+1) or P@(-1,+2). 4 corner variants x 2 sides.
- spread: 5x MaxPool3x3(f16) * z  (cheb diameter of a 5x5 box = 4; diag
  cross-comp leak is safe: sealed pockets have pipe ring corners).
fill = z & ~vio; V = occ + 4*fill + 5*P, pal+1 Equal. 20x20 crop gamble.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F32 = TP.FLOAT
F16 = TP.FLOAT16
I64 = TP.INT64
BOOL = TP.BOOL
nodes, inits, vinfo = [], [], []
cnt = 0
N = 20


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


E20 = ini(np.eye(N, 30, dtype=np.float32))
sel0 = ini(np.eye(10, dtype=np.float32)[0])
sel5 = ini(np.eye(10, dtype=np.float32)[5])
all10 = ini(np.ones(10, dtype=np.float32))
onex = ini([1.0])
half = ini([0.5])
halfh = ini([0.5], np.float16)
sixf = ini([6.0])
c4h = ini([4.0], np.float16)
c5h = ini([5.0], np.float16)
row0 = ini((np.arange(N) == 0).reshape(1, 1, N, 1), bool)
col0 = ini((np.arange(N) == 0).reshape(1, 1, 1, N), bool)
padout = ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64)
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
g0 = ini([0], np.int64)
g1 = ini([1], np.int64)


def ext(sel):
    return n("Einsum", [E20, "input", E20, sel, onex], (1, 1, N, N),
             equation="ih,bchw,jw,c,x->bxij")


O0 = ext(sel0)
O5 = ext(sel5)
Occ = ext(all10)
z = n("Greater", [O0, half], (1, 1, N, N), BOOL)
P = n("Greater", [O5, half], (1, 1, N, N), BOOL)
occ = n("Greater", [Occ, half], (1, 1, N, N), BOOL)
nocc = n("Not", [occ], (1, 1, N, N), BOOL)


def sh(x, dr, dc, tp=BOOL):  # result(r,c) = x(r-dr, c-dc), zeros in
    p = ini([0, 0, dr, dc, 0, 0, -dr, -dc], np.int64)
    return n("Pad", [x, p], (1, 1, N, N), tp)


pu = sh(P, 1, 0)    # P at (r-1,c)
pd = sh(P, -1, 0)   # P at (r+1,c)
pl = sh(P, 0, 1)    # P at (r,c-1)
pr = sh(P, 0, -1)   # P at (r,c+1)

# --- notch violations ---
vio = None
orth = {(1, 0): pu, (-1, 0): pd, (0, 1): pl, (0, -1): pr}
for dr in (-1, 1):
    for dc in (-1, 1):
        zd = sh(z, dr, dc)
        po = n("Or", [orth[(dr, 0)], orth[(0, dc)]], (1, 1, N, N), BOOL)
        a = n("And", [z, zd], (1, 1, N, N), BOOL)
        v = n("And", [a, po], (1, 1, N, N), BOOL)
        vio = v if vio is None else n("Or", [vio, v], (1, 1, N, N), BOOL)

# --- run >= 6 violations (fire at window start, spread covers rest) ---
W6 = np.zeros((2, 1, 6, 6), np.float32)
W6[0, 0, 0, :] = 1.0
W6[1, 0, :, 0] = 1.0
w6 = ini(W6)
c6 = n("Conv", [O0, w6], (1, 2, N, N), pads=[0, 0, 5, 5])
f6 = n("Equal", [c6, sixf], (1, 2, N, N), BOOL)
f6h = n("Gather", [f6, g0], (1, 1, N, N), BOOL, axis=1)
f6v = n("Gather", [f6, g1], (1, 1, N, N), BOOL, axis=1)
vio = n("Or", [vio, n("Or", [f6h, f6v], (1, 1, N, N), BOOL)],
        (1, 1, N, N), BOOL)

# --- top/bottom grid-edge zero seeds ---
topz = n("And", [z, row0], (1, 1, N, N), BOOL)
belowno = sh(nocc, -1, 0)
botz = n("And", [z, belowno], (1, 1, N, N), BOOL)
vio = n("Or", [vio, n("Or", [topz, botz], (1, 1, N, N), BOOL)],
        (1, 1, N, N), BOOL)

# --- bordL / bordR reach planes (<=5 cells from grid L/R edge) ---
bordL = n("And", [z, col0], (1, 1, N, N), BOOL)
for _ in range(4):
    s = sh(bordL, 0, 1)
    bordL = n("Or", [bordL, n("And", [z, s], (1, 1, N, N), BOOL)],
              (1, 1, N, N), BOOL)
rightno = sh(nocc, 0, -1)
bordR = n("And", [z, rightno], (1, 1, N, N), BOOL)
for _ in range(4):
    s = sh(bordR, 0, -1)
    bordR = n("Or", [bordR, n("And", [z, s], (1, 1, N, N), BOOL)],
              (1, 1, N, N), BOOL)

# --- extension violations at L/R-border pocket inner ring corners ---
def cornerbad(c1, c2, e1, e2):
    isc = n("And", [n("And", [z, c1], (1, 1, N, N), BOOL), c2],
            (1, 1, N, N), BOOL)
    ex = n("Or", [e1, e2], (1, 1, N, N), BOOL)
    return n("And", [isc, ex], (1, 1, N, N), BOOL)


badL = n("Or", [cornerbad(pu, pr, sh(P, 2, -1), sh(P, 1, -2)),
                cornerbad(pd, pr, sh(P, -2, -1), sh(P, -1, -2))],
        (1, 1, N, N), BOOL)
badR = n("Or", [cornerbad(pu, pl, sh(P, 2, 1), sh(P, 1, 2)),
                cornerbad(pd, pl, sh(P, -2, 1), sh(P, -1, 2))],
        (1, 1, N, N), BOOL)
bL = n("And", [badL, bordL], (1, 1, N, N), BOOL)
bR = n("And", [badR, bordR], (1, 1, N, N), BOOL)
vio = n("Or", [vio, n("Or", [bL, bR], (1, 1, N, N), BOOL)],
        (1, 1, N, N), BOOL)

# --- spread: 5x z-masked chebyshev dilation in f16 ---
zh = n("Cast", [z], (1, 1, N, N), F16, to=F16)
vh = n("Cast", [vio], (1, 1, N, N), F16, to=F16)
for _ in range(5):
    d = n("MaxPool", [vh], (1, 1, N, N), F16, kernel_shape=[3, 3],
          pads=[1, 1, 1, 1])
    vh = n("Mul", [d, zh], (1, 1, N, N), F16)
viob = n("Greater", [vh, halfh], (1, 1, N, N), BOOL)
fill = n("And", [z, n("Not", [viob], (1, 1, N, N), BOOL)],
         (1, 1, N, N), BOOL)

# --- finish: V = occ + 4*fill + 5*P ---
occh = n("Cast", [Occ], (1, 1, N, N), F16, to=F16)
fh = n("Cast", [fill], (1, 1, N, N), F16, to=F16)
ph = n("Cast", [O5], (1, 1, N, N), F16, to=F16)
f4 = n("Mul", [fh, c4h], (1, 1, N, N), F16)
p5 = n("Mul", [ph, c5h], (1, 1, N, N), F16)
V0 = n("Add", [occh, f4], (1, 1, N, N), F16)
V = n("Add", [V0, p5], (1, 1, N, N), F16)
Vp = n("Pad", [V, padout], (1, 1, 30, 30), F16)
n("Equal", [Vp, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task367",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task367_pocketfill.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task367_pocketfill.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task367.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task367_pocketfill.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()
