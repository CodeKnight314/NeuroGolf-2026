"""task107 v2: 5x5 -> 5k x 5k NN upscale (k = #frame colors + 1) plus
diagonal 2-rays from the scaled 2x2 block corners through zeros.
266/266. v2 of the r13 build (21941 -> ~15K):
- value plane / block position / frame-k via einsums (no Slices/Conv)
- rays folded as Where(ray, 2, G2) (rays only cross zeros)
- out-of-grid via ONE NaN Where (replaces +100 offset planes)
- all planes rank-2.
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


E5 = ini(np.eye(5, 30, dtype=np.float32))
E4 = ini(np.eye(4, 30, dtype=np.float32))
e4s = ini(np.eye(30, dtype=np.float32)[4])
nz10 = ini([0.0] + [1.0] * 9)
chio = ini(np.arange(10, dtype=np.float32))
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1),
          np.float16)
i30ch = ini(np.arange(30, dtype=np.float16).reshape(30, 1), np.float16)
ci30h = ini(np.arange(30, dtype=np.float16).reshape(1, 30), np.float16)
chalf = ini([0.5])
onef = ini([1.0])
zf = ini([0.0])
oneh = ini([1.0], np.float16)
twoh = ini([2.0], np.float16)
k4h = ini([4.0], np.float16)
c5h = ini([5.0], np.float16)
c29h = ini([29.0], np.float16)
zeroh = ini([0.0], np.float16)
nanh = ini([np.nan], np.float16)
chalfh = ini([0.5], np.float16)
sh30 = ini([30], np.int64)
sh301 = ini([30, 1], np.int64)
sh1 = ini([1], np.int64)
ax0 = ini([0], np.int64)

# ---- k = #distinct frame colors + 1 (frame = row4 + col4)
f1 = n("Einsum", ["input", e4s], (10,), equation="bchw,h->c")
f2 = n("Einsum", ["input", e4s], (10,), equation="bchw,w->c")
preb = n("Greater", [n("Add", [f1, f2], (10,)), chalf], (10,), BOOL)
pref = n("Cast", [preb], (10,), to=F32)
prenz = n("Mul", [pref, nz10], (10,))
kf = n("Add", [n("ReduceSum", [prenz, ax0], (1,), keepdims=1), onef],
       (1,))
kh = n("Cast", [kf], (1,), F16, to=F16)

# ---- block top-left (br, bc) in inner 4x4
rp = n("Einsum", [E4, "input", E4, nz10], (4,),
       equation="ih,bchw,jw,c->i")
cp = n("Einsum", [E4, "input", E4, nz10], (4,),
       equation="ih,bchw,jw,c->j")
br = n("ArgMax", [rp], (1,), I64, axis=0, keepdims=1)
bc = n("ArgMax", [cp], (1,), I64, axis=0, keepdims=1)
brh = n("Cast", [br], (1,), F16, to=F16)
bch = n("Cast", [bc], (1,), F16, to=F16)

# ---- 5x5 value plane
V5 = n("Einsum", [E5, "input", E5, chio], (5, 5),
       equation="ih,bchw,jw,c->ij")
V5h = n("Cast", [V5], (5, 5), F16, to=F16)

# ---- upscale indices and G2 (30,30)
dv = n("Div", [i30ch, kh], (30, 1), F16)
mn = n("Min", [n("Floor", [dv], (30, 1), F16), k4h], (30, 1), F16)
ridx = n("Reshape", [n("Cast", [mn], (30, 1), I64, to=I64), sh30],
         (30,), I64)
G1 = n("Gather", [V5h, ridx], (30, 5), F16, axis=0)
G2 = n("Gather", [G1, ridx], (30, 30), F16, axis=1)

# ---- scaled block corner scalars
brk = n("Mul", [brh, kh], (1,), F16)
bck = n("Mul", [bch, kh], (1,), F16)
r1 = n("Sub", [n("Mul", [n("Add", [brh, twoh], (1,), F16), kh],
               (1,), F16), oneh], (1,), F16)
c1 = n("Sub", [n("Mul", [n("Add", [bch, twoh], (1,), F16), kh],
               (1,), F16), oneh], (1,), F16)
D = n("Sub", [brk, bck], (1,), F16)
A = n("Add", [brk, c1], (1,), F16)
fk5 = n("Mul", [kh, c5h], (1,), F16)
bm1i = n("Cast", [n("Sub", [brk, oneh], (1,), F16)], (1,), I64, to=I64)
r1i = n("Cast", [r1], (1,), I64, to=I64)


def diag_flagplane(cmraw):
    """cmraw (30,1) f16 = target col per row; returns bool ray plane."""
    cmcl = n("Clip", [cmraw, zeroh, c29h], (30, 1), F16)
    cmi = n("Cast", [cmcl], (30, 1), I64, to=I64)
    v = n("GatherElements", [G2, cmi], (30, 1), F16, axis=1)
    nzb = n("Greater", [v, chalfh], (30, 1), BOOL)
    nzf = n("Cast", [nzb], (30, 1), to=F32)
    S = n("CumSum", [nzf, ax0], (30, 1))
    Sx = n("Sub", [S, nzf], (30, 1))
    Sb = n("Gather", [S, bm1i], (1, 1), axis=0)
    e1 = n("Equal", [n("Sub", [Sb, Sx], (30, 1)), zf], (30, 1), BOOL)
    lt = n("Less", [i30ch, brk], (30, 1), BOOL)
    TL = n("And", [lt, e1], (30, 1), BOOL)
    Sr1 = n("Gather", [S, r1i], (1, 1), axis=0)
    e2 = n("Equal", [n("Sub", [S, Sr1], (30, 1)), zf], (30, 1), BOOL)
    gt = n("Greater", [i30ch, r1], (30, 1), BOOL)
    BR = n("And", [gt, e2], (30, 1), BOOL)
    b1 = n("GreaterOrEqual", [cmraw, zeroh], (30, 1), BOOL)
    b2 = n("Less", [cmraw, fk5], (30, 1), BOOL)
    b3 = n("Less", [i30ch, fk5], (30, 1), BOOL)
    bnd = n("And", [n("And", [b1, b2], (30, 1), BOOL), b3],
            (30, 1), BOOL)
    flag = n("And", [n("Or", [TL, BR], (30, 1), BOOL), bnd],
             (30, 1), BOOL)
    colm = n("Equal", [ci30h, cmraw], (30, 30), BOOL)
    return n("And", [colm, flag], (30, 30), BOOL)


cm_main = n("Sub", [i30ch, D], (30, 1), F16)
cm_anti = n("Sub", [A, i30ch], (30, 1), F16)
Pm = diag_flagplane(cm_main)
Pa = diag_flagplane(cm_anti)
ray = n("Or", [Pm, Pa], (30, 30), BOOL)

Vr = n("Where", [ray, twoh, G2], (30, 30), F16)
rgeb = n("GreaterOrEqual", [i30ch, fk5], (30, 1), BOOL)
cgeb = n("GreaterOrEqual", [ci30h, fk5], (1, 30), BOOL)
outg = n("Or", [rgeb, cgeb], (30, 30), BOOL)
V = n("Where", [outg, nanh, Vr], (30, 30), F16)
n("Equal", [V, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task107",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task107_upscale2.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task107_upscale2.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task107.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task107_upscale2.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
