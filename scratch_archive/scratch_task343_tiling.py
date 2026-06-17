"""task343: horizontal period tiling (numpy-verified 266/266). FIXED
5x15 grid. The input shows a horizontal pattern in its leftmost
columns (the filled prefix) then color-0 padding; the output
continues that pattern's minimal period across the full width.

Rule: filled width Wf = last column with any nonzero cell + 1. p =
smallest period (1..15) such that V[:,c]==V[:,c-p] for all c in
[p, Wf). output[r,c] = input[r, c mod p].

Golf vs banked (27336): tiny 5x15 V-plane einsum; period scan over
15 build-time-shifted Gathers (idx constants), each -> per-column
all-rows-equal flag masked to the filled prefix; smallest consistent
cand via ArgMax of the consistency vector; tile = Gather(V, iota mod
p); standard Pad-30 + Equal-palette finish.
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
R, C = 5, 15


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


Er = ini(np.eye(R, 30, dtype=np.float32))
Ec = ini(np.eye(C, 30, dtype=np.float32))
ar1_10 = ini(np.arange(1, 11, dtype=np.float32))
onex = ini([1.0])
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
oneh = ini(np.float16(1.0), np.float16)
halfh = ini(np.float16(0.5), np.float16)
c15h = ini(np.float16(1.5), np.float16)
iotaCf = ini(np.arange(C, dtype=np.float16).reshape(1, 1, 1, C),
             np.float16)
iotaCi = ini(np.arange(C, dtype=np.int64), np.int64)
onei = ini(np.int64(1), np.int64)
pad30 = ini([0, 0, 0, 0, 0, 0, 30 - R, 30 - C], np.int64)

Sv = (1, 1, R, C)
Scol = (1, 1, 1, C)

# value plane: V[i,j] = color(i,j) + 1 (in-grid color0 -> 1)
V = n("Einsum", [Er, "input", Ec, ar1_10, onex], Sv,
      equation="ih,bchw,jw,c,x->bxij")
Vh = n("Cast", [V], Sv, F16, to=F16)

# Per-column base-11 code (f32, exact <= 161050): two columns are
# identical iff their codes match -> period scan on (1,1,1,C) vectors,
# never on full 5x15 planes.
pow11 = ini((11.0 ** np.arange(R)).reshape(1, 1, R, 1), np.float32)
colcode = n("ReduceSum", [n("Mul", [V, pow11], Sv, F32),
                          ini([2], np.int64)], Scol, F32, keepdims=1)

# filled width Wf = max over filled columns of (c+1); a column is
# filled iff some row has color>0  <=>  max_r V > 1.5
colmax = n("ReduceMax", [Vh], Scol, F16, axes=[2], keepdims=1)
filled = n("Cast", [n("Greater", [colmax, c15h], Scol, BOOL)], Scol,
           F16, to=F16)
cp1 = ini((np.arange(C) + 1).astype(np.float16).reshape(1, 1, 1, C),
          np.float16)
Wf = n("ReduceMax", [n("Mul", [filled, cp1], Scol, F16)], (1, 1, 1, 1),
       F16, axes=[3], keepdims=1)
ltWf = n("Cast", [n("Less", [iotaCf, Wf], Scol, BOOL)], Scol, F16,
         to=F16)

ax3 = ini([3], np.int64)
cons_parts = []
for cand in range(1, C + 1):
    idxsh = ini(np.clip(np.arange(C) - cand, 0, C - 1).astype(np.int64),
                np.int64)               # build-time shift indices
    shifted = n("Gather", [colcode, idxsh], Scol, F32, axis=3)
    eqcol = n("Cast", [n("Equal", [colcode, shifted], Scol, BOOL)], Scol,
              F16, to=F16)
    ge = ini((np.arange(C) >= cand).astype(np.float16).reshape(1, 1, 1, C),
             np.float16)
    base = n("Mul", [ge, ltWf], Scol, F16)   # valid columns in prefix
    # consistent iff every valid column matches: #valid == #(valid & eq)
    nvalid = n("ReduceSum", [base, ax3], (1, 1, 1, 1), F16, keepdims=1)
    neq = n("ReduceSum", [n("Mul", [base, eqcol], Scol, F16), ax3],
            (1, 1, 1, 1), F16, keepdims=1)
    cons = n("Cast", [n("Equal", [nvalid, neq], (1, 1, 1, 1), BOOL)],
             (1, 1, 1, 1), F16, to=F16)
    cons_parts.append(n("Reshape", [cons, ini([1], np.int64)], (1,), F16))

consv = n("Concat", cons_parts, (C,), F16, axis=0)
pidx = n("ArgMax", [consv], (1,), I64, axis=0, keepdims=1)
p = n("Add", [pidx, onei], (1,), I64)                # smallest period

idxout = n("Mod", [iotaCi, p], (C,), I64)            # c mod p
tiled = n("Gather", [Vh, idxout], Sv, F16, axis=3)
VOp = n("Pad", [tiled, pad30], (1, 1, 30, 30), F16)
n("Equal", [VOp, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task343",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task343_tiling.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task343_tiling.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task343.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task343_tiling.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()
