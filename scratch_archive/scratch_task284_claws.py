"""task284: facing claws (semantics = banked 125-node model). Two dots
on a shared row (or column). half = (dist-2)//2; near wall = near dot
+ half; far wall = near wall + 3. Per arm: stem line (dot to its
wall), 5-wide crossbar at the wall (+-2 perpendicular), 2-cell hooks
on the outer rows/cols pointing inward. Output = claws only (input
dots covered by stems), colors = each dot's color.

Golf vs banked (62853): colors BAKED INTO VECTORS before outer
products — per geometric term one f16 plane (vector x value-vector)
instead of per-arm bool masks + uint8 Where chains + int64 ArgMax
label planes (7200B x2) + (1,10,30,30) Equal assembly.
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
onesW = ini(np.ones((1, 10, 1, 1), np.float32))
halff = ini(np.float32(0.5))
halfh = ini(np.float16(0.5), np.float16)
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
i29 = ini(np.int64(29), np.int64)
i1 = ini(np.int64(1), np.int64)
i2 = ini(np.int64(2), np.int64)
i3 = ini(np.int64(3), np.int64)
rev30 = ini(np.arange(N - 1, -1, -1, dtype=np.int64), np.int64)
iotaR = ini(np.arange(N, dtype=np.int64).reshape(1, 1, N, 1), np.int64)
iotaC = ini(np.arange(N, dtype=np.int64).reshape(1, 1, 1, N), np.int64)
sh30 = ini([30], np.int64)

V = n("Conv", ["input", arangeW], (1, 1, N, N))
Vh = n("Cast", [V], (1, 1, N, N), F16, to=F16)
Occ = n("Conv", ["input", onesW], (1, 1, N, N))
Occh = n("Cast", [Occ], (1, 1, N, N), F16, to=F16)

rowa = n("Cast", [n("Greater", [n("Reshape", [n("ReduceMax", [V],
         (1, 1, N, 1), F32, axes=[3], keepdims=1), sh30], (N,), F32),
         halff], (N,), BOOL)], (N,), F32, to=F32)
cola = n("Cast", [n("Greater", [n("Reshape", [n("ReduceMax", [V],
         (1, 1, 1, N), F32, axes=[2], keepdims=1), sh30], (N,), F32),
         halff], (N,), BOOL)], (N,), F32, to=F32)
top_r = n("ArgMax", [rowa], (1,), I64, axis=0, keepdims=1)
left_c = n("ArgMax", [cola], (1,), I64, axis=0, keepdims=1)
bot_r = n("Sub", [i29, n("ArgMax", [n("Gather", [rowa, rev30], (N,),
          F32, axis=0)], (1,), I64, axis=0, keepdims=1)], (1,), I64)
rgt_c = n("Sub", [i29, n("ArgMax", [n("Gather", [cola, rev30], (N,),
          F32, axis=0)], (1,), I64, axis=0, keepdims=1)], (1,), I64)

same_row = n("Equal", [top_r, bot_r], (1,), BOOL)
same_col = n("Equal", [left_c, rgt_c], (1,), BOOL)
sr16 = n("Cast", [same_row], (1,), F16, to=F16)
sc16 = n("Cast", [same_col], (1,), F16, to=F16)


def cell_val(r, c):
    g1 = n("Gather", [Vh, r], (1, 1, 1, N), F16, axis=2)
    return n("Gather", [g1, c], (1, 1, 1, 1), F16, axis=3)


lval = cell_val(top_r, left_c)   # left dot / top dot
rval = cell_val(top_r, rgt_c)    # right dot
bval = cell_val(bot_r, left_c)   # bottom dot

h_dist = n("Sub", [rgt_c, left_c], (1,), I64)
v_dist = n("Sub", [bot_r, top_r], (1,), I64)
h_half = n("Div", [n("Sub", [h_dist, i2], (1,), I64), i2], (1,), I64)
v_half = n("Div", [n("Sub", [v_dist, i2], (1,), I64), i2], (1,), I64)
lw = n("Add", [left_c, h_half], (1,), I64)        # left wall col
rw = n("Add", [lw, i3], (1,), I64)                # right wall col
tw = n("Add", [top_r, v_half], (1,), I64)         # top wall row
bw = n("Add", [tw, i3], (1,), I64)                # bottom wall row


def vec_eq(iota, s, shape):
    return n("Equal", [iota, s], shape, BOOL)


def vec_rng(iota, lo, hi, shape):
    return n("And", [n("GreaterOrEqual", [iota, lo], shape, BOOL),
                     n("LessOrEqual", [iota, hi], shape, BOOL)],
             shape, BOOL)


def f16v(b, shape):
    return n("Cast", [b], shape, F16, to=F16)


def addv(a, b, shape):
    return n("Add", [a, b], shape, F16)


def mulv(a, s, shape):
    return n("Mul", [a, s], shape, F16)


RS = (1, 1, N, 1)
CS = (1, 1, 1, N)

# ---- horizontal case (same_row): claws along the row ----
# stems: row==top_r, cols [left_c..lw] color L, [rw..rgt_c] color R
stem_cols = addv(mulv(f16v(vec_rng(iotaC, left_c, lw, CS), CS), lval,
                      CS),
                 mulv(f16v(vec_rng(iotaC, rw, rgt_c, CS), CS), rval,
                      CS), CS)
row_eq16 = f16v(vec_eq(iotaR, top_r, RS), RS)
P1 = n("Mul", [row_eq16, stem_cols], (1, 1, N, N), F16)
# walls: col==lw (L) / col==rw (R), rows top_r-2..top_r+2
wall_cols = addv(mulv(f16v(vec_eq(iotaC, lw, CS), CS), lval, CS),
                 mulv(f16v(vec_eq(iotaC, rw, CS), CS), rval, CS), CS)
rm2 = n("Sub", [top_r, i2], (1,), I64)
rp2 = n("Add", [top_r, i2], (1,), I64)
rspan16 = f16v(vec_rng(iotaR, rm2, rp2, RS), RS)
P2 = n("Mul", [rspan16, wall_cols], (1, 1, N, N), F16)
# hooks: rows {top_r-2, top_r+2}, cols [lw..lw+1] L / [rw-1..rw] R
lwp1 = n("Add", [lw, i1], (1,), I64)
rwm1 = n("Sub", [rw, i1], (1,), I64)
hook_cols = addv(mulv(f16v(vec_rng(iotaC, lw, lwp1, CS), CS), lval,
                      CS),
                 mulv(f16v(vec_rng(iotaC, rwm1, rw, CS), CS), rval,
                      CS), CS)
outer_rows16 = f16v(n("Or", [vec_eq(iotaR, rm2, RS),
                             vec_eq(iotaR, rp2, RS)], RS, BOOL), RS)
P3 = n("Mul", [outer_rows16, hook_cols], (1, 1, N, N), F16)
PH = n("Max", [n("Max", [P1, P2], (1, 1, N, N), F16), P3],
       (1, 1, N, N), F16)
PHg = n("Mul", [PH, sr16], (1, 1, N, N), F16)

# ---- vertical case (same_col): claws along the column ----
stem_rows = addv(mulv(f16v(vec_rng(iotaR, top_r, tw, RS), RS), lval,
                      RS),
                 mulv(f16v(vec_rng(iotaR, bw, bot_r, RS), RS), bval,
                      RS), RS)
col_eq16 = f16v(vec_eq(iotaC, left_c, CS), CS)
Q1 = n("Mul", [stem_rows, col_eq16], (1, 1, N, N), F16)
wall_rows = addv(mulv(f16v(vec_eq(iotaR, tw, RS), RS), lval, RS),
                 mulv(f16v(vec_eq(iotaR, bw, RS), RS), bval, RS), RS)
cm2 = n("Sub", [left_c, i2], (1,), I64)
cp2 = n("Add", [left_c, i2], (1,), I64)
cspan16 = f16v(vec_rng(iotaC, cm2, cp2, CS), CS)
Q2 = n("Mul", [wall_rows, cspan16], (1, 1, N, N), F16)
twp1 = n("Add", [tw, i1], (1,), I64)
bwm1 = n("Sub", [bw, i1], (1,), I64)
hook_rows = addv(mulv(f16v(vec_rng(iotaR, tw, twp1, RS), RS), lval,
                      RS),
                 mulv(f16v(vec_rng(iotaR, bwm1, bw, RS), RS), bval,
                      RS), RS)
outer_cols16 = f16v(n("Or", [vec_eq(iotaC, cm2, CS),
                             vec_eq(iotaC, cp2, CS)], CS, BOOL), CS)
Q3 = n("Mul", [hook_rows, outer_cols16], (1, 1, N, N), F16)
PV = n("Max", [n("Max", [Q1, Q2], (1, 1, N, N), F16), Q3],
       (1, 1, N, N), F16)
PVg = n("Mul", [PV, sc16], (1, 1, N, N), F16)

V2 = n("Max", [PHg, PVg], (1, 1, N, N), F16)
V2g = n("Mul", [V2, Occh], (1, 1, N, N), F16)
V3 = n("Add", [V2g, Occh], (1, 1, N, N), F16)
n("Equal", [V3, pal1], (1, 10, N, N), BOOL, out="output")

graph = H.make_graph(
    nodes, "task284",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task284_claws.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task284_claws.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task284.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task284_claws.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()
