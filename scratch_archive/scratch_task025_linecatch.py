"""task025: grids contain full-row/full-col LINES (1-4, distinct colors) and
scattered single cells. Each scattered cell of a line color moves along the
perpendicular to sit adjacent to its line (on its own side); other scattered
cells vanish; lines stay. Row-lines take precedence when a color has both.
Verified 266/266 (min line separation 6 -> no target collisions).

Channel-batched design, both orientations computed and summed (the inactive
orientation contributes zeros):
- per-channel line row: rowfull = Equal(rowsums, W); ra = ArgMax; le = any.
- above/below counts per (ch, col) via BATCHED MatMul: (1,10,1,30) masks
  [r<ra] / [r>ra]&le  @  input (1,10,30,30) -> (1,10,1,30); clip; *ch.
- placement WITHOUT 2-D scatter: T = Concat(zeros, aboveV, belowV, 100s)
  (1,1,22,30) f16; rowmap (30,) built by chained ScatterND on a (33,)
  vector (targets ra-1 -> 1+ch, ra+1 -> 11+ch, absent -> trash slot 32,
  rows >= H -> sentinel 21 via Where); G = Gather(T, rowmap, axis=2)
  -> (1,1,30,30) f16 = projections + sentinels in ONE op.
- line values as 1-D broadcast adds (rowlineval (1,1,30,1)); off-grid line
  spill self-erases on the +100 sentinels (pal junk-proof).
- col orientation mirrored, per-channel gated by NOT(row-line exists);
  V = rowG + colG + rowlines + collines; Equal(V, pal) = free output.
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


ax23 = ini([2, 3], np.int64)
ax13 = ini([1, 3], np.int64)
ax12 = ini([1, 2], np.int64)
ax1v = ini([1], np.int64)
chalf = ini([0.5])
c1f = ini([1.0]); c32f = ini([32.0])
chio16 = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)
chp1 = ini(np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1))
nzm = ini(np.array([0] + [1]*9, np.float32).reshape(1, 10, 1, 1))
chp11 = ini(np.arange(11, 21, dtype=np.float32).reshape(1, 10, 1, 1))
i30row = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30))
i30col = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1))
i30v = ini(np.arange(30, dtype=np.float32))
z33 = ini(np.zeros(33, np.float32))
zrow = ini(np.zeros((1, 1, 1, 30), np.float16), np.float16)
crow100 = ini(np.full((1, 1, 1, 30), 100.0, np.float16), np.float16)
zcol = ini(np.zeros((1, 1, 30, 1), np.float16), np.float16)
ccol100 = ini(np.full((1, 1, 30, 1), 100.0, np.float16), np.float16)
c21f = ini([21.0])
sh10 = ini([10], np.int64)
sh101 = ini([10, 1], np.int64)
s0v = ini([0], np.int64); e30v = ini([30], np.int64); ax0v = ini([0], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

# grid dims
rocc = n("ReduceMax", ["input"], (1, 1, 30, 1), axes=[1, 3], keepdims=1)
cocc = n("ReduceMax", ["input"], (1, 1, 1, 30), axes=[1, 2], keepdims=1)
Hf = n("ReduceSum", [rocc, ax23], (1, 1, 1, 1), keepdims=1)
Wf = n("ReduceSum", [cocc, ax23], (1, 1, 1, 1), keepdims=1)

rowsums = n("ReduceSum", ["input", ini([3], np.int64)], (1, 10, 30, 1),
            keepdims=1)
colsums = n("ReduceSum", ["input", ini([2], np.int64)], (1, 10, 1, 30),
            keepdims=1)


def orientation(sums, full_len, vert, gate=None):
    """vert=True: row-lines (sums (1,10,30,1)). Returns G (1,1,30,30) f16,
    lineval 1-D f16, and per-channel line-exists bool (1,10,1,1) f32."""
    sh_s = (1, 10, 30, 1) if vert else (1, 10, 1, 30)
    ax_red = 2 if vert else 3
    fullb = n("Equal", [sums, full_len], sh_s, BOOL)
    fullh = n("Cast", [fullb], sh_s, F16, to=F16)
    ra = n("ArgMax", [fullh], (1, 10, 1, 1), I64, axis=ax_red, keepdims=1)
    raf = n("Cast", [ra], (1, 10, 1, 1), to=F32)
    lef0 = n("ReduceMax", [n("Cast", [fullb], sh_s, to=F32)], (1, 10, 1, 1),
             axes=[ax_red], keepdims=1)
    lef = n("Mul", [lef0, nzm], (1, 10, 1, 1))   # ch0 'lines' = empty cols/rows
    if gate is not None:                       # suppress if row-line exists
        lef = n("Mul", [lef, gate], (1, 10, 1, 1))
    leb = n("Greater", [lef, chalf], (1, 10, 1, 1), BOOL)
    iv = i30row if vert else i30col            # mask runs along the LINE axis
    sh_m = (1, 10, 1, 30) if vert else (1, 10, 30, 1)
    am0 = n("Less", [iv, raf], sh_m, BOOL)
    amb = n("And", [am0, leb], sh_m, BOOL)
    amf = n("Cast", [amb], sh_m, to=F32)
    bm0 = n("Greater", [iv, raf], sh_m, BOOL)
    bmb = n("And", [bm0, leb], sh_m, BOOL)
    bmf = n("Cast", [bmb], sh_m, to=F32)
    if vert:
        above = n("MatMul", [amf, "input"], (1, 10, 1, 30))
        below = n("MatMul", [bmf, "input"], (1, 10, 1, 30))
        sh_v = (1, 10, 1, 30)
        sh_r = ini([1, 1, 10, 30], np.int64)
    else:
        above = n("MatMul", ["input", amf], (1, 10, 30, 1))
        below = n("MatMul", ["input", bmf], (1, 10, 30, 1))
        sh_v = (1, 10, 30, 1)
        sh_r = ini([1, 1, 30, 10], np.int64)

    def val(cnts):
        b = n("Greater", [cnts, chalf], sh_v, BOOL)
        h = n("Cast", [b], sh_v, F16, to=F16)
        return n("Mul", [h, chio16], sh_v, F16)

    if vert:
        # (1,10,1,30) -> (1,1,10,30): flat order [ch][col] matches, reshape ok
        aV = n("Reshape", [val(above), sh_r], (1, 1, 10, 30), F16)
        bV = n("Reshape", [val(below), sh_r], (1, 1, 10, 30), F16)
    else:
        # (1,10,30,1) -> (1,1,30,10) needs [row][ch]: transpose, not reshape
        aV = n("Transpose", [val(above)], (1, 1, 30, 10), F16,
               perm=[0, 3, 2, 1])
        bV = n("Transpose", [val(below)], (1, 1, 30, 10), F16,
               perm=[0, 3, 2, 1])
    if vert:
        T = n("Concat", [zrow, aV, bV, crow100], (1, 1, 22, 30), F16, axis=2)
    else:
        T = n("Concat", [zcol, aV, bV, ccol100], (1, 1, 30, 22), F16, axis=3)

    # rowmap via chained ScatterND on a (33,) vector
    one_m = n("Sub", [c1f, lef], (1, 10, 1, 1))
    trash = n("Mul", [one_m, c32f], (1, 10, 1, 1))

    def sidx(target):                          # target (1,10,1,1) f32
        tg = n("Mul", [target, lef], (1, 10, 1, 1))
        tc = n("Max", [tg, ini([0.0])], (1, 10, 1, 1))
        ti = n("Add", [tc, trash], (1, 10, 1, 1))
        return n("Reshape", [n("Cast", [ti], (1, 10, 1, 1), I64, to=I64),
                             sh101], (10, 1), I64)

    ram1 = n("Sub", [raf, c1f], (1, 10, 1, 1))
    rap1 = n("Add", [raf, c1f], (1, 10, 1, 1))
    updA = n("Reshape", [n("Mul", [chp1, lef], (1, 10, 1, 1)), sh10],
             (10,))
    updB = n("Reshape", [n("Mul", [chp11, lef], (1, 10, 1, 1)), sh10],
             (10,))
    s1 = n("ScatterND", [z33, sidx(ram1), updA], (33,))
    s2 = n("ScatterND", [s1, sidx(rap1), updB], (33,))
    rm30 = n("Slice", [s2, s0v, e30v, ax0v], (30,))
    lim = Hf if vert else Wf
    oge = n("GreaterOrEqual", [i30v, n("Reshape", [lim, ini([1], np.int64)],
                                       (1,))], (30,), BOOL)
    rmS = n("Where", [oge, c21f, rm30], (30,))
    rmi = n("Cast", [rmS], (30,), I32, to=I32)
    G = n("Gather", [T, rmi], (1, 1, 30, 30), F16, axis=2 if vert else 3)

    # line values along the orientation
    lv = n("ReduceSum", [n("Mul", [fullh, chio16], sh_s, F16), ax1v],
           (1, 1, 30, 1) if vert else (1, 1, 1, 30), F16, keepdims=1)
    return G, lv, lef


Gr, rowlv, leR = orientation(rowsums, Wf, True)
notR = n("Sub", [c1f, leR], (1, 10, 1, 1))
Gc, collv, _ = orientation(colsums, Hf, False, gate=notR)

V1 = n("Add", [Gr, Gc], (1, 1, 30, 30), F16)
V2 = n("Add", [V1, rowlv], (1, 1, 30, 30), F16)
V3 = n("Add", [V2, collv], (1, 1, 30, 30), F16)
n("Equal", [V3, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task025",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task025_linecatch.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task025_linecatch.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task025.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task025_linecatch.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
