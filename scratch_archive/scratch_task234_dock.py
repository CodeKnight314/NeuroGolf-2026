"""task234: two colors — a SOLID static rect and a mover (solid core + 1-wide
rope pointing at the static). Output: rope removed, core docked flush
against the static block. Verified 266/266. Grids <= 20x20.

Everything reduces to TWO interval-mask rectangles (cores/statics all solid):
- discriminate: solid iff bbox-area == cellcount (per-channel, from shared
  profile ArgMaxes + counts); mover = present & nonsolid.
- orientation = |d-rows| > |d-cols| of bbox centers; core extent along the
  rope axis = rows (cols) with mover-count >= 2 (Gather the mover channel
  from the (1,10,30,1) ReduceSum profiles); cross extent = mover bbox.
- dock: lo = Where(staticAfter, static_lo - len, static_hi + 1).
- V = static-rect + mover-rect as broadcast products of 1-D interval
  vectors ((x-a)(x-b)<=0 trick) at a 20x20 canvas; +100 sentinels;
  Pad(value=100); free Equal.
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


K = 20
ax23 = ini([2, 3], np.int64)
ax1v = ini([1], np.int64)
chiota = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
nzm = ini(np.array([0] + [1]*9, np.float32).reshape(1, 10, 1, 1))
chalf = ini([0.5]); c1f = ini([1.0]); c15 = ini([1.5])
zf = ini([0.0])
sh1 = ini([1], np.int64)
iKr = ini(np.arange(K, dtype=np.float32).reshape(1, 1, K, 1))
iKc = ini(np.arange(K, dtype=np.float32).reshape(1, 1, 1, K))
iKrh = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
iKch = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
c100h = ini([100.0], np.float16)
padsf = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
c100s = ini(np.float16(100.0), np.float16)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

# shared profiles
rprof = n("ReduceMax", ["input"], (1, 10, 30, 1), axes=[3], keepdims=1)
cprof = n("ReduceMax", ["input"], (1, 10, 1, 30), axes=[2], keepdims=1)
rowsums = n("ReduceSum", ["input", ini([3], np.int64)], (1, 10, 30, 1),
            keepdims=1)
colsums = n("ReduceSum", ["input", ini([2], np.int64)], (1, 10, 1, 30),
            keepdims=1)
counts = n("ReduceSum", ["input", ax23], (1, 10, 1, 1), keepdims=1)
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

hgt = n("Add", [n("Sub", [r1f, r0f], (1, 10, 1, 1)), c1f], (1, 10, 1, 1))
wdt = n("Add", [n("Sub", [c1f_, c0f], (1, 10, 1, 1)), c1f], (1, 10, 1, 1))
area = n("Mul", [hgt, wdt], (1, 10, 1, 1))
presb = n("Greater", [counts, chalf], (1, 10, 1, 1), BOOL)
presf = n("Cast", [presb], (1, 10, 1, 1), to=F32)
pnz = n("Mul", [presf, nzm], (1, 10, 1, 1))
solidb = n("Equal", [area, counts], (1, 10, 1, 1), BOOL)
solidf = n("Cast", [solidb], (1, 10, 1, 1), to=F32)
mf = n("Mul", [pnz, n("Sub", [c1f, solidf], (1, 10, 1, 1))], (1, 10, 1, 1))
sf = n("Mul", [pnz, solidf], (1, 10, 1, 1))


def pick(x, sel):
    return n("ReduceSum", [n("Mul", [x, sel], (1, 10, 1, 1)), ax1v],
             (1, 1, 1, 1), keepdims=1)


mcol = pick(chiota, mf); scol = pick(chiota, sf)
mr0 = pick(r0f, mf); mr1 = pick(r1f, mf)
mc0 = pick(c0f, mf); mc1 = pick(c1f_, mf)
sr0 = pick(r0f, sf); sr1 = pick(r1f, sf)
sc0 = pick(c0f, sf); sc1 = pick(c1f_, sf)

mi = n("Reshape", [n("Cast", [pick(chiota, mf)], (1, 1, 1, 1), I64,
                     to=I64), sh1], (1,), I64)
mrcnt = n("Gather", [rowsums, mi], (1, 1, 30, 1), axis=1)
mccnt = n("Gather", [colsums, mi], (1, 1, 1, 30), axis=1)
crb = n("Cast", [n("GreaterOrEqual", [mrcnt, c15], (1, 1, 30, 1), BOOL)],
        (1, 1, 30, 1), to=F32)
ccb = n("Cast", [n("GreaterOrEqual", [mccnt, c15], (1, 1, 1, 30), BOOL)],
        (1, 1, 1, 30), to=F32)
cr0 = n("Cast", [n("ArgMax", [crb], (1, 1, 1, 1), I64, axis=2, keepdims=1)],
        (1, 1, 1, 1), to=F32)
cr1 = n("Cast", [n("ArgMax", [crb], (1, 1, 1, 1), I64, axis=2, keepdims=1,
                   select_last_index=1)], (1, 1, 1, 1), to=F32)
cc0 = n("Cast", [n("ArgMax", [ccb], (1, 1, 1, 1), I64, axis=3, keepdims=1)],
        (1, 1, 1, 1), to=F32)
cc1 = n("Cast", [n("ArgMax", [ccb], (1, 1, 1, 1), I64, axis=3, keepdims=1,
                   select_last_index=1)], (1, 1, 1, 1), to=F32)
chh = n("Add", [n("Sub", [cr1, cr0], (1, 1, 1, 1)), c1f], (1, 1, 1, 1))
cww = n("Add", [n("Sub", [cc1, cc0], (1, 1, 1, 1)), c1f], (1, 1, 1, 1))

dr = n("Sub", [n("Add", [sr0, sr1], (1, 1, 1, 1)),
               n("Add", [mr0, mr1], (1, 1, 1, 1))], (1, 1, 1, 1))
dc = n("Sub", [n("Add", [sc0, sc1], (1, 1, 1, 1)),
               n("Add", [mc0, mc1], (1, 1, 1, 1))], (1, 1, 1, 1))
vertb = n("Greater", [n("Abs", [dr], (1, 1, 1, 1)),
                      n("Abs", [dc], (1, 1, 1, 1))], (1, 1, 1, 1), BOOL)
drpos = n("Greater", [dr, zf], (1, 1, 1, 1), BOOL)
dcpos = n("Greater", [dc, zf], (1, 1, 1, 1), BOOL)
# vertical dock rows
vlo = n("Where", [drpos, n("Sub", [sr0, chh], (1, 1, 1, 1)),
                  n("Add", [sr1, c1f], (1, 1, 1, 1))], (1, 1, 1, 1))
vhi = n("Add", [vlo, n("Sub", [chh, c1f], (1, 1, 1, 1))], (1, 1, 1, 1))
# horizontal dock cols
hlo = n("Where", [dcpos, n("Sub", [sc0, cww], (1, 1, 1, 1)),
                  n("Add", [sc1, c1f], (1, 1, 1, 1))], (1, 1, 1, 1))
hhi = n("Add", [hlo, n("Sub", [cww, c1f], (1, 1, 1, 1))], (1, 1, 1, 1))
rowlo = n("Where", [vertb, vlo, cr0], (1, 1, 1, 1))
rowhi = n("Where", [vertb, vhi, cr1], (1, 1, 1, 1))
collo = n("Where", [vertb, mc0, hlo], (1, 1, 1, 1))
colhi = n("Where", [vertb, mc1, hhi], (1, 1, 1, 1))


def interval(iota, lo, hi, shape):
    q = n("Mul", [n("Sub", [iota, lo], shape), n("Sub", [iota, hi], shape)],
          shape)
    b = n("LessOrEqual", [q, zf], shape, BOOL)
    return n("Cast", [b], shape, F16, to=F16)


sAr = interval(iKr, sr0, sr1, (1, 1, K, 1))
sAc = interval(iKc, sc0, sc1, (1, 1, 1, K))
sch = n("Cast", [scol], (1, 1, 1, 1), F16, to=F16)
sAcv = n("Mul", [sAc, sch], (1, 1, 1, K), F16)
VA = n("Mul", [sAr, sAcv], (1, 1, K, K), F16)
mAr = interval(iKr, rowlo, rowhi, (1, 1, K, 1))
mAc = interval(iKc, collo, colhi, (1, 1, 1, K))
mch = n("Cast", [mcol], (1, 1, 1, 1), F16, to=F16)
mAcv = n("Mul", [mAc, mch], (1, 1, 1, K), F16)
VB = n("Mul", [mAr, mAcv], (1, 1, K, K), F16)
V = n("Add", [VA, VB], (1, 1, K, K), F16)

rocc = n("ReduceMax", ["input"], (1, 1, 30, 1), axes=[1, 3], keepdims=1)
cocc = n("ReduceMax", ["input"], (1, 1, 1, 30), axes=[1, 2], keepdims=1)
Hf = n("ReduceSum", [rocc, ax23], (1, 1, 1, 1), keepdims=1)
Wf = n("ReduceSum", [cocc, ax23], (1, 1, 1, 1), keepdims=1)
Hh = n("Cast", [Hf], (1, 1, 1, 1), F16, to=F16)
Wh = n("Cast", [Wf], (1, 1, 1, 1), F16, to=F16)
rge = n("GreaterOrEqual", [iKrh, Hh], (1, 1, K, 1), BOOL)
rgef = n("Cast", [rge], (1, 1, K, 1), F16, to=F16)
r100 = n("Mul", [rgef, c100h], (1, 1, K, 1), F16)
cge = n("GreaterOrEqual", [iKch, Wh], (1, 1, 1, K), BOOL)
cgef = n("Cast", [cge], (1, 1, 1, K), F16, to=F16)
c100c = n("Mul", [cgef, c100h], (1, 1, 1, K), F16)
V1 = n("Add", [V, r100], (1, 1, K, K), F16)
V2 = n("Add", [V1, c100c], (1, 1, K, K), F16)
V30 = n("Pad", [V2, padsf, c100s], (1, 1, 30, 30), F16)
n("Equal", [V30, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task234",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task234_dock.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task234_dock.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task234.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task234_dock.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
