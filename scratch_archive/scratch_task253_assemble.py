"""task253: four L-tromino pieces (distinct colors, 2x2 bboxes, 3 cells) on
13x13; output 4x4 = pieces assembled, each in the corner OPPOSITE its empty
bbox cell. Verified 265/265.

Per-piece pipeline (4x, all tiny): rank present colors by channel CumSum;
sel one-hot -> ch/r0/c0 scalars; dynamic 3-axis Slice (1,1,2,2) crop (16B);
quadrant from row0/col0 sums (top = 4-2*rowsum0 etc); place via dynamic-pads
Pad to (1,1,4,4); Mul by color; sum pieces. Equal palette at 4x4 (160B) +
free bool-Pad. Profiles (1,10,30,1)x2 dominate (~2.4K).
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


ax23 = ini([2, 3], np.int64)
ax123 = ini([1, 2, 3], np.int64)
ax1v = ini([1], np.int64)
ax1s = ini(1, np.int64)         # scalar axis for CumSum
chiota = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
nzm = ini(np.array([0] + [1]*9, np.float32).reshape(1, 10, 1, 1))
chalf = ini([0.5])
c1f = ini([1.0]); c2f = ini([2.0]); c4f = ini([4.0])
sh1 = ini([1], np.int64)
ext122 = ini([1, 2, 2], np.int64)
z2 = ini([0, 0], np.int64)
s01 = ini([0], np.int64); e11 = ini([1], np.int64)
ax2v = ini([2], np.int64); ax3v = ini([3], np.int64)
padsb = ini([0, 0, 0, 0, 0, 0, 26, 26], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

counts = n("ReduceSum", ["input", ax23], (1, 10, 1, 1), keepdims=1)
presb = n("Greater", [counts, chalf], (1, 10, 1, 1), BOOL)
presf = n("Cast", [presb], (1, 10, 1, 1), to=F32)
pnz = n("Mul", [presf, nzm], (1, 10, 1, 1))
pnzb = n("Greater", [pnz, chalf], (1, 10, 1, 1), BOOL)
cs = n("CumSum", [pnz, ax1s], (1, 10, 1, 1))

rprof = n("ReduceMax", ["input"], (1, 10, 30, 1), axes=[3], keepdims=1)
cprof = n("ReduceMax", ["input"], (1, 10, 1, 30), axes=[2], keepdims=1)
r0 = n("ArgMax", [rprof], (1, 10, 1, 1), I64, axis=2, keepdims=1)
c0 = n("ArgMax", [cprof], (1, 10, 1, 1), I64, axis=3, keepdims=1)
r0f = n("Cast", [r0], (1, 10, 1, 1), to=F32)
c0f = n("Cast", [c0], (1, 10, 1, 1), to=F32)

V = None
for p in (1.0, 2.0, 3.0, 4.0):
    pc = ini([p])
    eqp = n("Equal", [cs, pc], (1, 10, 1, 1), BOOL)
    selb = n("And", [eqp, pnzb], (1, 10, 1, 1), BOOL)
    self_ = n("Cast", [selb], (1, 10, 1, 1), to=F32)

    def pick(x):
        return n("ReduceSum", [n("Mul", [x, self_], (1, 10, 1, 1)), ax1v],
                 (1, 1, 1, 1), keepdims=1)

    chp = pick(chiota)
    r0p = pick(r0f)
    c0p = pick(c0f)

    def i1(x):
        return n("Reshape", [n("Cast", [x], (1, 1, 1, 1), I64, to=I64), sh1],
                 (1,), I64)

    st = n("Concat", [i1(chp), i1(r0p), i1(c0p)], (3,), I64, axis=0)
    en = n("Add", [st, ext122], (3,), I64)
    crop = n("Slice", ["input", st, en, ax123], (1, 1, 2, 2))
    rs0 = n("ReduceSum", [n("Slice", [crop, s01, e11, ax2v], (1, 1, 1, 2)),
                          ax23], (1, 1, 1, 1), keepdims=1)
    cs0 = n("ReduceSum", [n("Slice", [crop, s01, e11, ax3v], (1, 1, 2, 1)),
                          ax23], (1, 1, 1, 1), keepdims=1)
    top = n("Sub", [c4f, n("Mul", [rs0, c2f], (1, 1, 1, 1))], (1, 1, 1, 1))
    bot = n("Sub", [c2f, top], (1, 1, 1, 1))
    lef = n("Sub", [c4f, n("Mul", [cs0, c2f], (1, 1, 1, 1))], (1, 1, 1, 1))
    rig = n("Sub", [c2f, lef], (1, 1, 1, 1))
    pads = n("Concat", [z2, i1(top), i1(lef), z2, i1(bot), i1(rig)],
             (8,), I64, axis=0)
    cv = n("Mul", [crop, chp], (1, 1, 2, 2))
    placed = n("Pad", [cv, pads], (1, 1, 4, 4))
    V = placed if V is None else n("Add", [V, placed], (1, 1, 4, 4))

Vh = n("Cast", [V], (1, 1, 4, 4), F16, to=F16)
eq = n("Equal", [Vh, pal], (1, 10, 4, 4), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task253",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task253_assemble.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task253_assemble.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task253.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task253_assemble.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
