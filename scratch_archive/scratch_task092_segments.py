"""task092: same-color dot pairs draw connecting segments
(numpy-verified 265/265; semantics = banked 49-node channel-parallel
model). Per color: if all dots share a row -> horizontal segment
min..max col; share a column -> vertical; single dots ignored.
Vertical segments paint over horizontal over input.

Golf vs banked (46141): keep the channel-vectorized scalar machinery
((1,10,1,1) ArgMax first/last extents — select_last_index trick) but
NEVER materialize (1,10,30,30) planes: segment planes are built as
f16 EINSUM CHANNEL CONTRACTIONS "bcry,bcyx->byrx" of gated (1,10,30,1)
row masks x (1,10,1,30) col masks with V1 values (1..10) baked into
one factor. Channel 0 self-neutralizes (paints V1=1 = empty). Full
30-frame (grids reach 30), no Pad needed.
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


arangeW = ini(np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1))
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
valv = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16, name="valv")
zerof = ini(np.float32(0.0))
halfh = ini(np.float16(0.5), np.float16)
oneh = ini(np.float16(1.0), np.float16)
iotaR = ini(np.arange(N, dtype=np.float16).reshape(1, 1, N, 1),
            np.float16)
iotaC = ini(np.arange(N, dtype=np.float16).reshape(1, 1, 1, N),
            np.float16)

CS = (1, 10, 1, 1)

V = n("Conv", ["input", arangeW], (1, 1, N, N))
V1h = n("Cast", [V], (1, 1, N, N), F16, to=F16)

rowany = n("ReduceMax", ["input"], (1, 10, N, 1), F32, axes=[3],
           keepdims=1)
colany = n("ReduceMax", ["input"], (1, 10, 1, N), F32, axes=[2],
           keepdims=1)
has16 = n("Cast", [n("Greater", [n("ReduceMax", [rowany], CS, F32,
          axes=[2], keepdims=1), zerof], CS, BOOL)], CS, F16, to=F16)


def ext(plane, axis, last):
    a = n("ArgMax", [plane], CS, I64, axis=axis, keepdims=1,
          select_last_index=last)
    return n("Cast", [a], CS, F16, to=F16)


r0f = ext(rowany, 2, 0)
r1f = ext(rowany, 2, 1)
c0f = ext(colany, 3, 0)
c1f = ext(colany, 3, 1)

eqr16 = n("Cast", [n("Equal", [r0f, r1f], CS, BOOL)], CS, F16, to=F16)
eqc16 = n("Cast", [n("Equal", [c0f, c1f], CS, BOOL)], CS, F16, to=F16)
isv16 = n("Mul", [n("Mul", [eqc16, n("Sub", [oneh, eqr16], CS, F16)],
                    CS, F16), has16], CS, F16)
ish16 = n("Mul", [n("Mul", [eqr16, n("Sub", [oneh, eqc16], CS, F16)],
                    CS, F16), has16], CS, F16)

# vertical: rows r0..r1 at col c0, value = color+1
rowin16 = n("Cast", [n("And", [n("GreaterOrEqual", [iotaR, r0f],
            (1, 10, N, 1), BOOL), n("LessOrEqual", [iotaR, r1f],
            (1, 10, N, 1), BOOL)], (1, 10, N, 1), BOOL)],
            (1, 10, N, 1), F16, to=F16)
rowg = n("Mul", [rowin16, isv16], (1, 10, N, 1), F16)
colpick16 = n("Cast", [n("Equal", [iotaC, c0f], (1, 10, 1, N), BOOL)],
              (1, 10, 1, N), F16, to=F16)
colpv = n("Mul", [colpick16, valv], (1, 10, 1, N), F16)
Vvert = n("Einsum", [rowg, colpv], (1, 1, N, N), F16,
          equation="bcry,bcyx->byrx")

# horizontal: cols c0..c1 at row r0
colin16 = n("Cast", [n("And", [n("GreaterOrEqual", [iotaC, c0f],
            (1, 10, 1, N), BOOL), n("LessOrEqual", [iotaC, c1f],
            (1, 10, 1, N), BOOL)], (1, 10, 1, N), BOOL)],
            (1, 10, 1, N), F16, to=F16)
colg = n("Mul", [colin16, ish16], (1, 10, 1, N), F16)
rowpick16 = n("Cast", [n("Equal", [iotaR, r0f], (1, 10, N, 1), BOOL)],
              (1, 10, N, 1), F16, to=F16)
rowpv = n("Mul", [rowpick16, valv], (1, 10, N, 1), F16)
Vhoriz = n("Einsum", [rowpv, colg], (1, 1, N, N), F16,
           equation="bcry,bcyx->byrx")

hb = n("Greater", [Vhoriz, halfh], (1, 1, N, N), BOOL)
vb = n("Greater", [Vvert, halfh], (1, 1, N, N), BOOL)
VOa = n("Where", [hb, Vhoriz, V1h], (1, 1, N, N), F16)
VOb = n("Where", [vb, Vvert, VOa], (1, 1, N, N), F16)
n("Equal", [VOb, pal1], (1, 10, N, N), BOOL, out="output")

graph = H.make_graph(
    nodes, "task092",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task092_segments.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task092_segments.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task092.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task092_segments.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()
