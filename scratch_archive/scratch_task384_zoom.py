"""task384: 9x9 grid, one color-4 shape; output = 2x nearest-neighbor
upscale of its bbox crop. Verified 266/266 numpy; outputs <= 8x10 (canvas
18x18 covers any 9x9 shape).

ch4 mask slice (no value Conv — single color). bbox via profile ArgMax
(select_last for max edge). Upscale = the 107 double-Gather trick with
idx = min(r0 + floor(iota/2), 8). V = 4*G2 + 100 sentinels beyond 2h/2w;
Equal palette at 18x18; bool-Pad free output.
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


K = 18
ax123 = ini([1, 2, 3], np.int64)
s4 = ini([4, 0, 0], np.int64); e4 = ini([5, 9, 9], np.int64)
i18 = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
ci18 = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
c2h = ini([2.0], np.float16); c8h = ini([8.0], np.float16)
oneh = ini([1.0], np.float16); c4h = ini([4.0], np.float16)
c100h = ini([100.0], np.float16)
sh18 = ini([K], np.int64)
padsb = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

M9 = n("Slice", ["input", s4, e4, ax123], (1, 1, 9, 9))
Mh = n("Cast", [M9], (1, 1, 9, 9), F16, to=F16)
rp = n("ReduceMax", [Mh], (1, 1, 9, 1), F16, axes=[3], keepdims=1)
cp = n("ReduceMax", [Mh], (1, 1, 1, 9), F16, axes=[2], keepdims=1)
r0 = n("ArgMax", [rp], (1, 1, 1, 1), I64, axis=2, keepdims=1)
r1 = n("ArgMax", [rp], (1, 1, 1, 1), I64, axis=2, keepdims=1,
       select_last_index=1)
c0 = n("ArgMax", [cp], (1, 1, 1, 1), I64, axis=3, keepdims=1)
c1 = n("ArgMax", [cp], (1, 1, 1, 1), I64, axis=3, keepdims=1,
       select_last_index=1)
r0h = n("Cast", [r0], (1, 1, 1, 1), F16, to=F16)
r1h = n("Cast", [r1], (1, 1, 1, 1), F16, to=F16)
c0h = n("Cast", [c0], (1, 1, 1, 1), F16, to=F16)
c1h = n("Cast", [c1], (1, 1, 1, 1), F16, to=F16)
h2 = n("Mul", [n("Add", [n("Sub", [r1h, r0h], (1, 1, 1, 1), F16), oneh],
                 (1, 1, 1, 1), F16), c2h], (1, 1, 1, 1), F16)
w2 = n("Mul", [n("Add", [n("Sub", [c1h, c0h], (1, 1, 1, 1), F16), oneh],
                 (1, 1, 1, 1), F16), c2h], (1, 1, 1, 1), F16)


def upidx(base):
    dv = n("Div", [i18, c2h], (1, 1, K, 1), F16)
    fl = n("Floor", [dv], (1, 1, K, 1), F16)
    ad = n("Add", [fl, base], (1, 1, K, 1), F16)
    mn = n("Min", [ad, c8h], (1, 1, K, 1), F16)
    ii = n("Cast", [mn], (1, 1, K, 1), I64, to=I64)
    return n("Reshape", [ii, sh18], (K,), I64)


idxR = upidx(r0h)
idxC = upidx(c0h)
G1 = n("Gather", [Mh, idxR], (1, 1, K, 9), F16, axis=2)
G2 = n("Gather", [G1, idxC], (1, 1, K, K), F16, axis=3)
halfh = ini([0.5], np.float16)
zeroh = ini([0.0], np.float16)
nanh = ini([np.nan], np.float16)
G2b = n("Greater", [G2, halfh], (1, 1, K, K), BOOL)
w1 = n("Where", [G2b, c4h, zeroh], (1, 1, K, K), F16)
rgb = n("GreaterOrEqual", [i18, h2], (1, 1, K, 1), BOOL)
cgb = n("GreaterOrEqual", [ci18, w2], (1, 1, 1, K), BOOL)
outg = n("Or", [rgb, cgb], (1, 1, K, K), BOOL)
VN = n("Where", [outg, nanh, w1], (1, 1, K, K), F16)
VN30 = n("Pad", [VN, padsb, nanh], (1, 1, 30, 30), F16)
n("Equal", [VN30, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task384",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task384_zoom.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task384_zoom.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task384.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task384_zoom.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
