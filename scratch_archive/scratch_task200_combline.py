"""task200: single cell color C at (9,c0) on an always-10x10 grid; output =
vertical C-lines at e = c-c0 even (e>=0), 5-markers at row0 where e%4==1 and
row9 where e%4==3. Verified 266/266.

All column structure is 1-D (1,1,1,10) vectors off e = ciota - c0; only the
two 5-marker conditions and the final Where chain touch (1,1,10,10).
Equal palette at 10x10 (1000B) + free bool-Pad. No sentinels (fixed grid).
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


K = 10
ax23 = ini([2, 3], np.int64)
ax1i = ini([1], np.int64)
chiota = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
nzm = ini(np.array([0] + [1]*9, np.float32).reshape(1, 10, 1, 1))
chalf = ini([0.5])
ciK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
iK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
halfh = ini([0.5], np.float16)
quarterh = ini([0.25], np.float16)
twoh = ini([2.0], np.float16)
c4h = ini([4.0], np.float16)
oneh = ini([1.0], np.float16)
c3h = ini([3.0], np.float16)
c5h = ini([5.0], np.float16)
c9h = ini([9.0], np.float16)
zeroh = ini([0.0], np.float16)
padsb = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

# color C and column c0
counts = n("ReduceSum", ["input", ax23], (1, 10, 1, 1), keepdims=1)
pres = n("Greater", [counts, chalf], (1, 10, 1, 1), BOOL)
pf = n("Cast", [pres], (1, 10, 1, 1), to=F32)
pnz = n("Mul", [pf, nzm], (1, 10, 1, 1))
Cf = n("ReduceMax", [n("Mul", [chiota, pnz], (1, 10, 1, 1))], (1, 1, 1, 1),
       axes=[1], keepdims=1)
Ch = n("Cast", [Cf], (1, 1, 1, 1), F16, to=F16)
# c0: the marked cell sits on row 9 — slice that row's nonzero channels
row9 = n("Slice", ["input", ini([1, 9, 0], np.int64),
                   ini([10, 10, K], np.int64), ini([1, 2, 3], np.int64)],
         (1, 9, 1, K))
rmax = n("ReduceMax", [row9], (1, 1, 1, K), axes=[1], keepdims=1)
c0 = n("ArgMax", [rmax], (1, 1, 1, 1), I64, axis=3, keepdims=1)
c0h = n("Cast", [n("Cast", [c0], (1, 1, 1, 1), to=F32)], (1, 1, 1, 1), F16,
        to=F16)

# 1-D column logic
e = n("Sub", [ciK, c0h], (1, 1, 1, K), F16)
geb = n("GreaterOrEqual", [e, zeroh], (1, 1, 1, K), BOOL)
h2 = n("Mul", [e, halfh], (1, 1, 1, K), F16)
f2 = n("Floor", [h2], (1, 1, 1, K), F16)
evb = n("Equal", [e, n("Mul", [f2, twoh], (1, 1, 1, K), F16)],
        (1, 1, 1, K), BOOL)
eeb = n("And", [evb, geb], (1, 1, 1, K), BOOL)
q4 = n("Floor", [n("Mul", [e, quarterh], (1, 1, 1, K), F16)],
       (1, 1, 1, K), F16)
m4 = n("Sub", [e, n("Mul", [q4, c4h], (1, 1, 1, K), F16)], (1, 1, 1, K), F16)
m41 = n("And", [n("Equal", [m4, oneh], (1, 1, 1, K), BOOL), geb],
        (1, 1, 1, K), BOOL)
m43 = n("And", [n("Equal", [m4, c3h], (1, 1, 1, K), BOOL), geb],
        (1, 1, 1, K), BOOL)
base = n("Where", [eeb, Ch, zeroh], (1, 1, 1, K), F16)

r0b = n("Equal", [iK, zeroh], (1, 1, K, 1), BOOL)
r9b = n("Equal", [iK, c9h], (1, 1, K, 1), BOOL)
top5 = n("And", [r0b, m41], (1, 1, K, K), BOOL)
bot5 = n("And", [r9b, m43], (1, 1, K, K), BOOL)
W1 = n("Where", [bot5, c5h, base], (1, 1, K, K), F16)
V = n("Where", [top5, c5h, W1], (1, 1, K, K), F16)
eq = n("Equal", [V, pal], (1, 10, K, K), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task200",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task200_combline.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task200_combline.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task200.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task200_combline.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
