"""task237 v2: each dot (<=1 per row) paints rightward to last col, then
down the last column; lower dots overwrite. Verified 266/266.

Output = ONE broadcast Greater(A, B) (free):
  cell(ch,r,c) = A[ch,r] > B[ch,c]
  ch=V(r) (row's paint color): A = -thr(r)-0.5, B = -c  -> lit iff c >= thr
  ch0:                          A = +thr(r),    B = +c  -> lit iff c < thr
  other channels: A = NaN (chmatch fails)               -> never
  cols >= W: B = NaN; rows >= H: thr = NaN poisons both branches.
thr(r) = dotcol on dot rows, W-1 on rows below a dot, 99 above all dots.
V(r) = vrow[lastdot(r)] via MaxPool running-max of dot row indices +
Gather on the 0-padded color vector. Scalars/vectors via free-input
Einsums ("bchw,c->h" etc).
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
F32 = TP.FLOAT
I32 = TP.INT32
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


nz10 = ini([0.0] + [1.0] * 9)
chio = ini(np.arange(10, dtype=np.float32))
iota30 = ini(np.arange(30, dtype=np.float32))
chiov = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
ch0m = ini(np.array([1] + [0] * 9, bool).reshape(1, 10, 1, 1), bool)
chalf = ini([0.5])
c1f = ini([1.0])
cm1 = ini([-1.0])
c99 = ini([99.0])
ch05h = ini([0.5], np.float16)
cnan = ini([np.nan])
cnanh = ini([np.nan], np.float16)
z1 = ini([0.0])
iCc = ini(np.arange(30, dtype=np.float16).reshape(1, 1, 1, 30), np.float16)
iCcf = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30))
sgnh = ini(np.array([1.0] + [-1.0] * 9, np.float16).reshape(1, 10, 1, 1),
           np.float16)
sh30 = ini([30], np.int64)
sh4r = ini([1, 1, 30, 1], np.int64)

# per-row reads (free input): dot color, dot col, in-grid row occupancy
vrow = n("Einsum", ["input", chio], (30,), equation="bchw,c->h")
drow = n("Einsum", ["input", nz10, iota30], (30,), equation="bchw,c,w->h")
rocc = n("ReduceMax", ["input"], (30,), axes=[0, 1, 3], keepdims=0)
cocc = n("ReduceMax", ["input"], (30,), axes=[0, 1, 2], keepdims=0)
ax0v = ini([0], np.int64)
Wcols = n("ReduceSum", [cocc, ax0v], (1,), keepdims=1)

dotb = n("Greater", [vrow, chalf], (30,), BOOL)
occb = n("Greater", [rocc, chalf], (30,), BOOL)

# lastdot(r) = running max of dot row indices (-1 where none yet)
kr = n("Where", [dotb, iota30, cm1], (30,))
kr4 = n("Reshape", [kr, sh4r], (1, 1, 30, 1))
ld4 = n("MaxPool", [kr4], (1, 1, 30, 1), kernel_shape=[30, 1],
        pads=[29, 0, 0, 0])
ld = n("Reshape", [ld4, sh30], (30,))

# V(r) = vrow[lastdot(r)] via 0-padded Gather
vrowp = n("Concat", [z1, vrow], (31,), axis=0)
ldi = n("Cast", [n("Add", [ld, c1f], (30,))], (30,), I32, to=I32)
V = n("Gather", [vrowp, ldi], (30,), axis=0)

# thr(r): dotcol on dot rows; W-1 below a dot; 99 above; NaN off-grid
Wm1 = n("Sub", [Wcols, c1f], (1,))
hasdot = n("GreaterOrEqual", [ld, z1], (30,), BOOL)
thr0 = n("Where", [hasdot, Wm1, c99], (30,))
thr1 = n("Where", [dotb, drow, thr0], (30,))
thr = n("Where", [occb, thr1, cnan], (30,))

# A (1,10,30,1): ch0 -> +thr; ch==V -> -thr-0.5; else NaN
thrh = n("Cast", [n("Reshape", [thr, sh4r], (1, 1, 30, 1))],
         (1, 1, 30, 1), F16, to=F16)
nthr = n("Sub", [ch05h, thrh], (1, 1, 30, 1), F16)
V4 = n("Reshape", [V, sh4r], (1, 1, 30, 1))
chm = n("Equal", [chiov, V4], (1, 10, 30, 1), BOOL)
A0 = n("Where", [chm, nthr, cnanh], (1, 10, 30, 1), F16)
A = n("Where", [ch0m, thrh, A0], (1, 10, 30, 1), F16)

# B (1,10,1,30): ch0 -> +c; others -> -c; NaN past W
cgeb = n("GreaterOrEqual", [iCcf, Wcols], (1, 1, 1, 30), BOOL)
B1 = n("Mul", [iCc, sgnh], (1, 10, 1, 30), F16)
B = n("Where", [cgeb, cnanh, B1], (1, 10, 1, 30), F16)

n("Greater", [A, B], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task237",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task237_hooksv2.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task237_hooksv2.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task237.json"))
    bad = tot_ = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            gg = np.array(ex["input"])
            if max(gg.shape) > 30:
                continue
            tot_ += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, kk)
    print(f"exact {tot_-bad}/{tot_}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task237_hooksv2.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
