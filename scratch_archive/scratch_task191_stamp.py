"""task191: template = bbox of 1s with a 4-pattern inside; stamp 1s-box
at EVERY window where scattered 4s equal a dihedral transform of the
pattern exactly (all pattern cells 4 AND window has exactly n4 fours);
edge-clipped windows allowed; 4s inside stamps stay 4.

ONE dynamic-kernel test: v = Conv(f4, 2*pat - box) <= n4 always, with
equality iff (pattern subset-match AND exact count). Bias 1-n4 folded
into the Conv makes Relu(v') a 0/1 match indicator. 8 orientations =
8 conv channels via a const (8,25) permutation Gather on the extracted
5x5 base kernel. Stamps = ConvTranspose(match, 8 box kernels) with the
SAME anchor offsets (transforms of the top-left-anchored box), so no
re-anchoring is needed anywhere. Grid is always 23x23.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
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


# dihedral permutation table: W8[o].flat[k] = base25[perm[o, k]]
A = np.arange(25).reshape(5, 5)
perms, a = [], A
for _ in range(4):
    a = np.rot90(a)
    perms.append(a.flatten())
    perms.append(np.fliplr(a).flatten())
permI = ini(np.stack(perms), np.int64)                     # (8,25)

E23 = ini(np.eye(23, 30, dtype=np.float32))
e1 = ini(np.eye(10, dtype=np.float32)[1])
e4 = ini(np.eye(10, dtype=np.float32)[4])
onef = ini([1.0])
iota5 = ini(np.arange(5, dtype=np.float32))
iota5r = ini(np.arange(5, dtype=np.float32).reshape(5, 1))
iota5c = ini(np.arange(5, dtype=np.float32).reshape(1, 5))
ones8h = ini(np.ones(8, np.float16), np.float16)
oh1 = ini(np.eye(10, dtype=np.float32)[1].reshape(1, 10, 1, 1))
chalf = ini([0.5])
halfh = ini([0.5], np.float16)
c1h = ini([1.0], np.float16)
c2h = ini([2.0], np.float16)
c22 = ini([22.0])
zh = ini([0.0], np.float16)
sh25 = ini([25], np.int64)
sh8155 = ini([8, 1, 5, 5], np.int64)
padsM = ini([0, 0, 0, 0, 0, 0, 7, 7], np.int64)

# 4s plane on the 23x23 grid (dummy operand mints the extra axis)
f4p = n("Einsum", [E23, "input", E23, e4, onef], (1, 1, 23, 23),
        equation="ih,bchw,jw,c,x->bxij")
f4h = n("Cast", [f4p], (1, 1, 23, 23), F16, to=F16)

# template bbox of 1s: r0/c0 + h/w
rocc = n("Einsum", ["input", e1], (30,), equation="bchw,c->h")
cocc = n("Einsum", ["input", e1], (30,), equation="bchw,c->w")
rbf = n("Cast", [n("Greater", [rocc, chalf], (30,), BOOL)], (30,),
        to=TP.FLOAT)
cbf = n("Cast", [n("Greater", [cocc, chalf], (30,), BOOL)], (30,),
        to=TP.FLOAT)
r0 = n("ArgMax", [rbf], (1,), I64, axis=0, keepdims=1)
c0 = n("ArgMax", [cbf], (1,), I64, axis=0, keepdims=1)
ax0v = ini([0], np.int64)
hf = n("ReduceSum", [rbf, ax0v], (1,), keepdims=1)
wf = n("ReduceSum", [cbf, ax0v], (1,), keepdims=1)
r0f = n("Cast", [r0], (1,), to=TP.FLOAT)
c0f = n("Cast", [c0], (1,), to=TP.FLOAT)

# extract 5x5 top-left-anchored pattern window
i5r = n("Cast", [n("Min", [n("Add", [r0f, iota5], (5,)), c22], (5,))],
        (5,), I32, to=I32)
i5c = n("Cast", [n("Min", [n("Add", [c0f, iota5], (5,)), c22], (5,))],
        (5,), I32, to=I32)
g1 = n("Gather", [f4h, i5r], (1, 1, 5, 23), F16, axis=2)
g2 = n("Gather", [g1, i5c], (1, 1, 5, 5), F16, axis=3)

umb = n("Less", [iota5r, hf], (5, 1), BOOL)
vmb = n("Less", [iota5c, wf], (1, 5), BOOL)

# base kernel 2*pat - box, in-box only (all f16)
t2 = n("Sub", [n("Mul", [g2, c2h], (1, 1, 5, 5), F16), c1h],
       (1, 1, 5, 5), F16)
b1 = n("Where", [vmb, t2, zh], (1, 1, 5, 5), F16)
base5 = n("Where", [umb, b1, zh], (1, 1, 5, 5), F16)
base25 = n("Reshape", [base5, sh25], (25,), F16)
W8 = n("Gather", [base25, permI], (8, 25), F16, axis=0)
Wh = n("Reshape", [W8, sh8155], (8, 1, 5, 5), F16)

# box kernels (same anchors)
umh = n("Cast", [umb], (5, 1), F16, to=F16)
vmh = n("Cast", [vmb], (1, 5), F16, to=F16)
box5 = n("Mul", [umh, vmh], (5, 5), F16)
box25 = n("Reshape", [box5, sh25], (25,), F16)
B8 = n("Gather", [box25, permI], (8, 25), F16, axis=0)
Bh = n("Reshape", [B8, sh8155], (8, 1, 5, 5), F16)

# n4 = sum of in-box pattern (einsum vs the masks); conv bias = 1 - n4
n4 = n("Einsum", [g2, umh, vmh], (1,), F16, equation="bxuv,uy,zv->b")
bias = n("Sub", [c1h, n4], (1,), F16)
B8h = n("Mul", [ones8h, bias], (8,), F16)

# match indicator + stamp union
corr = n("Conv", [f4h, Wh, B8h], (1, 8, 27, 27), F16, pads=[4, 4, 4, 4])
mf = n("Relu", [corr], (1, 8, 27, 27), F16)
S1 = n("ConvTranspose", [mf, Bh], (1, 1, 23, 23), F16, pads=[4, 4, 4, 4])
stampb = n("Greater", [S1, halfh], (1, 1, 23, 23), BOOL)

f4b = n("Greater", [f4h, halfh], (1, 1, 23, 23), BOOL)
n4b = n("Not", [f4b], (1, 1, 23, 23), BOOL)
m = n("And", [stampb, n4b], (1, 1, 23, 23), BOOL)
mp = n("Pad", [m, padsM], (1, 1, 30, 30), BOOL)
n("Where", [mp, oh1, "input"], (1, 10, 30, 30), out="output")

graph = H.make_graph(
    nodes, "task191",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task191_stamp.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task191_stamp.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task191.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task191_stamp.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
