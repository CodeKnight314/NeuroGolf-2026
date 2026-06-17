"""task153: two puzzle pieces (2 colors, 9 cells total, bboxes <= 3x3) on a
10x10 grid; output 3x3 = the unique exact interlocking tiling (translation
only). Verified 265/265 numpy, never ambiguous.

Pieces read via dynamic 3-axis Slice straight off input (free reads, 36B):
starts = [ch, r0, c0] from per-channel profile ArgMax. All 9 in-canvas shifts
of each 3x3 piece via two tiny MatMuls against shift-matrix stacks
Sr (3,1,3,3) / Sc (1,3,3,3); brute-force 81 pairs on (9,9,3,3): valid iff
Sum|A+B-1| == 0 (clipped/overlapping placements auto-fail). Weighted sum of
the valid pair, scaled by piece colors; Pad(value=100) + Equal palette.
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


ax23 = ini([2, 3], np.int64)
ax123 = ini([1, 2, 3], np.int64)
nzmr = ini(np.array([0.0] + [1.0] * 9, np.float32).reshape(1, 10, 1, 1))
chiota = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
chalf = ini([0.5], np.float32)
sh1 = ini([1], np.int64)
e133 = ini([1, 3, 3], np.int64)
Sr_np = np.zeros((3, 1, 3, 3), np.float16)
Sc_np = np.zeros((1, 3, 3, 3), np.float16)
for k in range(3):
    for i in range(3):
        if i - k >= 0:
            Sr_np[k, 0, i, i - k] = 1   # (Sr^k @ a)[i] = a[i-k]: shift down k
            Sc_np[0, k, i - k, i] = 1   # (a @ Sc^k)[:,j] = a[:,j-k]: right k
Sr = ini(Sr_np, np.float16)
Sc = ini(Sc_np, np.float16)
r9133 = ini([9, 1, 3, 3], np.int64)
r1933 = ini([1, 9, 3, 3], np.int64)
c1h = ini([1.0], np.float16)
c9h = ini(np.float16(9.0), np.float16)
chh = ini(np.float16(0.5), np.float16)
padv = ini(np.float16(100.0), np.float16)
pads = ini([0, 0, 0, 0, 0, 0, 27, 27], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

# the two piece colors: c1 = first present nonzero channel, c2 = sum - c1
cntc = n("ReduceSum", ["input", ax23], (1, 10, 1, 1), keepdims=1)
cntm = n("Mul", [cntc, nzmr], (1, 10, 1, 1))
pres = n("Greater", [cntm, chalf], (1, 10, 1, 1), BOOL)
presf = n("Cast", [pres], (1, 10, 1, 1), to=TP.FLOAT)
cA = n("ArgMax", [presf], (1, 1, 1, 1), I64, axis=1, keepdims=1)
wsum = n("Mul", [chiota, presf], (1, 10, 1, 1))
ax1 = ini([1], np.int64)
csum2 = n("ReduceSum", [wsum, ax1], (1, 1, 1, 1), keepdims=1)
cAf = n("Cast", [cA], (1, 1, 1, 1), to=TP.FLOAT)
cBf = n("Sub", [csum2, cAf], (1, 1, 1, 1))
cB = n("Cast", [cBf], (1, 1, 1, 1), I64, to=I64)

# per-channel bbox top-left
rprof = n("ReduceMax", ["input"], (1, 10, 30, 1), axes=[3], keepdims=1)
cprof = n("ReduceMax", ["input"], (1, 10, 1, 30), axes=[2], keepdims=1)
r0all = n("ArgMax", [rprof], (1, 10, 1, 1), I64, axis=2, keepdims=1)
c0all = n("ArgMax", [cprof], (1, 10, 1, 1), I64, axis=3, keepdims=1)


cA1 = n("Reshape", [cA, sh1], (1,), I64)
cB1 = n("Reshape", [cB, sh1], (1,), I64)


def coord(allc, ch1):
    g = n("Gather", [allc, ch1], (1, 1, 1, 1), I64, axis=1)
    return n("Reshape", [g, sh1], (1,), I64)


r0A = coord(r0all, cA1); c0A = coord(c0all, cA1)
r0B = coord(r0all, cB1); c0B = coord(c0all, cB1)
stA = n("Concat", [cA1, r0A, c0A], (3,), I64, axis=0)
enA = n("Add", [stA, e133], (3,), I64)
stB = n("Concat", [cB1, r0B, c0B], (3,), I64, axis=0)
enB = n("Add", [stB, e133], (3,), I64)
A3 = n("Slice", ["input", stA, enA, ax123], (1, 1, 3, 3))
B3 = n("Slice", ["input", stB, enB, ax123], (1, 1, 3, 3))
A3h = n("Cast", [A3], (1, 1, 3, 3), F16, to=F16)
B3h = n("Cast", [B3], (1, 1, 3, 3), F16, to=F16)

# all 9 shifts of each piece
A1m = n("MatMul", [Sr, A3h], (3, 1, 3, 3), F16)
A2m = n("MatMul", [A1m, Sc], (3, 3, 3, 3), F16)
B1m = n("MatMul", [Sr, B3h], (3, 1, 3, 3), F16)
B2m = n("MatMul", [B1m, Sc], (3, 3, 3, 3), F16)
A4 = n("Reshape", [A2m, r9133], (9, 1, 3, 3), F16)
B4 = n("Reshape", [B2m, r1933], (1, 9, 3, 3), F16)

# valid <=> sum(A_i)+sum(B_j) == 9 AND overlap(A_i,B_j) == 0
ax123v = ini([1, 2, 3], np.int64)
ax023v = ini([0, 2, 3], np.int64)
sh91 = ini([9, 1], np.int64)
sh9111 = ini([9, 1, 1, 1], np.int64)
sh1911 = ini([1, 9, 1, 1], np.int64)
sA = n("ReduceSum", [A4, ax123v], (9,), F16, keepdims=0)
sB = n("ReduceSum", [B4, ax023v], (9,), F16, keepdims=0)
sA2 = n("Reshape", [sA, sh91], (9, 1), F16)
sAB = n("Add", [sA2, sB], (9, 9), F16)
cross = n("Einsum", [A4, B4], (9, 9), F16, equation="iaxy,ajxy->ij")
ok9 = n("Equal", [sAB, c9h], (9, 9), BOOL)
ok0 = n("Less", [cross, chh], (9, 9), BOOL)
okb = n("And", [ok9, ok0], (9, 9), BOOL)
okf = n("Cast", [okb], (9, 9), F16, to=F16)
wA0 = n("ReduceMax", [okf], (9, 1), F16, axes=[1], keepdims=1)
wB0 = n("ReduceMax", [okf], (1, 9), F16, axes=[0], keepdims=1)
wA = n("Reshape", [wA0, sh9111], (9, 1, 1, 1), F16)
ax0 = ini([0], np.int64)
wB = n("Reshape", [wB0, sh1911], (1, 9, 1, 1), F16)
nA = n("ReduceSum", [wA, ax0], (1, 1, 1, 1), F16, keepdims=1)
nB = n("ReduceSum", [wB, ax1], (1, 1, 1, 1), F16, keepdims=1)
mA = n("Mul", [wA, A4], (9, 1, 3, 3), F16)
mB = n("Mul", [wB, B4], (1, 9, 3, 3), F16)
vA = n("ReduceSum", [mA, ax0], (1, 1, 3, 3), F16, keepdims=1)
vB = n("ReduceSum", [mB, ax1], (1, 1, 3, 3), F16, keepdims=1)
vAn = n("Div", [vA, nA], (1, 1, 3, 3), F16)
vBn = n("Div", [vB, nB], (1, 1, 3, 3), F16)
cAh = n("Cast", [cAf], (1, 1, 1, 1), F16, to=F16)
cBh = n("Cast", [cBf], (1, 1, 1, 1), F16, to=F16)
pA = n("Mul", [vAn, cAh], (1, 1, 3, 3), F16)
pB = n("Mul", [vBn, cBh], (1, 1, 3, 3), F16)
V3 = n("Add", [pA, pB], (1, 1, 3, 3), F16)
eq3 = n("Equal", [V3, pal], (1, 10, 3, 3), BOOL)
n("Pad", [eq3, pads], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task153",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task153_jigsawv2.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task153_jigsawv2.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task153.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task153_jigsawv2.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
