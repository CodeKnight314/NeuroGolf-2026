"""task338: hollow rectangles outlined in 2 on an NxN grid (N in [10,25]);
output = ring erased, interior filled with 3; solid blocks vanish.
Verified 267/267 numpy (corner-prefix) and ORT.

No flood fill: rings are axis-aligned, so interior = 2-D prefix sum of the
classic +/- stab plane built from the four ring-corner types.
- one Conv (1->4, 3x3, bias -2) + Relu gives the four corner indicators 0/1,
  each kernel pre-shifted inside the 3x3 window so channel k's output sits at
  its interior-bbox corner -> the combine Conv is 1x1 with weights
  [+3,-3,-3,+3].
- 2-D prefix sums as two f16 MatMuls with lower/upper triangular ones
  (625 params each) -- no f32 CumSum casts needed.
- V = cum (0/3) + 100 row/col sentinels; Pad(value=100) to 30x30 (1800B);
  Equal(V30, pal) = free output.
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


K = 25
s2c = ini([2, 0, 0], np.int64); e2c = ini([3, K, K], np.int64)
ax123 = ini([1, 2, 3], np.int64)
iK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
ciK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
c100h = ini([100.0], np.float16)
padsf = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
c100s = ini(np.float16(100.0), np.float16)
pal = ini(np.array([0, 201, 202, 3, 204, 205, 206, 207, 208, 209],
                   np.float16).reshape(1, 10, 1, 1), np.float16)

# corner detector: channel kernels pre-shifted so outputs land on the
# interior-bbox corners (D combine becomes 1x1). kernel idx (ky,kx) reads
# m(r-1+ky, c-1+kx).
W4 = np.zeros((4, 1, 3, 3), np.float16)
W4[0, 0, 0, 0] = 1; W4[0, 0, 0, 1] = 1; W4[0, 0, 1, 0] = 1; W4[0, 0, 1, 1] = -1  # TL
W4[1, 0, 0, 1] = 1; W4[1, 0, 0, 0] = 1; W4[1, 0, 1, 1] = 1; W4[1, 0, 1, 0] = -1  # TR
W4[2, 0, 1, 0] = 1; W4[2, 0, 1, 1] = 1; W4[2, 0, 0, 0] = 1; W4[2, 0, 0, 1] = -1  # BL
W4[3, 0, 1, 1] = 1; W4[3, 0, 1, 0] = 1; W4[3, 0, 0, 1] = 1; W4[3, 0, 0, 0] = -1  # BR
W4i = ini(W4, np.float16)
B4i = ini(np.full(4, -2.0, np.float16), np.float16)
W2i = ini(np.array([3, -3, -3, 3], np.float16).reshape(1, 4, 1, 1), np.float16)
Lt = ini(np.tril(np.ones((K, K), np.float16)), np.float16)
Ut = ini(np.triu(np.ones((K, K), np.float16)), np.float16)

m2 = n("Slice", ["input", s2c, e2c, ax123], (1, 1, K, K))
m2h = n("Cast", [m2], (1, 1, K, K), F16, to=F16)
c4 = n("Conv", [m2h, W4i, B4i], (1, 4, K, K), F16, pads=[1, 1, 1, 1])
r4 = n("Relu", [c4], (1, 4, K, K), F16)
D = n("Conv", [r4, W2i], (1, 1, K, K), F16)
cumR = n("MatMul", [Lt, D], (1, 1, K, K), F16)
V = n("MatMul", [cumR, Ut], (1, 1, K, K), F16)

tot = n("ReduceSum", ["input", ax123], (1, 1, 1, 1), keepdims=1)
Nf = n("Sqrt", [tot], (1, 1, 1, 1))
Nh = n("Cast", [Nf], (1, 1, 1, 1), F16, to=F16)
rge = n("GreaterOrEqual", [iK, Nh], (1, 1, K, 1), BOOL)
rgef = n("Cast", [rge], (1, 1, K, 1), F16, to=F16)
r100 = n("Mul", [rgef, c100h], (1, 1, K, 1), F16)
cge = n("GreaterOrEqual", [ciK, Nh], (1, 1, 1, K), BOOL)
cgef = n("Cast", [cge], (1, 1, 1, K), F16, to=F16)
c100c = n("Mul", [cgef, c100h], (1, 1, 1, K), F16)
V1 = n("Add", [V, r100], (1, 1, K, K), F16)
V2 = n("Add", [V1, c100c], (1, 1, K, K), F16)
V30 = n("Pad", [V2, padsf, c100s], (1, 1, 30, 30), F16)
n("Equal", [V30, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task338",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task338_fillrects.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task338_fillrects.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task338.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task338_fillrects.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
