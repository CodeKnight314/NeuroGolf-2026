"""task398: input 1x5 row, m = nonzero count, N = 5m. Output NxN with
out[r][c] = in[r+c-(N-1)] when 0 <= r+c-(N-1) < 5, else bg. 268/268.

v2 (was 9185, Conv-band design): output is constant along anti-diagonals,
i.e. a 1-D function of s = r+c with a dynamic shift. So:
- W (49,) f16 = Pad(val5, [N-1, 45-N]) with DYNAMIC pads (opset-14 Pad takes
  pads as input; Concat of casted scalars). W[s] = val[s-(N-1)], zeros
  elsewhere = bg.
- one Gather(W, idx) with idx = r+c as a constant (1,1,25,25) i32
  INITIALIZER (625 params, no memory) -> the whole picture in one op.
- m = 5 - count(ch0 row); N = 25-5*count0.
- +100 sentinels; Pad(value=100) f16; free Equal output with pal=[0..9].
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


K = 25
s000 = ini([0, 0, 0], np.int64); e1015 = ini([10, 1, 5], np.int64)
e115 = ini([1, 1, 5], np.int64)
ax123 = ini([1, 2, 3], np.int64)
chiota = ini(np.arange(10, dtype=np.float16).reshape(1, 1, 1, 10), np.float16)
shp105 = ini([1, 1, 10, 5], np.int64)
shp5 = ini([5], np.int64)
sh1 = ini([1], np.int64)
c1f = ini([1.0]); c5f = ini([5.0]); c25f = ini([25.0])
c45f = ini([45.0])
iK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
ciK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
c100h = ini([100.0], np.float16)
idxsum = ini((np.arange(K)[:, None] + np.arange(K)[None, :])
             .reshape(1, 1, K, K), np.int32)
padsf = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
c100s = ini(np.float16(100.0), np.float16)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

# values of the 5 input cells
row = n("Slice", ["input", s000, e1015, ax123], (1, 10, 1, 5))
rowh = n("Cast", [row], (1, 10, 1, 5), F16, to=F16)
rowr = n("Reshape", [rowh, shp105], (1, 1, 10, 5), F16)
val5 = n("MatMul", [chiota, rowr], (1, 1, 1, 5), F16)
val5v = n("Reshape", [val5, shp5], (5,), F16)

# N = 5m = 25 - 5*count(ch0 in the row)
z5 = n("Slice", ["input", s000, e115, ax123], (1, 1, 1, 5))
z = n("ReduceSum", [z5, ax123], (1, 1, 1, 1), keepdims=1)
z5x = n("Mul", [z, c5f], (1, 1, 1, 1))
Nf = n("Sub", [c25f, z5x], (1, 1, 1, 1))
N1f = n("Sub", [Nf, c1f], (1, 1, 1, 1))
rpad = n("Sub", [c45f, Nf], (1, 1, 1, 1))
lp = n("Reshape", [n("Cast", [N1f], (1, 1, 1, 1), I64, to=I64), sh1],
       (1,), I64)
rp = n("Reshape", [n("Cast", [rpad], (1, 1, 1, 1), I64, to=I64), sh1],
       (1,), I64)
pads2 = n("Concat", [lp, rp], (2,), I64, axis=0)
W = n("Pad", [val5v, pads2], (49,), F16)

G = n("Gather", [W, idxsum], (1, 1, K, K), F16, axis=0)

Nh = n("Cast", [Nf], (1, 1, 1, 1), F16, to=F16)
rge = n("GreaterOrEqual", [iK, Nh], (1, 1, K, 1), BOOL)
rgef = n("Cast", [rge], (1, 1, K, 1), F16, to=F16)
r100 = n("Mul", [rgef, c100h], (1, 1, K, 1), F16)
cge = n("GreaterOrEqual", [ciK, Nh], (1, 1, 1, K), BOOL)
cgef = n("Cast", [cge], (1, 1, 1, K), F16, to=F16)
c100c = n("Mul", [cgef, c100h], (1, 1, 1, K), F16)
V1 = n("Add", [G, r100], (1, 1, K, K), F16)
V2 = n("Add", [V1, c100c], (1, 1, K, K), F16)
V30 = n("Pad", [V2, padsf, c100s], (1, 1, 30, 30), F16)
n("Equal", [V30, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task398",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task398_antidiag.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task398_antidiag.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task398.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task398_antidiag.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
