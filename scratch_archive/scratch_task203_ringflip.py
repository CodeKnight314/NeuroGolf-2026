"""task203: concentric square rings (N even, 6..18); output = ring color
sequence REVERSED. out(r,c) = dv[N/2-1-m(r,c)] with m = min-plane and
dv[j] = input(j,j). Verified 267/267.

- diagonal read with ZERO planes: GatherElements directly on the free
  input with a CONSTANT (1,10,9,1) index initializer (params, no memory)
  -> (1,10,9,1); chiota dot -> dv (9,) f16, padded with a 100 slot.
- m-plane never materialized (1-D min decomposition): per-axis flip
  indices idxr = clip(N/2-1-rm, 0, 9) -> two tiny Gathers; combine with
  ONE broadcast Where(rm<=cm, gr, gc) at 18x18.
- +100 sentinels; Pad(value=100); free Equal output.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
F32 = TP.FLOAT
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


K = 18
ax123 = ini([1, 2, 3], np.int64)
ax23 = ini([2, 3], np.int64)
ax1v = ini([1], np.int64)
didx = ini(np.arange(9).reshape(1, 1, 9, 1).repeat(10, axis=1)
           .astype(np.int32), np.int32)
chiota = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
c100s = ini(np.float16(100.0), np.float16)
pads9 = ini([0, 0, 0, 0, 0, 0, 1, 0], np.int64)
sh10 = ini([10], np.int64)
iKr = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
iKc = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
oneh = ini([1.0], np.float16)
halfh = ini([0.5], np.float16)
c9h = ini([9.0], np.float16)
zeroh = ini([0.0], np.float16)
c100h = ini([100.0], np.float16)
shK = ini([K], np.int64)
padsf = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

# diagonal values
dg = n("GatherElements", ["input", didx], (1, 10, 9, 1), axis=3)
dvf = n("ReduceSum", [n("Mul", [dg, chiota], (1, 10, 9, 1)), ax1v],
        (1, 1, 9, 1), keepdims=1)
dvh = n("Cast", [dvf], (1, 1, 9, 1), F16, to=F16)
dvP = n("Pad", [dvh, pads9, c100s], (1, 1, 10, 1), F16)
dvv = n("Reshape", [dvP, sh10], (10,), F16)

# N and 1-D ring indices
tot = n("ReduceSum", ["input", ax123], (1, 1, 1, 1), keepdims=1)
Nf = n("Sqrt", [tot], (1, 1, 1, 1))
Nh = n("Cast", [Nf], (1, 1, 1, 1), F16, to=F16)
N1h = n("Sub", [Nh, oneh], (1, 1, 1, 1), F16)
half1 = n("Sub", [n("Mul", [Nh, halfh], (1, 1, 1, 1), F16), oneh],
          (1, 1, 1, 1), F16)                       # N/2 - 1


def flipidx(iota, shape):
    rev = n("Sub", [N1h, iota], shape, F16)
    rm = n("Min", [iota, rev], shape, F16)
    ix = n("Sub", [half1, rm], shape, F16)
    ic = n("Clip", [ix, zeroh, c9h], shape, F16)
    ii = n("Cast", [ic], shape, I32, to=I32)
    return n("Reshape", [ii, shK], (K,), I32), rm


idxr, rm = flipidx(iKr, (1, 1, K, 1))
idxc, cm = flipidx(iKc, (1, 1, 1, K))
grv = n("Reshape", [n("Gather", [dvv, idxr], (K,), F16, axis=0),
                    ini([1, 1, K, 1], np.int64)], (1, 1, K, 1), F16)
gcv = n("Reshape", [n("Gather", [dvv, idxc], (K,), F16, axis=0),
                    ini([1, 1, 1, K], np.int64)], (1, 1, 1, K), F16)
cmpb = n("LessOrEqual", [rm, cm], (1, 1, K, K), BOOL)
V = n("Where", [cmpb, grv, gcv], (1, 1, K, K), F16)

rge = n("GreaterOrEqual", [iKr, Nh], (1, 1, K, 1), BOOL)
rgef = n("Cast", [rge], (1, 1, K, 1), F16, to=F16)
r100 = n("Mul", [rgef, c100h], (1, 1, K, 1), F16)
cge = n("GreaterOrEqual", [iKc, Nh], (1, 1, 1, K), BOOL)
cgef = n("Cast", [cge], (1, 1, 1, K), F16, to=F16)
c100c = n("Mul", [cgef, c100h], (1, 1, 1, K), F16)
V1 = n("Add", [V, r100], (1, 1, K, K), F16)
V2 = n("Add", [V1, c100c], (1, 1, K, K), F16)
V30 = n("Pad", [V2, padsf, c100s], (1, 1, 30, 30), F16)
n("Equal", [V30, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task203",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task203_ringflip.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task203_ringflip.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task203.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task203_ringflip.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
