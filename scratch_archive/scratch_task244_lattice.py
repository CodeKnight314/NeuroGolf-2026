"""task244 v2: lattice of KxK solid cells (separator lines); output =
(K,K) cell-color map MIRRORED left-right. 266/266.

- separator rows via per-row Cauchy-Schwarz: N*sum(v^2) == sum(v)^2 and
  sum>0 (full uniform nonzero row). cell size sz = first sep index,
  pitch p = sz+1, K = (N+1)/p.
- reads: rows i*p ascending, cols (N-sz) - j*p (mirror is pure
  arithmetic: (K-1)*p = N-sz). Junk slots (K=3) go negative -> Gather
  wraps in-bounds, then NaN-masked by validity = [i*p < N].
- two chained Gathers (outer product) read M (4,4) f16 = 32B; finish
  Equal(chiota, Mn) (1,10,4,4) + free bool-Pad.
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


E23 = ini(np.eye(23, 30, dtype=np.float32))
chio = ini(np.arange(10, dtype=np.float32))
chio2 = ini((np.arange(10, dtype=np.float32)) ** 2)
chioh = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1),
            np.float16)
iota4 = ini(np.arange(4, dtype=np.float32))
chalf = ini([0.5])
c1f = ini([1.0])
nanh = ini([np.nan], np.float16)
sh41 = ini([4, 1], np.int64)
sh14 = ini([1, 4], np.int64)
ax0v = ini([0], np.int64)
padsO = ini([0, 0, 0, 0, 0, 0, 26, 26], np.int64)

vsum = n("Einsum", ["input", chio], (30,), equation="bchw,c->h")
vsq = n("Einsum", ["input", chio2], (30,), equation="bchw,c->h")
cocc = n("Einsum", ["input"], (30,), equation="bchw->w")
coccb = n("Greater", [cocc, chalf], (30,), BOOL)
coccf = n("Cast", [coccb], (30,), to=TP.FLOAT)
Ns = n("ReduceSum", [coccf, ax0v], (1,), keepdims=1)

sepeq = n("Equal", [n("Mul", [vsq, Ns], (30,)),
                    n("Mul", [vsum, vsum], (30,))], (30,), BOOL)
seppos = n("Greater", [vsum, chalf], (30,), BOOL)
sepb = n("And", [sepeq, seppos], (30,), BOOL)
sepf = n("Cast", [sepb], (30,), to=TP.FLOAT)
szi = n("ArgMax", [sepf], (1,), I64, axis=0, keepdims=1)
szf = n("Cast", [szi], (1,), to=TP.FLOAT)
p = n("Add", [szf, c1f], (1,))
pos = n("Mul", [iota4, p], (4,))
valid = n("Less", [pos, Ns], (4,), BOOL)
cpos = n("Sub", [n("Sub", [Ns, szf], (1,)), pos], (4,))
rowi = n("Cast", [pos], (4,), I32, to=I32)
coli = n("Cast", [cpos], (4,), I32, to=I32)

VP = n("Einsum", [E23, "input", E23, chio], (23, 23),
       equation="ih,bchw,jw,c->ij")
VPh = n("Cast", [VP], (23, 23), F16, to=F16)
G1 = n("Gather", [VPh, rowi], (4, 23), F16, axis=0)
M0 = n("Gather", [G1, coli], (4, 4), F16, axis=1)
vr = n("Reshape", [valid, sh41], (4, 1), BOOL)
vc = n("Reshape", [valid, sh14], (1, 4), BOOL)
vv = n("And", [vr, vc], (4, 4), BOOL)
Mn = n("Where", [vv, M0, nanh], (4, 4), F16)
eq = n("Equal", [chioh, Mn], (1, 10, 4, 4), BOOL)
n("Pad", [eq, padsO], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task244",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task244_lattice.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task244_lattice.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task244.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task244_lattice.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
