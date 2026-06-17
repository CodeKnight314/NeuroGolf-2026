"""task298 v2: concentric 1-px rings; colors shift outward one ring.
Per-cell color permutation -> output = Conv(input, P (10,10,1,1)) free.
Verified 267/267.

v2 slims the P-build with fused Einsums (Einsum hidden-set confirmed):
- P1 = sum_k D[:,k-1] D[:,k]^T (k < R) in ONE 4-operand einsum
  "bcjx,brkx,jk,k->crxb" over D4 twice, a (15,15) subdiagonal shift
  (225 params, replaces Pad+Slice+2 Reshapes ~1.8KB) and the dynamic
  ring mask km. Output is (10,10,1,1) DIRECTLY (x,b are the size-1 dims
  of D4) so the Conv weight needs no Reshape.
- v0/vlast = einsum("bckx,k->bcx", D4, selector); wrap gate fused into
  the outer product einsum("bcx,brx,b->crxb", vlast, v0, needf).
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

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
    nm = or_ = out or f"t{cnt}"
    cnt += 1
    nodes.append(H.make_node(op, ins, [nm], **attrs))
    if nm != "output":
        vinfo.append(H.make_tensor_value_info(nm, tp, shape))
    return nm


half = ini([0.5])
onef = ini([1.0])
g = ((np.arange(15) - 14.5) / 14.5).astype(np.float32)
gridI = ini(np.stack([g, g], -1).reshape(1, 15, 1, 2))
kiota = ini(np.arange(15, dtype=np.float32))
e0_15 = ini(np.array([1.0] + [0.0] * 14, np.float32))
Sh15 = np.zeros((15, 15), np.float32)
for i in range(14):
    Sh15[i, i + 1] = 1.0
Shi = ini(Sh15)

# diagonal color stack (ring sequence), one-hot per ring
D4 = n("GridSample", ["input", gridI], (1, 10, 15, 1),
       mode="nearest", padding_mode="zeros", align_corners=1)

# R = ring count = (occupied rows)/2
rsum = n("Einsum", ["input"], (30,), equation="bchw->h")
rp = n("Greater", [rsum, half], (30,), BOOL)
rpf = n("Cast", [rp], (30,), to=TP.FLOAT)
ax0v = ini([0], np.int64)
Nn = n("ReduceSum", [rpf, ax0v], (1,), keepdims=1)
Rn = n("Mul", [Nn, half], (1,))

kmb = n("Less", [kiota, Rn], (15,), BOOL)
kmf = n("Cast", [kmb], (15,), to=TP.FLOAT)

# P1[c,r] = sum_{k<R} D[c,k-1]*D[r,k]; Min dedupes periodic repeats
P1 = n("Einsum", [D4, D4, Shi, kmf], (10, 10, 1, 1),
       equation="bcjx,brkx,jk,k->crxb")
Pc = n("Min", [P1, onef], (10, 10, 1, 1))

# wrap: if column v0 of P is empty, add vlast -> v0 mapping
v0 = n("Einsum", [D4, e0_15], (1, 10, 1), equation="bckx,k->bcx")
Rm1 = n("Sub", [Rn, onef], (1,))
R1b = n("Equal", [kiota, Rm1], (15,), BOOL)
R1f = n("Cast", [R1b], (15,), to=TP.FLOAT)
vlast = n("Einsum", [D4, R1f], (1, 10, 1), equation="bckx,k->bcx")
tot = n("Einsum", [Pc, v0], (1,), equation="crxy,brx->b")
needb = n("Less", [tot, half], (1,), BOOL)
needf = n("Cast", [needb], (1,), to=TP.FLOAT)
outer = n("Einsum", [vlast, v0, needf], (10, 10, 1, 1),
          equation="bcx,brx,b->crxb")
P = n("Add", [Pc, outer], (10, 10, 1, 1))
n("Conv", ["input", P], (1, 10, 30, 30), out="output")

graph = H.make_graph(
    nodes, "task298",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 16)])
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task298_ringsv2.onnx")


def onehot(gg):
    x = np.zeros((1, 10, 30, 30), np.float32)
    a = np.array(gg)
    Hh, Ww = a.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (a == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task298_ringsv2.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task298.json"))
    bad = tot_ = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            tot_ += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, kk)
    print(f"exact {tot_-bad}/{tot_}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task298_ringsv2.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
