"""task397 v2: each 2x2 nonzero block drips a 2-wide column of 3s for D
rows below it, D = #distinct colors in the block (1..4). 10x10 always.
266/266.

D via pair-equality count: P = #equal pairs among the 4 cells (6 Equals
of the value plane vs its 3 shifts) maps P {0,1,2,3,6} -> D {4,3,2,2,1}
through a 7-entry LUT Gather. Corners = ones-2x2 Conv == 4. Per-column
scalars (top row, D, both block cols via one shift-matrix einsum) turn
the drip into two broadcast comparisons; finish = bool-Pad + free
Where(m, onehot3, input).
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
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


E10 = ini(np.eye(10, 30, dtype=np.float32))
nz10 = ini([0.0] + [1.0] * 9)
chio = ini(np.arange(10, dtype=np.float32))
onef = ini([1.0])
Shm = np.zeros((10, 10), np.float16)
for i in range(9):
    Shm[i, i + 1] = 1.0
Shh = ini(Shm, np.float16)
ones22h = ini(np.ones((1, 1, 2, 2), np.float16), np.float16)
lut = ini([4.0, 3.0, 2.0, 2.0, 0.0, 0.0, 1.0], np.float16)
iota10h = ini(np.arange(10, dtype=np.float16), np.float16)
iC10 = ini(np.arange(10, dtype=np.float16).reshape(10, 1), np.float16)
c4h = ini([4.0], np.float16)
c1h = ini([1.0], np.float16)
c2h = ini([2.0], np.float16)
oh3 = ini(np.eye(10, dtype=np.float32)[3].reshape(1, 10, 1, 1))
sh4 = ini([1, 1, 10, 10], np.int64)
padsO = ini([0, 0, 0, 0, 0, 0, 20, 20], np.int64)

# value plane + shifts (a=VP, b=right, c=down, d=diag)
VP = n("Einsum", [E10, "input", E10, chio], (10, 10),
       equation="ih,bchw,jw,c->ij")
VPh = n("Cast", [VP], (10, 10), F16, to=F16)
Bp = n("Einsum", [VPh, Shh], (10, 10), F16, equation="rk,ck->rc")
Cp = n("Einsum", [VPh, Shh], (10, 10), F16, equation="kc,rk->rc")
Dp = n("Einsum", [VPh, Shh, Shh], (10, 10), F16, equation="kl,rk,cl->rc")

# pair-equality count -> distinct-count LUT
pairs = [(VPh, Bp), (VPh, Cp), (VPh, Dp), (Bp, Cp), (Bp, Dp), (Cp, Dp)]
peq = [n("Cast", [n("Equal", [x, y], (10, 10), BOOL)], (10, 10), F16,
         to=F16) for x, y in pairs]
P = n("Sum", peq, (10, 10), F16)
Pi = n("Cast", [P], (10, 10), I32, to=I32)
Dh = n("Gather", [lut, Pi], (10, 10), F16, axis=0)

# block corners: ones-2x2 conv == 4 on occupancy
occ4 = n("Einsum", [E10, "input", E10, nz10, onef], (1, 1, 10, 10),
         equation="ih,bchw,jw,c,x->bxij")
occh = n("Cast", [occ4], (1, 1, 10, 10), F16, to=F16)
cw = n("Conv", [occh, ones22h], (1, 1, 10, 10), F16, pads=[0, 0, 1, 1])
cornb = n("Equal", [cw, c4h], (1, 1, 10, 10), BOOL)
cornf = n("Cast", [cornb], (1, 1, 10, 10), F16, to=F16)

# per-column scalars (block top row, D), spread to both block columns
Dm = n("Mul", [Dh, cornf], (1, 1, 10, 10), F16)
rtop = n("Einsum", [cornf, iota10h], (10,), F16, equation="bxrc,r->c")
Dcol = n("Einsum", [Dm], (10,), F16, equation="bxrc->c")
rtop2 = n("Add", [rtop, n("Einsum", [rtop, Shh], (10,), F16,
                          equation="c,ck->k")], (10,), F16)
Dcol2 = n("Add", [Dcol, n("Einsum", [Dcol, Shh], (10,), F16,
                          equation="c,ck->k")], (10,), F16)

# drip rows: rtop+2 <= i <= rtop+1+D (empty cols: 2 <= i <= 1 = never)
lo = n("Add", [rtop2, c2h], (10,), F16)
hi = n("Add", [rtop2, n("Add", [Dcol2, c1h], (10,), F16)], (10,), F16)
geb = n("GreaterOrEqual", [iC10, lo], (10, 10), BOOL)
leb = n("LessOrEqual", [iC10, hi], (10, 10), BOOL)
dripb = n("And", [geb, leb], (10, 10), BOOL)
drip4 = n("Reshape", [dripb, sh4], (1, 1, 10, 10), BOOL)
mp = n("Pad", [drip4, padsO], (1, 1, 30, 30), BOOL)
n("Where", [mp, oh3, "input"], (1, 10, 30, 30), out="output")

graph = H.make_graph(
    nodes, "task397",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task397_drip.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task397_drip.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task397.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task397_drip.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
