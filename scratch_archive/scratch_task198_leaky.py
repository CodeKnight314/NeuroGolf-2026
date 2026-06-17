"""task198: regular lattice (one line color, holes); block cells -> 4
if any EDGE hole (0-cell on exactly one wall) touches the block's
bounding walls, else 3; holes themselves -> 4 (corner holes too, but
corner holes do NOT spread); walls keep color. 266/266.

Band machinery: bnd = CumSum(wallrow flags); membership and adjacency
matrices (7,30); block 4-ness g = einsum("rc,br,ac->ba", zeroplane,
WRadj, CB) — the wall/non-wall/in-grid masks live in the (7,30)
operands so NO hole planes are materialized. Spread back with one
einsum; paint via two Wheres + NaN; Equal palette free output.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
F32 = TP.FLOAT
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


B = 7
chio = ini(np.arange(10, dtype=np.float32))
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1),
          np.float16)
iB = ini(np.arange(B, dtype=np.float32).reshape(B, 1))
iBp1 = ini((np.arange(B) + 1.0).astype(np.float32).reshape(B, 1))
chalf = ini([0.5])
c06 = ini([0.6])
halfh = ini([0.5], np.float16)
k3h = ini([3.0], np.float16)
k4h = ini([4.0], np.float16)
nanh = ini([np.nan], np.float16)
ax0 = ini([0], np.int64)
sh130 = ini([1, 30], np.int64)
sh301 = ini([30, 1], np.int64)

VP = n("Einsum", ["input", chio], (30, 30), equation="bchw,c->hw")
VPh = n("Cast", [VP], (30, 30), F16, to=F16)
zb = n("Less", [VPh, halfh], (30, 30), BOOL)
zf = n("Cast", [zb], (30, 30), F16, to=F16)

# extents
occr = n("Einsum", ["input"], (30,), equation="bchw->h")
occc = n("Einsum", ["input"], (30,), equation="bchw->w")
rocb = n("Greater", [occr, chalf], (30,), BOOL)
cocb = n("Greater", [occc, chalf], (30,), BOOL)
rocf = n("Cast", [rocb], (30,), to=F32)
cocf = n("Cast", [cocb], (30,), to=F32)
Hs = n("ReduceSum", [rocf, ax0], (1,), keepdims=1)
Ws = n("ReduceSum", [cocf, ax0], (1,), keepdims=1)

# wall rows/cols: nonzero count > 0.6 * extent
nzr = n("Einsum", ["input", chio], (30,), equation="bchw,c->h")
nodes.pop(); vinfo.pop(); cnt -= 1
nz10 = ini([0.0] + [1.0] * 9)
nzr = n("Einsum", ["input", nz10], (30,), equation="bchw,c->h")
nzc = n("Einsum", ["input", nz10], (30,), equation="bchw,c->w")
wrb = n("Greater", [nzr, n("Mul", [Ws, c06], (1,))], (30,), BOOL)
wcb = n("Greater", [nzc, n("Mul", [Hs, c06], (1,))], (30,), BOOL)
wrf = n("Cast", [wrb], (30,), to=F32)
wcf = n("Cast", [wcb], (30,), to=F32)
bndr = n("CumSum", [wrf, ax0], (30,))
bndc = n("CumSum", [wcf, ax0], (30,))


def bandmats(bnd, wb, ocb):
    """returns (membership f16 (B,30), wall-adjacency f16 (B,30))"""
    bnd13 = n("Reshape", [bnd, sh130], (1, 30))
    e1 = n("Equal", [bnd13, iB], (B, 30), BOOL)
    e2 = n("Equal", [bnd13, iBp1], (B, 30), BOOL)
    nw = n("And", [n("Not", [wb], (30,), BOOL), ocb], (30,), BOOL)
    Mb = n("And", [e1, nw], (B, 30), BOOL)
    Ab = n("And", [n("Or", [e1, e2], (B, 30), BOOL), wb], (B, 30), BOOL)
    return (n("Cast", [Mb], (B, 30), F16, to=F16),
            n("Cast", [Ab], (B, 30), F16, to=F16))


RBf, WRf = bandmats(bndr, wrb, rocb)
CBf, WCf = bandmats(bndc, wcb, cocb)

g1 = n("Einsum", [zf, WRf, CBf], (B, B), F16, equation="rc,br,ac->ba")
g2 = n("Einsum", [zf, RBf, WCf], (B, B), F16, equation="rc,ar,bc->ab")
b4b = n("Greater", [n("Add", [g1, g2], (B, B), F16), halfh], (B, B),
        BOOL)
b4f = n("Cast", [b4b], (B, B), F16, to=F16)
cell4 = n("Einsum", [b4f, RBf, CBf], (30, 30), F16,
          equation="ba,bi,aj->ij")
c4b = n("Greater", [cell4, halfh], (30, 30), BOOL)

wr31 = n("Reshape", [wrb, sh301], (30, 1), BOOL)
wc13 = n("Reshape", [wcb, sh130], (1, 30), BOOL)
onwall = n("Or", [wr31, wc13], (30, 30), BOOL)
m4 = n("Or", [onwall, c4b], (30, 30), BOOL)
VN1 = n("Where", [m4, k4h, k3h], (30, 30), F16)
VN2 = n("Where", [zb, VN1, VPh], (30, 30), F16)
r31 = n("Reshape", [rocb, sh301], (30, 1), BOOL)
c13 = n("Reshape", [cocb, sh130], (1, 30), BOOL)
ing = n("And", [r31, c13], (30, 30), BOOL)
VN = n("Where", [ing, VN2, nanh], (30, 30), F16)
n("Equal", [VN, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task198",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task198_leaky.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task198_leaky.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task198.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task198_leaky.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
