"""task199 v2: single cell (r,c,v); output = 4s at all in-grid cells
with row <= r and col parity == c's parity; v moves to (r+1, c).
Grids 3..15 square; 16-canvas build. 266/266.

Whole output = free Equal(chiota, VN (10,10) f16) with NaN out-of-grid.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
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
chioh = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1),
            np.float16)
iota30 = ini(np.arange(30, dtype=np.float32))
i10c = ini(np.arange(16, dtype=np.float32).reshape(16, 1))
i10r = ini(np.arange(16, dtype=np.float32).reshape(1, 16))
par10 = ini((np.arange(16) % 2).astype(np.float32).reshape(1, 16))
chalf = ini([0.5])
c1f = ini([1.0])
c2f = ini([2.0])
c4h = ini([4.0], np.float16)
zeroh = ini([0.0], np.float16)
nanh = ini([np.nan], np.float16)

# cell position, value, grid extent
rf = n("Einsum", ["input", nz10, iota30], (1,), equation="bchw,c,h->b")
cf = n("Einsum", ["input", nz10, iota30], (1,), equation="bchw,c,w->b")
vf = n("Einsum", ["input", chio], (1,), equation="bchw,c->b")
vh = n("Cast", [vf], (1,), F16, to=F16)
occr = n("Einsum", ["input"], (30,), equation="bchw->h")
occc = n("Einsum", ["input"], (30,), equation="bchw->w")
roccb = n("Greater", [occr, chalf], (30,), BOOL)
coccb = n("Greater", [occc, chalf], (30,), BOOL)
sh101 = ini([16, 1], np.int64)
sh110 = ini([1, 16], np.int64)
st0 = ini([0], np.int64)
en10 = ini([16], np.int64)
ax0 = ini([0], np.int64)
r10 = n("Reshape", [n("Slice", [roccb, st0, en10, ax0], (16,), BOOL),
                    sh101], (16, 1), BOOL)
c10 = n("Reshape", [n("Slice", [coccb, st0, en10, ax0], (16,), BOOL),
                    sh110], (1, 16), BOOL)

# masks
pc = n("Sub", [cf, n("Mul", [n("Floor", [n("Mul", [cf, chalf], (1,))],
                              (1,)), c2f], (1,))], (1,))
parm = n("Equal", [par10, pc], (1, 16), BOOL)
ib = n("LessOrEqual", [i10c, rf], (16, 1), BOOL)
m4 = n("And", [ib, parm], (16, 16), BOOL)
rp1 = n("Add", [rf, c1f], (1,))
mcell = n("And", [n("Equal", [i10c, rp1], (16, 1), BOOL),
                  n("Equal", [i10r, cf], (1, 16), BOOL)], (16, 16), BOOL)
ing = n("And", [r10, c10], (16, 16), BOOL)

VN0 = n("Where", [m4, c4h, zeroh], (16, 16), F16)
VN1 = n("Where", [mcell, vh, VN0], (16, 16), F16)
VN2 = n("Where", [ing, VN1, nanh], (16, 16), F16)
eq = n("Equal", [chioh, VN2], (1, 10, 16, 16), BOOL)
padsO = ini([0, 0, 0, 0, 0, 0, 14, 14], np.int64)
n("Pad", [eq, padsO], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task199",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task199_chevron.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task199_chevron.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task199.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task199_chevron.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
