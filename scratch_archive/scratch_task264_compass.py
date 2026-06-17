"""task264 v2: nine 3x3 pieces (5s + a pointer color); each piece's
non-5 centroid sign picks its cell in a 3x3 meta-grid; output = 9x9
assembly. 265/265.

- corners: ones-3x3 Conv count == 9 (exactly 9 full windows even when
  pieces TOUCH — plain occ&!up&!left corner detect fails on train0).
  TopK(9) needs no position weights: corner value 9 beats everything.
- piece reads: rows-Gather + GatherElements off the (16,16) value-plane
  einsum -> V (9,3,3) f16.
- direction: dr/dc = einsum("kuv,u->k", [V!=5], [-1,0,1]); meta cell =
  sign+1. Assembly = ONE einsum "kuv,kpu,kqv->pq" against two dynamic
  Equal placement tensors (9,9,3) — all intermediates hidden.
- finish: Equal(out9, chiota) (1,10,9,9) + free bool-Pad.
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


E16 = ini(np.eye(16, 30, dtype=np.float32))
chio = ini(np.arange(10, dtype=np.float32))
chioh = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1),
            np.float16)
ones33h = ini(np.ones((1, 1, 3, 3), np.float16), np.float16)
iota3 = ini(np.arange(3, dtype=np.float32).reshape(1, 3))
cv33 = ini(np.tile(np.arange(3, dtype=np.float32), (3, 1)).reshape(1, 3, 3))
du3h = ini([-1.0, 0.0, 1.0], np.float16)
iota9 = ini(np.arange(9, dtype=np.float32).reshape(1, 9, 1))
iotau = ini(np.arange(3, dtype=np.float32).reshape(1, 1, 3))
halfh = ini([0.5], np.float16)
c5h = ini([5.0], np.float16)
cinv16 = ini([0.0625])
c16 = ini([16.0])
c1f = ini([1.0])
c3f = ini([3.0])
K9 = ini([9], np.int64)
sh4 = ini([1, 1, 16, 16], np.int64)
sh256 = ini([256], np.int64)
sh911 = ini([9, 1, 1], np.int64)
sh91 = ini([9, 1], np.int64)
padsO = ini([0, 0, 0, 0, 0, 0, 21, 21], np.int64)

# value plane + occupancy-count corner detection
VP = n("Einsum", [E16, "input", E16, chio], (16, 16),
       equation="ih,bchw,jw,c->ij")
VPh = n("Cast", [VP], (16, 16), F16, to=F16)
occb = n("Greater", [VPh, halfh], (16, 16), BOOL)
occf = n("Cast", [occb], (16, 16), F16, to=F16)
occ4 = n("Reshape", [occf, sh4], (1, 1, 16, 16), F16)
y = n("Conv", [occ4, ones33h], (1, 1, 16, 16), F16, pads=[0, 0, 2, 2])
yflat = n("Reshape", [y, sh256], (256,), F16)
nodes.append(H.make_node("TopK", [yflat, K9], ["vals", "idx"],
                         axis=0, largest=1, sorted=1))
vinfo.append(H.make_tensor_value_info("vals", F16, (9,)))
vinfo.append(H.make_tensor_value_info("idx", I64, (9,)))

# slot coords (flat /16 is exact in f32)
idxf = n("Cast", ["idx"], (9,), to=TP.FLOAT)
r0f = n("Floor", [n("Mul", [idxf, cinv16], (9,))], (9,))
c0f = n("Sub", [idxf, n("Mul", [r0f, c16], (9,))], (9,))

# piece reads V (9,3,3)
r0c = n("Reshape", [r0f, sh91], (9, 1))
rowidx = n("Cast", [n("Add", [r0c, iota3], (9, 3))], (9, 3), I32, to=I32)
G1 = n("Gather", [VPh, rowidx], (9, 3, 16), F16, axis=0)
c0r = n("Reshape", [c0f, sh911], (9, 1, 1))
colidx = n("Cast", [n("Add", [c0r, cv33], (9, 3, 3))], (9, 3, 3),
           I32, to=I32)
V = n("GatherElements", [G1, colidx], (9, 3, 3), F16, axis=2)

# compass direction from non-5 centroid signs
eq5b = n("Equal", [V, c5h], (9, 3, 3), BOOL)
m5f = n("Cast", [n("Not", [eq5b], (9, 3, 3), BOOL)], (9, 3, 3),
        F16, to=F16)
dr = n("Einsum", [m5f, du3h], (9,), F16, equation="kuv,u->k")
dc = n("Einsum", [m5f, du3h], (9,), F16, equation="kuv,v->k")
drf = n("Cast", [dr], (9,), to=TP.FLOAT)
dcf = n("Cast", [dc], (9,), to=TP.FLOAT)
bR = n("Mul", [n("Add", [n("Sign", [drf], (9,)), c1f], (9,)), c3f], (9,))
bC = n("Mul", [n("Add", [n("Sign", [dcf], (9,)), c1f], (9,)), c3f], (9,))
bR3 = n("Reshape", [bR, sh911], (9, 1, 1))
bC3 = n("Reshape", [bC, sh911], (9, 1, 1))

# placement tensors + one-einsum assembly
pA = n("Add", [bR3, iotau], (9, 1, 3))
Ab = n("Equal", [iota9, pA], (9, 9, 3), BOOL)
Ah = n("Cast", [Ab], (9, 9, 3), F16, to=F16)
pB = n("Add", [bC3, iotau], (9, 1, 3))
Bb = n("Equal", [iota9, pB], (9, 9, 3), BOOL)
Bh = n("Cast", [Bb], (9, 9, 3), F16, to=F16)
out9 = n("Einsum", [V, Ah, Bh], (9, 9), F16, equation="kuv,kpu,kqv->pq")

eqf = n("Equal", [out9, chioh], (1, 10, 9, 9), BOOL)
n("Pad", [eqf, padsO], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task264",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task264_compass.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task264_compass.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task264.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task264_compass.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
