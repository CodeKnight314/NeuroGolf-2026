"""task089: template stamping at markers, mirror by special color
(numpy-verified 267/267; semantics decoded from banked dynamic-kernel
convs). 13x13 grids; accent shapes (colors not in {0,2,3}); each
template has ONE adjacent special cell (color 2 or 3). Lone special
cells (markers, not 3x3-adjacent to accents) receive a copy of the
5x5 accent patch centered at the matching special: color-3 markers
get an EXACT copy, color-2 markers get it H-MIRRORED. Patch must be
masked to the special's own accent color (the 5x5 window can reach
the other template).

Golf vs banked (46154, 14 per-accent blocks): merged to 2 paths on
the value plane. Patch extraction = Conv(Vacc0, kernel=special-delta,
13x13, pads 2) -> (1,1,5,5); stamping = Conv(markers, patch) with the
kernel row-reversed (s=2, paints h-mirrored) or row+col-reversed
(s=3, paints exact) — flipped-kernel Conv IS the stamp scatter.
Self-gating: absent special -> zero patch -> zero stamp.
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
cnt_ = 0
N = 13


def ini(arr, dtype=np.float32, name=None):
    global cnt_
    nm = name or f"i{cnt_}"
    cnt_ += 1
    inits.append(onnx.numpy_helper.from_array(np.asarray(arr, dtype), nm))
    return nm


def n(op, ins, shape, tp=TP.FLOAT, out=None, **attrs):
    global cnt_
    nm = out or f"t{cnt_}"
    cnt_ += 1
    nodes.append(H.make_node(op, ins, [nm], **attrs))
    if nm != "output":
        vinfo.append(H.make_tensor_value_info(nm, tp, shape))
    return nm


E13 = ini(np.eye(N, 30, dtype=np.float32))
ar1_10 = ini(np.arange(1, 11, dtype=np.float32))
onex = ini([1.0])
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
zeroh = ini(np.float16(0.0), np.float16)
halfh = ini(np.float16(0.5), np.float16)
oneh = ini(np.float16(1.0), np.float16)
c3h = ini(np.float16(3.0), np.float16)
c4h = ini(np.float16(4.0), np.float16)
rev5 = ini(np.arange(4, -1, -1, dtype=np.int64), np.int64)
pad30 = ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64)

S1 = (1, 1, N, N)
P5 = (1, 1, 5, 5)

V = n("Einsum", [E13, "input", E13, ar1_10, onex], S1,
      equation="ih,bchw,jw,c,x->bxij")
Vh = n("Cast", [V], S1, F16, to=F16)

eq2 = n("Equal", [Vh, c3h], S1, BOOL)    # color 2 -> V1 == 3
eq3 = n("Equal", [Vh, c4h], S1, BOOL)    # color 3 -> V1 == 4
ing = n("Greater", [Vh, halfh], S1, BOOL)
accb = n("And", [ing, n("Not", [n("Or", [n("Or", [eq2, eq3], S1, BOOL),
         n("Equal", [Vh, oneh], S1, BOOL)], S1, BOOL)], S1, BOOL)],
         S1, BOOL)
acc16 = n("Cast", [accb], S1, F16, to=F16)
Vacc0 = n("Mul", [n("Sub", [Vh, oneh], S1, F16), acc16], S1, F16)
near = n("MaxPool", [acc16], S1, F16, kernel_shape=[3, 3],
         pads=[1, 1, 1, 1])

stamps = []
for eqs, flips in ((eq2, [2]), (eq3, [2, 3])):
    s16 = n("Cast", [eqs], S1, F16, to=F16)
    spd = n("Mul", [s16, near], S1, F16)            # special delta
    markers = n("Sub", [s16, spd], S1, F16)
    spnear = n("MaxPool", [spd], S1, F16, kernel_shape=[3, 3],
               pads=[1, 1, 1, 1])
    av = n("ReduceMax", [n("Mul", [Vacc0, spnear], S1, F16)], (), F16,
           keepdims=0)
    vmask = n("Mul", [Vacc0, n("Cast", [n("Equal", [Vacc0, av], S1,
              BOOL)], S1, F16, to=F16)], S1, F16)
    patch = n("Conv", [vmask, spd], P5, F16, kernel_shape=[N, N],
              pads=[2, 2, 2, 2])
    for ax in flips:
        patch = n("Gather", [patch, rev5], P5, F16, axis=ax)
    stamps.append(n("Conv", [markers, patch], S1, F16,
                    kernel_shape=[5, 5], pads=[2, 2, 2, 2]))

VO = n("Add", [n("Add", [Vh, stamps[0]], S1, F16), stamps[1]], S1, F16)
VOp = n("Pad", [VO, pad30], (1, 1, 30, 30), F16)
n("Equal", [VOp, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task089",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task089_stampmirror.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task089_stampmirror.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task089.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 5:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task089_stampmirror.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()
