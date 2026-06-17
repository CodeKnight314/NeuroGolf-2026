"""task278: adjacent 2-pairs get a 3-ring (numpy-verified 265/265).
Grids <= 18x18. 2-cells with a 4-adjacent 2 = cluster cells; ring =
3x3 dilation of cluster cells painted 3 on empty cells only;
isolated 2s untouched.

Golf vs banked (21637): 18-frame V1 einsum; cross-Conv adjacency;
MaxPool3 dilation; one Where.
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
N = 18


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


E18 = ini(np.eye(N, 30, dtype=np.float32))
ar1_10 = ini(np.arange(1, 11, dtype=np.float32))
onex = ini([1.0])
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
CK = np.zeros((1, 1, 3, 3), np.float16)
CK[0, 0, 0, 1] = CK[0, 0, 2, 1] = CK[0, 0, 1, 0] = CK[0, 0, 1, 2] = 1
cross = ini(CK, np.float16)
halfh = ini(np.float16(0.5), np.float16)
oneh = ini(np.float16(1.0), np.float16)
c3h = ini(np.float16(3.0), np.float16)
c4h = ini(np.float16(4.0), np.float16)
pad30 = ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64)

S1 = (1, 1, N, N)

V = n("Einsum", [E18, "input", E18, ar1_10, onex], S1,
      equation="ih,bchw,jw,c,x->bxij")
Vh = n("Cast", [V], S1, F16, to=F16)

twob = n("Equal", [Vh, c3h], S1, BOOL)
two16 = n("Cast", [twob], S1, F16, to=F16)
adj = n("Conv", [two16, cross], S1, F16, pads=[1, 1, 1, 1])
pair16 = n("Cast", [n("And", [twob, n("Greater", [adj, halfh], S1,
                                      BOOL)], S1, BOOL)], S1, F16,
           to=F16)
dil = n("MaxPool", [pair16], S1, F16, kernel_shape=[3, 3],
        pads=[1, 1, 1, 1])
ring = n("And", [n("Greater", [dil, halfh], S1, BOOL),
                 n("Equal", [Vh, oneh], S1, BOOL)], S1, BOOL)
VO = n("Where", [ring, c4h, Vh], S1, F16)
VOp = n("Pad", [VO, pad30], (1, 1, 30, 30), F16)
n("Equal", [VOp, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task278",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task278_pairring.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task278_pairring.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task278.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task278_pairring.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()
