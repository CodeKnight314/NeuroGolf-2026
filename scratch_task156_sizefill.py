"""task156: two solid 4-rects; smaller's interior -> 1, larger's -> 2
(numpy-verified 265/265; always vertically separated by an empty row,
never area-tied). 10x10.

Golf vs banked (23303): 10-frame V1 einsum; interiors = Conv 3x3 ==9;
split row = first empty row after the first band (tiny vector
MatMul-prefix + ArgMax); areas via masked ReduceSums; two Where
paints. Pad dominates the cost.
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
cnt_ = 0
N = 10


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


E10 = ini(np.eye(N, 30, dtype=np.float32))
ar1_10 = ini(np.arange(1, 11, dtype=np.float32))
onex = ini([1.0])
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
ones33 = ini(np.ones((1, 1, 3, 3), np.float16), np.float16)
Ltri = ini(np.tril(np.ones((N, N), np.float16), -1), np.float16)
halfh = ini(np.float16(0.5), np.float16)
c2h = ini(np.float16(2.0), np.float16)
c3h = ini(np.float16(3.0), np.float16)
c5h = ini(np.float16(5.0), np.float16)
c9h = ini(np.float16(9.0), np.float16)
zeroh = ini(np.float16(0.0), np.float16)
sh10 = ini([10], np.int64)
pad30 = ini([0, 0, 0, 0, 0, 0, 20, 20], np.int64)
iotaRf = ini(np.arange(N, dtype=np.float16).reshape(1, 1, N, 1),
             np.float16)

S1 = (1, 1, N, N)

V = n("Einsum", [E10, "input", E10, ar1_10, onex], S1,
      equation="ih,bchw,jw,c,x->bxij")
Vh = n("Cast", [V], S1, F16, to=F16)

fourb = n("Equal", [Vh, c5h], S1, BOOL)
four16 = n("Cast", [fourb], S1, F16, to=F16)
inter = n("Equal", [n("Conv", [four16, ones33], S1, F16,
                      pads=[1, 1, 1, 1]), c9h], S1, BOOL)

rowany = n("Reshape", [n("ReduceMax", [four16], (1, 1, N, 1), F16,
                         axes=[3], keepdims=1), sh10], (N,), F16)
pref = n("MatMul", [Ltri, rowany], (N,), F16)   # strictly-above count
gapb16 = n("Mul", [n("Cast", [n("Greater", [pref, halfh], (N,), BOOL)],
                     (N,), F16, to=F16),
                   n("Cast", [n("Less", [rowany, halfh], (N,), BOOL)],
                     (N,), F16, to=F16)], (N,), F16)
si = n("ArgMax", [gapb16], (1,), I64, axis=0, keepdims=1)
sf = n("Cast", [si], (1,), F16, to=F16)
m1b = n("Less", [iotaRf, sf], (1, 1, N, 1), BOOL)
m1_16 = n("Cast", [m1b], (1, 1, N, 1), F16, to=F16)

a1 = n("ReduceSum", [n("Mul", [four16, m1_16], S1, F16),
                     ini([2, 3], np.int64)], (1, 1, 1, 1), F16,
       keepdims=1)
atot = n("ReduceSum", [four16, ini([2, 3], np.int64)], (1, 1, 1, 1),
         F16, keepdims=1)
a2 = n("Sub", [atot, a1], (1, 1, 1, 1), F16)
lt = n("Less", [a1, a2], (1, 1, 1, 1), BOOL)
val1 = n("Where", [lt, c2h, c3h], (1, 1, 1, 1), F16)
val2 = n("Where", [lt, c3h, c2h], (1, 1, 1, 1), F16)

i1 = n("And", [inter, m1b], S1, BOOL)
i2 = n("And", [inter, n("Not", [m1b], (1, 1, N, 1), BOOL)], S1, BOOL)
VO = n("Where", [i2, val2, n("Where", [i1, val1, Vh], S1, F16)], S1,
       F16)
VOp = n("Pad", [VO, pad30], (1, 1, 30, 30), F16)
n("Equal", [VOp, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task156",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task156_sizefill.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task156_sizefill.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task156.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task156_sizefill.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()
