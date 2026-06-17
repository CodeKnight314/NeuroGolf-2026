"""task398 v3: anti-diagonal drag (7135 -> ~5.9K).
Single Gather at FULL 30-canvas (W table 59 slots, idx = r+c init):
kills the 25-canvas +100-Add pair AND the final Pad. OOG via one
And + NaN-Where. val extraction via einsum (no Slice/MatMul); W via
dynamic Pad of the (30,) value vector (left N-1, right 30-N).
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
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


chio = ini(np.arange(10, dtype=np.float32))
e0_10 = ini(np.eye(10, dtype=np.float32)[0])
e0r30 = ini(np.eye(30, dtype=np.float32)[0])
iotah4 = ini(np.arange(30, dtype=np.float16).reshape(1, 1, 30, 1),
             np.float16)
iotaCh = ini(np.arange(30, dtype=np.float16).reshape(1, 1, 1, 30),
             np.float16)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1),
          np.float16)
idxsum = ini((np.arange(30)[:, None] + np.arange(30)[None, :])
             .reshape(1, 1, 30, 30), np.int32)
c1f = ini([1.0])
c5f = ini([5.0])
c25f = ini([25.0])
c30f = ini([30.0])
nanh = ini([np.nan], np.float16)

val30 = n("Einsum", ["input", chio, e0r30], (30,), equation="bchw,c,h->w")
valh = n("Cast", [val30], (30,), F16, to=F16)
cnt0 = n("Einsum", ["input", e0_10], (1,), equation="bchw,c->b")
Nf = n("Sub", [c25f, n("Mul", [cnt0, c5f], (1,))], (1,))
lp = n("Cast", [n("Sub", [Nf, c1f], (1,))], (1,), I64, to=I64)
rp = n("Cast", [n("Sub", [c30f, Nf], (1,))], (1,), I64, to=I64)
pads2 = n("Concat", [lp, rp], (2,), I64, axis=0)
W = n("Pad", [valh, pads2], (59,), F16)

G = n("Gather", [W, idxsum], (1, 1, 30, 30), F16, axis=0)
Nh = n("Cast", [Nf], (1,), F16, to=F16)
rlt = n("Less", [iotah4, Nh], (1, 1, 30, 1), BOOL)
clt = n("Less", [iotaCh, Nh], (1, 1, 1, 30), BOOL)
ing = n("And", [rlt, clt], (1, 1, 30, 30), BOOL)
VN = n("Where", [ing, G, nanh], (1, 1, 30, 30), F16)
n("Equal", [VN, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task398",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task398_antidiag2.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task398_antidiag2.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task398.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task398_antidiag2.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
