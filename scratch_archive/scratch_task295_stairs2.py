"""task295 v4: growing staircase (2832 -> ~1.6K).
Same broadcast-Greater-as-output as v3, two folds kill 2 of the 4 600B
tensors: (1) row vector is k+r-0.5 (works for val 'c < k+r' AND ch0
'c >= k+r' via the w1 sign flip — no e0 +0.5 Add); (2) col NaN-Where
moved BEFORE the channel Mul (NaN*0 = NaN survives inert channels).
A = w1 * rowN (1,10,30,1); B = w1 * colN (1,10,1,30); out = Greater.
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


nz10 = ini([0.0] + [1.0] * 9)
chio = ini(np.arange(10, dtype=np.float32))
chioth = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1),
             np.float16)
e0h = ini(np.eye(10, dtype=np.float16)[0].reshape(1, 10, 1, 1),
          np.float16)
i2rh = ini((2.0 * np.arange(30)).astype(np.float16).reshape(1, 1, 30, 1),
           np.float16)
iRmh = ini((np.arange(30) - 0.5).astype(np.float16).reshape(1, 1, 30, 1),
           np.float16)
iCh = ini(np.arange(30, dtype=np.float16).reshape(1, 1, 1, 30),
          np.float16)
nanh = ini([np.nan], np.float16)

W = n("Einsum", ["input"], (1,), equation="bchw->b")
k = n("Einsum", ["input", nz10], (1,), equation="bchw,c->b")
kv = n("Einsum", ["input", chio], (1,), equation="bchw,c->b")
val = n("Div", [kv, k], (1,))
Wh = n("Cast", [W], (1,), F16, to=F16)
kh = n("Cast", [k], (1,), F16, to=F16)
valh = n("Cast", [val], (1,), F16, to=F16)

ev = n("Equal", [chioth, valh], (1, 10, 1, 1), BOOL)
evf = n("Cast", [ev], (1, 10, 1, 1), F16, to=F16)
w1 = n("Sub", [evf, e0h], (1, 10, 1, 1), F16)

rga = n("GreaterOrEqual", [i2rh, Wh], (1, 1, 30, 1), BOOL)
rowAdd = n("Add", [iRmh, kh], (1, 1, 30, 1), F16)
rowN = n("Where", [rga, nanh, rowAdd], (1, 1, 30, 1), F16)
cga = n("GreaterOrEqual", [iCh, Wh], (1, 1, 1, 30), BOOL)
colN = n("Where", [cga, nanh, iCh], (1, 1, 1, 30), F16)

A = n("Mul", [w1, rowN], (1, 10, 30, 1), F16)
B = n("Mul", [w1, colN], (1, 10, 1, 30), F16)
n("Greater", [A, B], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task295",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task295_stairs2.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task295_stairs2.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task295.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task295_stairs2.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
