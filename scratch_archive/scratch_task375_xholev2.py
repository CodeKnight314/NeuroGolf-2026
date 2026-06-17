"""task375 v2: solid grid, one 0 hole; both diagonals through the hole
become 0 (X). Verified 58/58 evaluable.

out = Where(Equal(ar, ac), onehot0, input)  -- the Where IS the output.
ar = |r - hr| with NaN on out-of-grid rows (Equal(NaN, x) = false kills
the X outside the grid); ac likewise. Hole coords via two iota Einsums
on the ch0 channel ("bchw,c,h->b").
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


e0 = ini([1.0] + [0.0] * 9)
iota30 = ini(np.arange(30, dtype=np.float32))
iRr = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1))
iCc = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30))
chalf = ini([0.5])
cnanh = ini([np.nan], np.float16)
oh0 = ini(np.array([1.0] + [0.0] * 9, np.float32).reshape(1, 10, 1, 1))

hr = n("Einsum", ["input", e0, iota30], (1,), equation="bchw,c,h->b")
hc = n("Einsum", ["input", e0, iota30], (1,), equation="bchw,c,w->b")
rocc = n("ReduceMax", ["input"], (1, 1, 30, 1), axes=[1, 3], keepdims=1)
cocc = n("ReduceMax", ["input"], (1, 1, 1, 30), axes=[1, 2], keepdims=1)
rob = n("Greater", [rocc, chalf], (1, 1, 30, 1), BOOL)
cob = n("Greater", [cocc, chalf], (1, 1, 1, 30), BOOL)

ar0 = n("Abs", [n("Sub", [iRr, hr], (1, 1, 30, 1))], (1, 1, 30, 1))
ac0 = n("Abs", [n("Sub", [iCc, hc], (1, 1, 1, 30))], (1, 1, 1, 30))
arh = n("Cast", [ar0], (1, 1, 30, 1), F16, to=F16)
ach = n("Cast", [ac0], (1, 1, 1, 30), F16, to=F16)
ar = n("Where", [rob, arh, cnanh], (1, 1, 30, 1), F16)
ac = n("Where", [cob, ach, cnanh], (1, 1, 1, 30), F16)
xm = n("Equal", [ar, ac], (1, 1, 30, 30), BOOL)
n("Where", [xm, oh0, "input"], (1, 10, 30, 30), out="output")

graph = H.make_graph(
    nodes, "task375",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task375_xholev2.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task375_xholev2.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task375.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task375_xholev2.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
