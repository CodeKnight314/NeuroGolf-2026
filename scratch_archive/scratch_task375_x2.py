"""task375 v3: X through the hole (2040 -> ~1.7K).
Same structure as v2 (Equal(|r-hr|,|c-hc|) mask, Where(m, e0, input)
free output); side vectors moved to f16 (const f16 iotas, Sub/Abs/Where
at 60B each instead of f32 120B + cast).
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


e0 = ini(np.eye(10, dtype=np.float32)[0])
i30 = ini(np.arange(30, dtype=np.float32))
ihh = ini(np.arange(30, dtype=np.float16).reshape(1, 1, 30, 1), np.float16)
ich = ini(np.arange(30, dtype=np.float16).reshape(1, 1, 1, 30), np.float16)
chalf = ini([0.5])
nanh = ini([np.nan], np.float16)
e0c = ini(np.eye(10, dtype=np.float32)[0].reshape(1, 10, 1, 1))

hr = n("Einsum", ["input", e0, i30], (1,), equation="bchw,c,h->b")
hc = n("Einsum", ["input", e0, i30], (1,), equation="bchw,c,w->b")
hrh = n("Cast", [hr], (1,), F16, to=F16)
hch = n("Cast", [hc], (1,), F16, to=F16)
occr = n("ReduceMax", ["input"], (1, 1, 30, 1), axes=[0, 1, 3],
         keepdims=1)
occc = n("ReduceMax", ["input"], (1, 1, 1, 30), axes=[0, 1, 2],
         keepdims=1)
rb = n("Greater", [occr, chalf], (1, 1, 30, 1), BOOL)
cb = n("Greater", [occc, chalf], (1, 1, 1, 30), BOOL)
dr = n("Abs", [n("Sub", [ihh, hrh], (1, 1, 30, 1), F16)],
       (1, 1, 30, 1), F16)
dc = n("Abs", [n("Sub", [ich, hch], (1, 1, 1, 30), F16)],
       (1, 1, 1, 30), F16)
ar = n("Where", [rb, dr, nanh], (1, 1, 30, 1), F16)
ac = n("Where", [cb, dc, nanh], (1, 1, 1, 30), F16)
m = n("Equal", [ar, ac], (1, 1, 30, 30), BOOL)
n("Where", [m, e0c, "input"], (1, 10, 30, 30), TP.FLOAT, out="output")

graph = H.make_graph(
    nodes, "task375",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task375_x2.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task375_x2.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task375.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task375_x2.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
