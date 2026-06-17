"""task346: noisy grid hides one 3x3 monochrome ring; output (1,1) =
the ring's center value. 267/267.

Cauchy-Schwarz uniformity: ring is monochrome AND full iff
8*ringconv(VP^2) == ringconv(VP)^2 with ringsum > 0 (all-equal incl.
zeros otherwise). Unique cell -> answer = einsum(VP*mask). Finish:
Equal(chiota, ans) at (1,10,1,1) = 10 BYTES + free bool-Pad.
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


E12 = ini(np.eye(12, 30, dtype=np.float32))
chio = ini(np.arange(10, dtype=np.float32))
chioh = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1),
            np.float16)
onef = ini([1.0])
ringK = ini(np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]],
                     np.float32).reshape(1, 1, 3, 3))
c8 = ini([8.0])
chalf = ini([0.5])
padsO = ini([0, 0, 0, 0, 0, 0, 29, 29], np.int64)

VP = n("Einsum", [E12, "input", E12, chio, onef], (1, 1, 12, 12),
       equation="ih,bchw,jw,c,x->bxij")
VP2 = n("Mul", [VP, VP], (1, 1, 12, 12))
rs = n("Conv", [VP, ringK], (1, 1, 12, 12), pads=[1, 1, 1, 1])
rq = n("Conv", [VP2, ringK], (1, 1, 12, 12), pads=[1, 1, 1, 1])
lhs = n("Mul", [rq, c8], (1, 1, 12, 12))
rhs = n("Mul", [rs, rs], (1, 1, 12, 12))
meq = n("Equal", [lhs, rhs], (1, 1, 12, 12), BOOL)
mpos = n("Greater", [rs, chalf], (1, 1, 12, 12), BOOL)
m = n("And", [meq, mpos], (1, 1, 12, 12), BOOL)
mf = n("Cast", [m], (1, 1, 12, 12), to=TP.FLOAT)
ans = n("Einsum", [VP, mf], (1,), equation="bxij,bxij->b")
ansh = n("Cast", [ans], (1,), F16, to=F16)
eq11 = n("Equal", [chioh, ansh], (1, 10, 1, 1), BOOL)
n("Pad", [eq11, padsO], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task346",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task346_ringpick.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task346_ringpick.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task346.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task346_ringpick.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
