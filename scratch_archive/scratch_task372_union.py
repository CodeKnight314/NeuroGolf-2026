"""task372 v2: fixed 11x11, row 5 = 5s separator; output (5,11) =
union of top and bottom halves (always disjoint). 266/266.

Two value-plane einsums with row-selector slabs (rows 0-4 / rows 6-10),
Add, Equal(chiota) at (1,10,5,11), free bool-Pad. ~2.1K total.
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


Et = np.zeros((5, 30), np.float32)
Eb = np.zeros((5, 30), np.float32)
for i in range(5):
    Et[i, i] = 1.0
    Eb[i, i + 6] = 1.0
E5t = ini(Et)
E5b = ini(Eb)
E11 = ini(np.eye(11, 30, dtype=np.float32))
chio = ini(np.arange(10, dtype=np.float32))
chioh = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1),
            np.float16)
padsO = ini([0, 0, 0, 0, 0, 0, 25, 19], np.int64)

VPt = n("Einsum", [E5t, "input", E11, chio], (5, 11),
        equation="ih,bchw,jw,c->ij")
VPb = n("Einsum", [E5b, "input", E11, chio], (5, 11),
        equation="ih,bchw,jw,c->ij")
VN = n("Add", [VPt, VPb], (5, 11))
VNh = n("Cast", [VN], (5, 11), F16, to=F16)
eq = n("Equal", [chioh, VNh], (1, 10, 5, 11), BOOL)
n("Pad", [eq, padsO], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task372",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task372_union.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task372_union.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task372.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task372_union.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
