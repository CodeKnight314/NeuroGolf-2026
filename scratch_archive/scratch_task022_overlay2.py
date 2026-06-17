"""task022 v3: pieces with 5-markers overlay at center; output 3x3.
out3 = Conv(value-plane, marker-mask-plane, pads=1) — both planes now
direct dummy-operand einsums (1,1,11,11), no slices/reshapes. Center
fixed to 5 by a const-mask Where; Equal palette 3x3 + free bool-Pad.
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


E11 = ini(np.eye(11, 30, dtype=np.float32))
e5 = ini(np.eye(10, dtype=np.float32)[5])
chio = ini(np.arange(10, dtype=np.float32))
chioh = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1),
            np.float16)
onef = ini([1.0])
c5f = ini([5.0])
ec33 = ini(np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], bool), bool)
sh33 = ini([3, 3], np.int64)
padsO = ini([0, 0, 0, 0, 0, 0, 27, 27], np.int64)

Xv = n("Einsum", [E11, "input", E11, chio, onef], (1, 1, 11, 11),
       equation="ih,bchw,jw,c,x->bxij")
Wm = n("Einsum", [E11, "input", E11, e5, onef], (1, 1, 11, 11),
       equation="ih,bchw,jw,c,x->bxij")
out3 = n("Conv", [Xv, Wm], (1, 1, 3, 3), pads=[1, 1, 1, 1])
o33 = n("Reshape", [out3, sh33], (3, 3))
VN = n("Where", [ec33, c5f, o33], (3, 3))
VNh = n("Cast", [VN], (3, 3), F16, to=F16)
eq = n("Equal", [chioh, VNh], (1, 10, 3, 3), BOOL)
n("Pad", [eq, padsO], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task022",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task022_overlay2.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task022_overlay2.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task022.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task022_overlay2.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
