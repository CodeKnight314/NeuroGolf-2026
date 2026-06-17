"""task237: dots paint right-then-down-last-column, lower dots overwrite.
Lean: unified mask = GE(c, thr(r)) & c<W; thr = dotcol on dot rows (cm==r+1),
W-1 on filled in-grid rows, 99 otherwise. Winner color/row = Equal(per-channel
CumMax of dot-row-index, global). One free Where. Verified 266/266.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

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


ax3 = ini([3], np.int64); ax2 = ini([2], np.int64)
ax12 = ini([1, 2], np.int64); ax13 = ini([1, 3], np.int64)
half = ini([0.5]); onef = ini([1.0]); bigf = ini([99.0])
nzf = ini(np.array([0] + [1] * 9, np.float32).reshape(1, 10, 1, 1))
wcol = np.zeros((1, 10, 1, 30), np.float32); wcol[0, 1:] = np.arange(30)
Wcol = ini(wcol)
iotac = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30))
iotar = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1))
riota1 = ini(np.arange(1, 31, dtype=np.float32).reshape(1, 1, 30, 1))

rowmax = n("ReduceMax", ["input"], (1, 10, 30, 1), axes=[3], keepdims=1)
rc = n("Mul", [rowmax, nzf], (1, 10, 30, 1))
pc = n("Mul", [rc, riota1], (1, 10, 30, 1))
cmch = n("MaxPool", [pc], (1, 10, 30, 1), kernel_shape=[30, 1], pads=[29, 0, 0, 0])
cm = n("ReduceMax", [cmch], (1, 1, 30, 1), axes=[1], keepdims=1)
wfield = n("Equal", [cmch, cm], (1, 10, 30, 1), TP.BOOL)
wf = n("Cast", [wfield], (1, 10, 30, 1), to=TP.FLOAT)

dotcol = n("Conv", ["input", Wcol], (1, 1, 30, 1))
hasdot = n("Equal", [cm, riota1], (1, 1, 30, 1), TP.BOOL)
hascm = n("Greater", [cm, half], (1, 1, 30, 1), TP.BOOL)

csum = n("ReduceSum", ["input", ax12], (1, 1, 1, 30))
cp = n("Greater", [csum, half], (1, 1, 1, 30), TP.BOOL)
cpf = n("Cast", [cp], (1, 1, 1, 30), to=TP.FLOAT)
Wn = n("ReduceSum", [cpf, ax3], (1, 1, 1, 1))
Wm1 = n("Sub", [Wn, onef], (1, 1, 1, 1))
rsum = n("ReduceSum", ["input", ax13], (1, 1, 30, 1))
rp = n("Greater", [rsum, half], (1, 1, 30, 1), TP.BOOL)
rpf = n("Cast", [rp], (1, 1, 30, 1), to=TP.FLOAT)
Hn = n("ReduceSum", [rpf, ax2], (1, 1, 1, 1))
inr = n("Less", [iotar, Hn], (1, 1, 30, 1), TP.BOOL)

vg = n("And", [hascm, inr], (1, 1, 30, 1), TP.BOOL)
thr0 = n("Where", [vg, Wm1, bigf], (1, 1, 30, 1))
thr = n("Where", [hasdot, dotcol, thr0], (1, 1, 30, 1))
ge = n("GreaterOrEqual", [iotac, thr], (1, 1, 30, 30), TP.BOOL)
inc = n("Less", [iotac, Wn], (1, 1, 1, 30), TP.BOOL)
mask = n("And", [ge, inc], (1, 1, 30, 30), TP.BOOL)
n("Where", [mask, wf, "input"], (1, 10, 30, 30), out="output")

graph = H.make_graph(
    nodes, "task237",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task237_hooks.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task237_hooks.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task237.json"))
    bad = tot = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task237_hooks.onnx"), t, run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
